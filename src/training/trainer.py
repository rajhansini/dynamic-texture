import os
import torch
import torchvision
from pathlib import Path
from torchvision import transforms
from tqdm import tqdm
from models.mesh_model import MeshModel
from training.views import ViewsDataset
from typing import Dict, Union, List
from loguru import logger
from torch.utils.data import DataLoader
from utils import bake_surface_features, load_model, save_model, seed_everything
from configs.train_config import TrainConfig
from guidance.csd import CSD
import torch.nn.functional as F

class Trainer:
    def __init__(self, cfg: TrainConfig):
        seed_everything(cfg.optim.seed)

        # Set up config
        self.cfg = cfg
        self.exp_path = Path(self.cfg.log.exp_dir)
        self.exp_path.mkdir(parents=True, exist_ok=True)

        # Save config
        import yaml
        with open(cfg.log.exp_dir + '/config.yml', 'w') as f:
            yaml.dump(cfg, f, default_flow_style=False)

        # Create output paths
        render_path = os.path.join(self.cfg.log.exp_dir, "renders")
        Path(render_path).mkdir(parents=True, exist_ok=True)
        texture_path = os.path.join(self.cfg.log.exp_dir, "textures")
        Path(texture_path).mkdir(parents=True, exist_ok=True)
        mesh_path = os.path.join(self.cfg.log.exp_dir, "meshes")
        Path(mesh_path).mkdir(parents=True, exist_ok=True)

        # Get device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.epoch = 0
        self.init_logger()
        self.mesh_model = self.init_mesh()
        self.target_colors = self.mesh_model.get_ground_truth_colors(self.mesh_model.surface_uvs)
        self.gt_texture = self.mesh_model.texture_img.detach().clone()
        self.mesh_model.texture_img = self.gt_texture.clone()
        #self.gt_texture = self.mesh_model.texture_img.clone() # Store the full image for rendering
        torch.cuda.empty_cache()

        # Initialize optimizer and daftaloader
        self.optim = self.init_optimizer()
        self.dataloaders = self.init_dataloaders()

        # Initialize logging
        self.losses = []
        self.style_losses = []
        self.prob_losses = []
        self.background_losses = []

        # Highlighter colors
        full_colors = [self.cfg.texture.primary_col, self.cfg.texture.secondary_col]
        self.colors = torch.tensor(full_colors).to(self.device)

        # Initialize visualization
        self.cfg.render.viz_elev = torch.deg2rad(torch.Tensor(self.cfg.render.viz_elev).to(self.device) + self.cfg.render.init_elev)
        self.cfg.render.viz_azim = torch.deg2rad(torch.Tensor(self.cfg.render.viz_azim).to(self.device) + self.cfg.render.init_azim)
        self.cfg.render.viz_radius = torch.Tensor([self.cfg.render.viz_radius]).to(self.device).repeat(self.cfg.render.viz_elev.shape[0])
        self.cfg.render.viz_lights = torch.Tensor(self.cfg.render.viz_lights).to(self.device)

    def init_mesh(self):
        return MeshModel(
            self.cfg,
            render_grid_size=self.cfg.render.render_size,
            texture_resolution=self.cfg.texture.texture_resolution,
            device=self.device,
        ).to(self.device)

    def init_diffusion(self):
        diffusion = CSD()
        if self.cfg.guidance.cascaded:
            self.diffusion_II = CSD(stage=2)
            del self.diffusion_II.pipe.text_encoder
            torch.cuda.empty_cache()

        return diffusion

    def preprocess_text(self):
        if self.cfg.guidance.prefix != "":
            self.cfg.guidance.prefix += " "
        if self.cfg.guidance.localization_prompt is None:
            self.cfg.guidance.localization_prompt = f"a 3d render of a gray {self.cfg.guidance.object_name} with {self.cfg.guidance.prefix}yellow {self.cfg.guidance.edit}"
        if self.cfg.guidance.style_prompt is None:
            if self.cfg.guidance.style == '':
                self.cfg.guidance.style_prompt = f"a 3d render of a gray {self.cfg.guidance.object_name} with {self.cfg.guidance.prefix}{self.cfg.guidance.edit}"    
            else:
                self.cfg.guidance.style_prompt = f"a 3d render of a gray {self.cfg.guidance.object_name} with {self.cfg.guidance.prefix}{self.cfg.guidance.style} {self.cfg.guidance.edit}"
        if self.cfg.guidance.background_prompt is None:
            self.cfg.guidance.background_prompt = f"a 3d render of a {self.cfg.guidance.object_name} with {self.cfg.guidance.prefix}yellow {self.cfg.guidance.edit}"
        logger.info(f"Localization prompt: {self.cfg.guidance.localization_prompt}")
        logger.info(f"Style prompt: {self.cfg.guidance.style_prompt}")
        logger.info(f"Background prompt: {self.cfg.guidance.background_prompt}")

    def calc_text_embeddings(self, text) -> Union[torch.Tensor, List[torch.Tensor]]:
        text_z, text_z_neg = self.diffusion.encode_prompt(text)
        return text_z, text_z_neg

    def init_optimizer(self):
        optim = torch.optim.Adam(self.mesh_model.get_params(), self.cfg.optim.lr)
        return optim

    # TODO: clean this up
    def init_dataloaders(self) -> Dict[str, DataLoader]:
        train_dataloader = ViewsDataset(self.cfg, device=self.device, type='train', size=self.cfg.log.dataloader_size).dataloader()
        val_loader = ViewsDataset(self.cfg, device=self.device, type='val',
                                  size=self.cfg.render.eval_size).dataloader()
        # Will be used for creating the final video
        val_large_loader = ViewsDataset(self.cfg, device=self.device, type='val',
                                        size=self.cfg.render.full_eval_size).dataloader()
        dataloaders = {'train': train_dataloader, 'val': val_loader, 'val_large': val_large_loader}
        return dataloaders

    def init_logger(self):
        logger.remove()  # Remove default logger
        log_format = "<cyan>{time:YYYY-MM-DD HH:mm:ss}</cyan> <level>{message}</level>"
        logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True, format=log_format)
        logger.add(Path(self.exp_path) / 'log.txt', colorize=False, format=log_format)

    
    def update_visualization_textures(self):
        """Bakes the current MLP state into the texture image for rendering previews."""
        with torch.no_grad():
            # 1. Query the MLP for the full 2D grid (3D to 2D move)
            self.baked_texture = self.mesh_model.get_baked_texture()
            # This ensures that when you call export_mesh, it uses the NEW learned texture
            self.mesh_model.texture_img = self.baked_texture.detach()

    def train(self):
        self.mesh_model.train()
        
        # Initial Render of just the GT (Optional, but good for reference)
        with torch.no_grad():
            logger.info("Rendering initial ground truth reference...")
            gt_res = self.mesh_model.render_texture(
                self.cfg.render.viz_elev, 
                self.cfg.render.viz_azim, 
                self.cfg.render.viz_radius, 
                self.gt_texture # The original high-res image
            )
            self.save_renders(self.exp_path, gt_res['image'], name="renders/GROUND_TRUTH_TARGET.png")
        
        train_steps_per_epoch = len(self.dataloaders['train'])
        total_steps = self.cfg.optim.epochs * train_steps_per_epoch
        pbar = tqdm(total=total_steps, initial=0, desc="Optimizing")
        global_step = 0

        while self.epoch < self.cfg.optim.epochs:
            for data in self.dataloaders['train']:
                self.optim.zero_grad()

                if self.cfg.texture.sample_points:
                    sampled_indices = torch.randint(0, self.mesh_model.surface_points.shape[0], (self.cfg.texture.mlp_batch_size,))
                    network_input = self.mesh_model.surface_points[sampled_indices]
                    targets = self.target_colors[sampled_indices]
                else:
                    network_input = self.mesh_model.surface_points
                    targets = self.target_colors

                preds = self.mesh_model(network_input)
                loss = F.mse_loss(preds['pred_rgb'], targets)

                loss.backward()
                self.optim.step()
                
                # Intermediate visualization (MLP Progress Only)
                if global_step % self.cfg.log.log_interval_viz == 0:
                    self.update_visualization_textures()
                    Trainer.visualize_mesh(
                        cfg=self.cfg, 
                        mesh_model=self.mesh_model, 
                        output_path=self.exp_path, 
                        name=f"step_{global_step}",
                        gt_texture=self.gt_texture
                    )
                    save_model(self.mesh_model, os.path.join(self.exp_path, "model.pth"))
                
                if global_step % self.cfg.log.log_interval == 0:
                    logger.info(f"Step: {global_step} | Epoch: {self.epoch} | Loss: {loss.item():.6f}")

                global_step += 1
                pbar.update(1)
            self.epoch += 1
        
        pbar.close()

        # Final Comparison Render (GT on top, Prediction on bottom)
        logger.info("Training complete. Generating final comparison...")
        self.update_visualization_textures() # Final high-res bake
        # From Line 163 (after the loop)
        Trainer.visualize_mesh(
            cfg=self.cfg,                       # 1
            mesh_model=self.mesh_model,         # 2
            output_path=self.exp_path,          # 3 (Moved up)
            name="FINAL_RESULT",                # 4 (Moved up)
            gt_texture=self.gt_texture,         # 5 (Moved down)
            target_colors=self.target_colors    # 6
        )

        # 1. Save the point cloud (optional)

        self.mesh_model.export_ply(os.path.join(self.exp_path, "meshes"), file_name="final_points")

        # 2. Bake and Save the actual Texture and OBJ for Blender/Unity
        baked_tex = self.mesh_model.get_baked_texture()
        self.mesh_model.export_mesh(self.exp_path / "meshes", baked_tex, file_name="final_textured_car")

    @staticmethod
    def save_renders(dir, rendered_images, name):
        torchvision.utils.save_image(rendered_images, os.path.join(dir, name))

    @staticmethod
    def visualize_mesh(cfg, mesh_model, output_path, name, gt_texture=None, target_colors=None):
        mesh_model.eval() 
        with torch.no_grad():
            # 1. Prediction (MLP Brain)
            high_res_texture = mesh_model.get_baked_texture() 
            res_pred = mesh_model.render_texture(
                cfg.render.viz_elev, 
                cfg.render.viz_azim, 
                cfg.render.viz_radius, 
                high_res_texture, 
                lighting=cfg.render.lighting
            )
            pred_img = res_pred['image'].squeeze(0)

            if target_colors is not None:
                # 2. Ground Truth (The original PNG we pass in)
                res_gt = mesh_model.render_texture(
                    cfg.render.viz_elev, 
                    cfg.render.viz_azim, 
                    cfg.render.viz_radius, 
                    gt_texture, # <--- Pass this explicitly
                    lighting=cfg.render.lighting
                )
                gt_img = res_gt['image'].squeeze(0)
                
                padding = torch.ones(3, gt_img.shape[1], 10).to(gt_img.device)
                # Force both to be 3D [C, H, W] before concatenating
                gt_3d = gt_img.squeeze(0) if gt_img.dim() == 4 else gt_img
                pred_3d = pred_img.squeeze(0) if pred_img.dim() == 4 else pred_img
                padding = torch.ones(3, gt_3d.shape[1], 10).to(gt_3d.device)
                # Use dim=2 if you want them side-by-side
                final_output = torch.cat([gt_3d, padding, pred_3d], dim=2)
                file_name = f"renders/{name}_comparison.png"
            else:
                final_output = pred_img
                file_name = f"renders/{name}.png"

            os.makedirs(os.path.join(output_path, "renders"), exist_ok=True)
            torchvision.utils.save_image(final_output, os.path.join(output_path, file_name))
        
        mesh_model.train()

    def load_model(self, model_path, strict=True):
        logger.info(f"Loading model from {model_path}")
        self.mesh_model = load_model(self.mesh_model, model_path, strict=strict)

    @staticmethod
    def inference(cfg, output_path=None, model_path=None, threshold=0.5):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Create output paths
        if output_path is None:
            output_path = cfg.log.exp_dir
        render_path = os.path.join(output_path, "renders")
        Path(render_path).mkdir(parents=True, exist_ok=True)
        mesh_path = os.path.join(output_path, "meshes")
        Path(mesh_path).mkdir(parents=True, exist_ok=True)

        # Load pre-trained model
        mesh_model = MeshModel(
            cfg,
            render_grid_size=cfg.render.render_size,
            texture_resolution=cfg.texture.texture_resolution,
            device=device,
        ).to(device)
        if model_path is None:
            model_path = output_path + "/model.pth"
        load_model(mesh_model, model_path, strict=False)
        mesh_model.eval()

       
        # Initialize visualization
        if cfg.render.inference_azim is None:
            cfg.render.viz_elev = torch.deg2rad(torch.Tensor(cfg.render.viz_elev).to(device) + cfg.render.init_elev)
            cfg.render.viz_azim = torch.deg2rad(torch.Tensor(cfg.render.viz_azim).to(device) + cfg.render.init_azim)
            cfg.render.viz_radius = torch.Tensor([cfg.render.viz_radius]).to(device).repeat(cfg.render.viz_elev.shape[0])
            cfg.render.viz_lights = torch.Tensor(cfg.render.inference_viz_lights).to(device)
        else:
            cfg.render.viz_elev = torch.deg2rad(torch.Tensor([cfg.render.inference_elev]).to(device) + cfg.render.init_elev)
            cfg.render.viz_azim = torch.deg2rad(torch.Tensor([cfg.render.inference_azim]).to(device) + cfg.render.init_azim)
            cfg.render.viz_radius = torch.Tensor([cfg.render.viz_radius]).to(device)
            cfg.render.viz_lights = torch.Tensor((1.5, 0., 1., 1., 0., 0., 0., 0., 0.)).to(device)

        # Predict textures with pre-trained model
        # Predict textures with pre-trained model
        from PIL import Image
        import torchvision.transforms as T
        
        # Load the ground truth texture to satisfy the visualize_mesh requirement
        gt_img = Image.open(cfg.texture.texture_map).convert("RGB")
        gt_img = T.ToTensor()(gt_img).to(device)

        with torch.no_grad():
            # Pass everything by name (keyword) to avoid order confusion
            Trainer.visualize_mesh(
                cfg=cfg, 
                mesh_model=mesh_model, 
                output_path=output_path, 
                name="inference_result",
                gt_texture=gt_img
            )
            
            # 3. Export the 3D-colored vertex mesh
            baked_tex = mesh_model.get_baked_texture()
            # 2. Export the .obj and the .png texture map together
            mesh_out_path = os.path.join(output_path, "meshes")
            os.makedirs(mesh_out_path, exist_ok=True)
            mesh_model.export_mesh(mesh_out_path, baked_tex, file_name="inference_textured_car")

            # 3. Optional: Keep the point cloud for debugging
            mesh_model.export_ply(mesh_out_path, file_name="inference_points")
            
        logger.info('Finished inference!')
