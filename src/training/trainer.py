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
        # self.diffusion = self.init_diffusion()

        # # Initialize text embeddings
        # self.preprocess_text()
        # self.text_z, self.text_z_neg = self.calc_text_embeddings(self.cfg.guidance.localization_prompt)
        # self.style_text_z, self.style_text_z_neg = self.calc_text_embeddings(self.cfg.guidance.style_prompt)
        # self.background_text_z, self.background_text_z_neg = self.calc_text_embeddings(self.cfg.guidance.background_prompt)
        # del self.diffusion.pipe.text_encoder # delete text encoder to save memory
        self.target_colors = self.mesh_model.get_ground_truth_colors()
        torch.cuda.empty_cache()

        # Initialize optimizer and dataloader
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
        # c1, c2 = self.colors[0], self.colors[1]
        # self.c1 = c1.unsqueeze(0).repeat(1, self.mesh_model.texture_resolution, self.mesh_model.texture_resolution, 1).permute(0, 3, 1, 2)
        # self.c2 = c2.unsqueeze(0).repeat(1, self.mesh_model.texture_resolution, self.mesh_model.texture_resolution, 1).permute(0, 3, 1, 2)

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
        # with torch.no_grad():
        #     # 1. Get current MLP predictions for the whole mesh
        #     preds = self.mesh_model(self.mesh_model.surface_points)
        #     pred_rgbs = preds['pred_rgb']
        #     texel_indices = self.mesh_model.texel_indices
            
        #     # 2. Bake the predicted RGB values into a 2D texture map
        #     all_channels = []
        #     for rgb_idx in range(3):
        #         channel = bake_surface_features(
        #             pred_rgbs[:, rgb_idx],
        #             texel_indices,
        #             self.mesh_model.texture_img[0, rgb_idx, :, :].clone().detach(),
        #         )
        #         all_channels.append(channel)
            
        #     # 3. Update the main texture image
        #     self.mesh_model.texture_img = torch.stack(all_channels, dim=0).unsqueeze(0)
            
        #     # 4. Prepare tensors for the renderer (Transposing/Flipping to match UV space)
        #     # This is what the 'Style' render pass uses
        #     self.mesh_model.masked_texture_img = self.mesh_model.texture_img.transpose(2, 3).flip(2)

        #     # 5. Dummy initialization for other render passes to prevent crashes
        #     # Since we aren't doing 'Localization' anymore, we just fill these with defaults
        #     # This makes the 'Localization' render pass show a solid color (using your c1/c2)
        #     # 5. Dummy initialization for other render passes
        #     probs = torch.ones_like(self.mesh_model.texture_img) 
        #     curr_device = probs.device
        #     curr_dtype = probs.dtype
            
        #     # Corrected step 5
        #     self.mesh_model.binary_texture_img = (probs * self.c1.to(device=curr_device, dtype=curr_dtype) + 
        #                                         (1 - probs) * self.c2.to(device=curr_device, dtype=curr_dtype))
        #     self.mesh_model.masked_background_texture_img = self.mesh_model.masked_texture_img
        pass 

    def train(self):
        self.mesh_model.train()
        
        # Initial Render of just the GT (Optional, but good for reference)
        with torch.no_grad():
            logger.info("Rendering initial ground truth reference...")
            gt_res = self.mesh_model.render_vertices(
                self.cfg.render.viz_elev, 
                self.cfg.render.viz_azim, 
                self.cfg.render.viz_radius, 
                self.target_colors,
                dims=(1024, 1024) # Add this to force higher resolution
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
                    Trainer.visualize_mesh(self.cfg, self.mesh_model, output_path=self.exp_path, name=f"step_{global_step}")
                    save_model(self.mesh_model, os.path.join(self.exp_path, "model.pth"))
                
                if global_step % self.cfg.log.log_interval == 0:
                    logger.info(f"Step: {global_step} | Epoch: {self.epoch} | Loss: {loss.item():.6f}")

                global_step += 1
                pbar.update(1)
            self.epoch += 1
        
        pbar.close()

        # Final Comparison Render (GT on top, Prediction on bottom)
        logger.info("Training complete. Generating final comparison...")
        Trainer.visualize_mesh(
            self.cfg, 
            self.mesh_model, 
            output_path=self.exp_path, 
            name="FINAL_RESULT", 
            target_colors=self.target_colors # Trigger side-by-side
        )

        self.mesh_model.export_ply(os.path.join(self.exp_path, "meshes"), file_name="final_3d_result")

    @staticmethod
    def save_renders(dir, rendered_images, name):
        torchvision.utils.save_image(rendered_images, os.path.join(dir, name))

    @staticmethod
    def visualize_mesh(cfg, mesh_model, output_path, name, target_colors=None):
        mesh_model.eval() 
        with torch.no_grad():
            # 1. Get MLP Predictions
            preds = mesh_model(mesh_model.surface_points)
            pred_rgbs = preds['pred_rgb']

            # 2. Render Prediction View
            res_pred = mesh_model.render_vertices(
                cfg.render.viz_elev, 
                cfg.render.viz_azim, 
                cfg.render.viz_radius, 
                pred_rgbs
            )
            img = res_pred['image']

            # 3. Handle Comparison mode
            if target_colors is not None:
                res_gt = mesh_model.render_vertices(
                    cfg.render.viz_elev, 
                    cfg.render.viz_azim, 
                    cfg.render.viz_radius, 
                    target_colors
                )
                gt_img = res_gt['image']
                
                if gt_img.dim() == 4: gt_img = gt_img.squeeze(0)
                if img.dim() == 4: img = img.squeeze(0)
                
                padding = torch.ones(3, 10, gt_img.shape[2]).to(gt_img.device)
                img = torch.cat([gt_img, padding, img], dim=1)
                
                file_save_name = f"renders/{name}_comparison.png"
            else:
                # YOU NEED THIS ELSE BRANCH
                if img.dim() == 4: img = img.squeeze(0)
                file_save_name = f"renders/{name}.png"
            
            # This line must be inside the with torch.no_grad() and after file_save_name is set
            Trainer.save_renders(output_path, img, name=file_save_name)
        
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

        # # Set colors
        # c1 = torch.Tensor([0.8, 1.0, 0.0]).to(device)
        # c2 = torch.Tensor([0.71, 0.71, 0.71]).to(device)
        # c1 = c1.unsqueeze(0).repeat(1, mesh_model.texture_resolution, mesh_model.texture_resolution, 1).permute(0, 3, 1, 2)
        # c2 = c2.unsqueeze(0).repeat(1, mesh_model.texture_resolution, mesh_model.texture_resolution, 1).permute(0, 3, 1, 2)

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
        with torch.no_grad():
            Trainer.visualize_mesh(cfg, mesh_model, output_path=output_path, name="inference_result")
            
            # 3. Export the 3D-colored vertex mesh
            mesh_out_path = os.path.join(output_path, "meshes")
            os.makedirs(mesh_out_path, exist_ok=True)
            mesh_model.export_ply(mesh_out_path, file_name="inference_3d_result")
            # preds = mesh_model(mesh_model.surface_points)
            # texel_indices = mesh_model.texel_indices

            # # Localization branch
            # pred_probs = preds['pred_prob']
            # # FIX: Slice to 2D for the bake function template
            # mesh_model.texture_prob = bake_surface_features(
            #     pred_probs,
            #     texel_indices,
            #     mesh_model.texture_prob[0, 0, :, :].clone().detach(),
            #     anti_aliasing=cfg.texture.bake_anti_aliasing,
            # ).unsqueeze(0).unsqueeze(0) 
            
            # # Align orientation [2, 3] and flip [2] to match texture_img
            # probs = mesh_model.texture_prob.repeat(1, 3, 1, 1).transpose(2, 3).flip(2)

            # # Texture branch
            # pred_rgbs = preds['pred_rgb']
            # all_channels = []
            # for rgb_idx in range(3):
            #     single_channel = bake_surface_features(
            #         pred_rgbs[:, rgb_idx],
            #         texel_indices,
            #         mesh_model.texture_img[0, rgb_idx, :, :].clone().detach(),
            #         anti_aliasing=cfg.texture.bake_anti_aliasing,
            #     )
            #     all_channels.append(single_channel)
            # mesh_model.texture_img = torch.stack(all_channels, dim=0).unsqueeze(0)
            # texture_img = mesh_model.texture_img.transpose(2, 3).flip(2)

            # # Background texture branch
            # pred_rgbs_bg = preds['pred_rgb_bg']
            # all_channels_bg = [] # Clean list for BG
            # for rgb_idx in range(3):
            #     single_channel = bake_surface_features(
            #         pred_rgbs_bg[:, rgb_idx],
            #         texel_indices,
            #         mesh_model.texture_img[0, rgb_idx, :, :].clone().detach(),
            #         anti_aliasing=cfg.texture.bake_anti_aliasing,
            #     )
            #     all_channels_bg.append(single_channel)
            
            # background_img_tensor = torch.stack(all_channels_bg, dim=0).unsqueeze(0)
            # background_img = background_img_tensor.transpose(2, 3).flip(2)

            # # Perform masks with the predicted localization
            # # FIX: Binary mask prevents "blurry/transparent" object edges
            # mask = (probs > threshold).float()
            
            # mesh_model.binary_texture_img = mask * c1 + (1 - mask) * c2
            # mesh_model.masked_texture_img = mask * texture_img + (1 - mask) * c2
            
            # # FIX: Use texture_img (the object) over background_img (the environment)
            # mesh_model.masked_background_texture_img = mask * texture_img + (1 - mask) * background_img

            # # Save renders
            # Trainer.visualize_mesh(cfg, mesh_model, output_path=output_path, name="inference", texture_lighting=cfg.render.inference_texture_lighting)
            # # Export mesh
            # # Create the directory if it doesn't exist
            # mesh_path = os.path.join(output_path, "meshes")
            # os.makedirs(mesh_path, exist_ok=True)

            # # Export the 3D-colored vertex mesh (The PLY format we added)
            # self.mesh_model.export_ply(mesh_path, file_name="final_3d_painted_mesh")

        logger.info('Finished inference!')
