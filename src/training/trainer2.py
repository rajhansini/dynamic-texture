import os
import torch
import torchvision
import torch.nn.functional as F
import json
from utils import save_model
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
# from guidance.csd import CSD



class Trainer:
    def __init__(self, cfg: TrainConfig):
        seed_everything(cfg.optim.seed)
        self.cfg = cfg
        self.exp_path = Path(self.cfg.log.exp_dir)
        self.exp_path.mkdir(parents=True, exist_ok=True)
        
        for p in ["renders", "textures", "meshes"]:
            (self.exp_path / p).mkdir(parents=True, exist_ok=True)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.epoch = 0
        self.init_logger()
        self.mesh_model = self.init_mesh()
        self.optim = self.init_optimizer()

        # --- CAMERA CONSTANTS ---
        rad = self.cfg.render.viz_radius[0] if isinstance(self.cfg.render.viz_radius, list) else self.cfg.render.viz_radius
        self.fixed_radius = torch.tensor([float(rad)], device=self.device)

        # --- MULTI-VIEW CONFIGURATION ---
        self.target_data = []
        target_dir = Path("/net/projects/ranalab/rajhansini/dynamic_texture/src/renders_of_mv_adaptor_results_gt/demo_test/demo_test_shaded")
        mesh_name = Path(self.cfg.mesh.path).stem

        # UPDATED: Define 8 standard training angles instead of 4
        self.train_elevations = torch.tensor([0.0, 0.0, 0.0, 0.0, 89.9, -89.9], device=self.device)
        self.train_azimuths = torch.tensor([0.0, 90.0, 180.0, 270.0, 0.0, 0.0], device=self.device)

        # Check for v0 as the trigger for training
        first_view_path = target_dir / f"{mesh_name}_v0.png"

        if first_view_path.exists():
            logger.info(f"Multi-view targets found for {mesh_name}. Loading 6 views...")
            with torch.no_grad():
                # This loop now iterates through all 8 angles defined above
                for i, (e, a) in enumerate(zip(self.train_elevations, self.train_azimuths)):
                    path = target_dir / f"{mesh_name}_v{i}.png"
                    if path.exists():
                        img = torchvision.io.read_image(str(path)).to(self.device).float() / 255.0
                        if img.shape[0] == 4: 
                            img = img[:3]
                        
                        img = F.interpolate(img.unsqueeze(0), 
                                            size=(self.cfg.render.render_size, self.cfg.render.render_size))
                        
                        self.target_data.append({
                            "img": img.squeeze(0),
                            "elev": e,
                            "azim": a
                        })
            logger.info(f"Loaded {len(self.target_data)} target views.")
        # --- VIZ SETUP ---
        self.cfg.render.viz_elev = torch.deg2rad(torch.Tensor(self.cfg.render.viz_elev).to(self.device) + self.cfg.render.init_elev)
        self.cfg.render.viz_azim = torch.deg2rad(torch.Tensor(self.cfg.render.viz_azim).to(self.device) + self.cfg.render.init_azim)
        self.cfg.render.viz_radius = torch.Tensor([self.cfg.render.viz_radius]).to(self.device).flatten()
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

    def train(self):
        # 1. Initialize history and paths
        self.loss_history = []  
        exp_name = self.exp_path.name
        mesh_name = Path(self.cfg.mesh.path).stem 
        target_dir = Path("/net/projects/ranalab/rajhansini/dynamic_texture/src/renders_of_mv_adaptor_results_gt/demo_test/demo_test_shaded")

        
        # Check for target images
        first_target_path = target_dir / f"{mesh_name}_v0.png"
        
        # --- MODE A: INITIAL REFERENCE RENDERS ---
        if not first_target_path.exists():
            self.mesh_model.eval()
            with torch.no_grad():
                logger.info(f"--- MODE A: GENERATING 6 REFERENCE VIEWS ---")
                for i, (e, a) in enumerate(zip(self.train_elevations, self.train_azimuths)):
                    outputs = self.mesh_model.render(
                        elev=e.unsqueeze(0), 
                        azim=a.unsqueeze(0), 
                        radius=self.fixed_radius
                    )
                    ref_render = outputs[0]['image']
                    save_filename = f"renders/{mesh_name}_v{i}_ref.png"
                    self.save_renders(self.exp_path, ref_render, name=save_filename)
                
                logger.info(f"6 Reference renders saved to {self.exp_path}/renders/")
                return 

        # --- MODE B: TRAINING ---
        if len(self.target_data) == 0:
            raise ValueError(f"Target data is empty. Ensure images are in {target_dir}")

        self.mesh_model.train()
        pbar = tqdm(total=self.cfg.optim.epochs, initial=self.epoch)
        
        while self.epoch < self.cfg.optim.epochs:
            pbar.update(1)
            self.mesh_model.bake_texture() 
            self.optim.zero_grad()
            
            total_loss = 0
            for target in self.target_data:
                outputs = self.mesh_model.render(
                    elev=target["elev"].unsqueeze(0), 
                    azim=target["azim"].unsqueeze(0), 
                    radius=self.fixed_radius
                )
                pred_img = outputs[0]['image'].squeeze(0) # [3, H, W]
                gt_img = target["img"]                    # [3, H, W]

                # 1. Create a Mask: Only look at pixels that ARE NOT background
                # Assuming white background (1.0). Threshold 0.95 catches off-white.
                mask = (gt_img < 0.95).any(dim=0, keepdim=True) # [1, H, W]

                # 2. Calculate Masked MSE
                # This forces the MLP to ignore the white void and focus on the mesh
                total_loss += F.mse_loss(pred_img * mask, gt_img * mask)
            
            # avg_loss = total_loss / len(self.target_data)
            # avg_loss.backward()
            # 1. Calculate Masked MSE (Forces focus on character, ignores background)
            avg_render_loss = total_loss / len(self.target_data)
            
            # 2. Calculate TV Loss (Forces color to bleed into grey patches)
            diff_h = torch.abs(self.mesh_model.texture_img[:, :, 1:, :] - self.mesh_model.texture_img[:, :, :-1, :]).mean()
            diff_w = torch.abs(self.mesh_model.texture_img[:, :, :, 1:] - self.mesh_model.texture_img[:, :, :, :-1]).mean()
            tv_loss = (diff_h + diff_w) * 0.01 
            
            # 3. Combine and BACKWARD
            avg_loss = avg_render_loss + tv_loss
            avg_loss.backward()  # <--- THIS WAS MISSING!
            
            self.optim.step()
            self.optim.zero_grad()

            # Track and Plot Loss
            current_loss = avg_loss.item()
            self.loss_history.append(current_loss)
            
            # Logging & Live Plotting
            if self.epoch % self.cfg.log.log_interval == 0:
                logger.info(f"Epoch: {self.epoch} | Avg Loss: {current_loss:.6f}")
                
                # Plotting logic
                try:
                    import matplotlib.pyplot as plt
                    plt.figure(figsize=(10, 5))
                    plt.plot(self.loss_history, color='blue', label='Train Loss')
                    plt.yscale('log') 
                    plt.title(f"Live Training: {mesh_name}")
                    plt.xlabel("Iteration")
                    plt.ylabel("Loss")
                    plt.grid(True, which="both", alpha=0.3)
                    plt.savefig(str(self.exp_path / 'live_loss_curve.png'))
                    plt.close()
                except Exception as e:
                    logger.error(f"Plotting failed: {e}")

            # Periodic Snapshots
            # --- DEBUG: FORCE SAVE TEXTURE ---
            if self.epoch % self.cfg.log.log_interval_viz == 0:
                self.visualize_mesh(self.cfg, self.mesh_model, self.exp_path, f"iter_{self.epoch}")
                
                # Add this specific line to check the 2D texture map
                tex_save_path = self.exp_path / f"textures/tex_iter_{self.epoch}.png"
                torchvision.utils.save_image(self.mesh_model.texture_img, tex_save_path)
                logger.info(f"Debug texture saved to {tex_save_path}")
            
            self.epoch += 1
            
        # --- FINAL EXPORT ---
        torch.save(self.mesh_model.state_dict(), self.exp_path / "model.pth")
        self.mesh_model.export_mesh(
            self.exp_path, 
            texture=self.mesh_model.texture_img, 
            file_name=f"meshes/{exp_name}_final"
        )
        logger.info(f"--- TRAINING COMPLETE: Model and Mesh exported to {self.exp_path} ---")

        
    @staticmethod
    def save_renders(dir, rendered_images, name):
        torchvision.utils.save_image(rendered_images, os.path.join(dir, name))

    @staticmethod
    def visualize_mesh(cfg, mesh_model, output_path, name, texture_lighting=False):
        mesh_model.eval()
        device = mesh_model.device
        with torch.no_grad():
            # 1. Match your Ground Truth 6-view "Box" configuration
            sample_elev = torch.tensor([0.0, 0.0, 0.0, 0.0, 89.9, -89.9], device=device)
            sample_azim = torch.tensor([0.0, 90.0, 180.0, 270.0, 0.0, 0.0], device=device)
            
            # 2. Setup Radius
            if isinstance(cfg.render.viz_radius, (list, torch.Tensor)):
                rad = float(cfg.render.viz_radius[0])
            else:
                rad = float(cfg.render.viz_radius)
            sample_rad = torch.ones_like(sample_azim) * rad

            # 3. Setup Lighting (ensure it matches the 6 views)
            lights = cfg.render.viz_lights
            if lights.ndim == 1:
                lights = lights.unsqueeze(0)
            
            # Repeat lighting for all 6 views if not already provided
            if lights.shape[0] != sample_azim.shape[0]:
                lights = lights[0:1].repeat(sample_azim.shape[0], 1)

            # 4. Render
            render_out = mesh_model.render(
                sample_elev, 
                sample_azim, 
                sample_rad, 
                lights=lights, 
                texture_lighting=texture_lighting
            )
            
            # render_out[0]['image'] shape is [6, 3, H, W]
            style_render = render_out[0]['image'] 
            
            # 5. Create Grid: nrow=4 puts the 4 sides on row 1, top/bottom on row 2
            style_render = torchvision.utils.make_grid(style_render, nrow=4, padding=2)
            
            Trainer.save_renders(output_path, style_render, name=f"renders/{name}.png")
            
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

        # Set colors
        c1 = torch.Tensor([0.8, 1.0, 0.0]).to(device)
        c2 = torch.Tensor([0.71, 0.71, 0.71]).to(device)
        c1 = c1.unsqueeze(0).repeat(1, mesh_model.texture_resolution, mesh_model.texture_resolution, 1).permute(0, 3, 1, 2)
        c2 = c2.unsqueeze(0).repeat(1, mesh_model.texture_resolution, mesh_model.texture_resolution, 1).permute(0, 3, 1, 2)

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
            preds = mesh_model(mesh_model.surface_points)
            texel_indices = mesh_model.texel_indices

           
            pred_rgbs = preds['pred_rgb']

            # Use our new helper to fill the 2D texture map with those colors
            mesh_model.bake_texture()
            # Save renders
            Trainer.visualize_mesh(cfg, mesh_model, output_path=output_path, name="inference", texture_lighting=cfg.render.inference_texture_lighting)

            # Export mesh
            mesh_model.export_mesh(output_path, texture=mesh_model.texture_img, file_name="meshes/inference_style")
            
            
        logger.info('Finished inference!')
