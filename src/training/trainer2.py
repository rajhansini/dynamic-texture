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


class Trainer:
    def __init__(self, cfg: TrainConfig):
        seed_everything(cfg.optim.seed)
        self.cfg = cfg
        self.exp_path = Path(self.cfg.log.exp_dir)
        self.exp_path.mkdir(parents=True, exist_ok=True)

        # 1. Clean Path Setup (Adopted from your snippet)
        for p in ["renders", "textures", "meshes"]:
            (self.exp_path / p).mkdir(parents=True, exist_ok=True)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.epoch = 0
        self.init_logger()
        
        # 2. Model & GT Texture Initialization
        self.mesh_model = self.init_mesh()

        if hasattr(self.cfg.texture, 'texture_map') and self.cfg.texture.texture_map:
            gt_tex = torchvision.io.read_image(self.cfg.texture.texture_map).to(self.device).float() / 255.0
            if gt_tex.shape[0] == 4: gt_tex = gt_tex[:3]
            self.gt_texture_map = F.interpolate(gt_tex.unsqueeze(0), 
                                            size=(self.cfg.texture.texture_resolution, self.cfg.texture.texture_resolution))
        else:

            raise ValueError("Mofo, you need to provide a texture.texture_map in the command line!")

        self.target_data = []
        train_elevs = torch.tensor([0.0], device=self.device)
        train_azims = torch.tensor([90.0], device=self.device)
        
        # Use radius from config
        rad_val = self.cfg.render.viz_radius[0] if isinstance(self.cfg.render.viz_radius, list) else self.cfg.render.viz_radius
        self.fixed_radius = torch.tensor([float(rad_val)], device=self.device)

        # Convert to tensor, take only the first light setup [1, 9], and move to device
        all_lights = torch.Tensor(self.cfg.render.viz_lights).to(self.device)
        self.cfg.render.viz_lights = all_lights[0:1] # This forces the shape to [1, 9]
        lights_tensor = torch.Tensor(self.cfg.render.viz_lights).to(self.device)

        # Load video frames folder from texture_map path
        base_path = Path(self.cfg.texture.texture_map)
        logger.info(f"Loading 30 frames from {base_path}...")
        
        for f in range(1, 31):
            view_path = base_path / f"frame_{f:04d}.png"
            img = torchvision.io.read_image(str(view_path)).to(self.device).float() / 255.0
            if img.shape[0] == 4: img = img[:3]
            img = F.interpolate(img.unsqueeze(0), size=(self.cfg.render.render_size, self.cfg.render.render_size)).squeeze(0)
            
            self.target_data.append({
                "img": img.cpu(),
                "t": (f - 1) / 29.0, # Time normalized 0.0 to 1.0
                "elev": train_elevs[0].detach().cpu(),
                "azim": train_azims[0].detach().cpu()
            })


            # --- DEBUG STEP: SAVE GT IMMEDIATELY ---
        # --- DEBUG SNIPPET ---
        from torchvision.utils import make_grid, save_image

        logger.info("STOP! Checking if Ground Truth is broken...")
        # Creates a grid of the 6 views: [Front, Right, Back, Left, Top, Bottom]
        gt_grid = make_grid(gt_renders['image'], nrow=3, padding=2)
        debug_file = self.exp_path / "renders" / "debug_ground_truth_views.png"
        save_image(gt_grid, debug_file)
        logger.info(f"Check this file: {debug_file}")
        # ---------------------
        # ---------------------------------------
        # 4. Adopted: Optimizer and Loss Tracking
        self.optim = self.init_optimizer()
        self.loss_history = [] # Replaces 'self.losses' to match our plotting logic


        

    def init_mesh(self):
        return MeshModel(
            self.cfg,
            render_grid_size=self.cfg.render.render_size,
            texture_resolution=self.cfg.texture.texture_resolution,
            device=self.device,
        ).to(self.device)


    def init_optimizer(self):
        optim = torch.optim.Adam(self.mesh_model.get_params(), self.cfg.optim.lr)
        return optim


    def init_logger(self):
        logger.remove()  # Remove default logger
        log_format = "<cyan>{time:YYYY-MM-DD HH:mm:ss}</cyan> <level>{message}</level>"
        logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True, format=log_format)
        logger.add(Path(self.exp_path) / 'log.txt', colorize=False, format=log_format)

    # def calculate_tv_loss(self):
    #     """Standard Total Variation loss to ensure the texture isn't noisy."""
    #     tex = self.mesh_model.texture_img
    #     tv_h = torch.pow(tex[:, :, 1:, :] - tex[:, :, :-1, :], 2).mean()
    #     tv_w = torch.pow(tex[:, :, :, 1:] - tex[:, :, :, :-1], 2).mean()
    #     return tv_h + tv_w

    def train(self):
        self.loss_history = []
        mesh_name = Path(self.cfg.mesh.path).stem
        
        self.mesh_model.train()
        pbar = tqdm(total=self.cfg.optim.epochs, initial=self.epoch)
        
        while self.epoch < self.cfg.optim.epochs:
            pbar.update(1)
            self.optim.zero_grad()
            # baked_tex = self.mesh_model.get_baked_texture()
            # self.mesh_model.texture_img = baked_tex.detach().clone()
            
            total_loss = 0
            batch_indices = torch.randperm(len(self.target_data))[:4]


            for idx in batch_indices:
                target = self.target_data[idx]
                
                # Call get_baked_texture with the time parameter 't'
                baked_tex = self.mesh_model.get_baked_texture(t=target["t"])
                
                outputs = self.mesh_model.render(
                    elev=target["elev"].to(self.device).unsqueeze(0), 
                    azim=target["azim"].to(self.device).unsqueeze(0), 
                    radius=self.fixed_radius,
                    lights=self.cfg.render.viz_lights,
                    texture=baked_tex
                )
                
                pred_img = outputs[0]['image'].squeeze(0)
                gt_img = target["img"].to(self.device)
                mask = (gt_img < 0.95).any(dim=0, keepdim=True)
                total_loss += F.mse_loss(pred_img * mask, gt_img * mask)
            
            avg_loss = (total_loss / len(self.target_data))
            avg_loss.backward()  
            self.optim.step()

            self.loss_history.append(avg_loss.item())
            
            # Intermediate Visualization
            if self.epoch % self.cfg.log.log_interval_viz == 0:
                self.visualize_mesh(self.cfg, self.mesh_model, self.exp_path, f"iter_{self.epoch}", self.gt_texture_map)
            
            self.epoch += 1

        # --- FINAL PLOT LOGIC (Matches your screenshot) ---
        try:
            import matplotlib
            matplotlib.use('Agg') # Force headless mode so it doesn't crash on servers
            import matplotlib.pyplot as plt
            plt.figure(figsize=(12, 6))
            plt.plot(self.loss_history, linewidth=1.5)
            plt.yscale('log') # Use log scale for convergence visualization
            plt.title("Training Convergence Behavior")
            plt.xlabel("Iteration")
            plt.ylabel("Loss")
            plt.grid(True, which="both", ls="-", alpha=0.5)
            plt.tight_layout()
            
            # Save final version
            plot_path = self.exp_path / 'final_convergence_plot.png'
            plt.savefig(str(plot_path), dpi=300)
            logger.info(f"Final plot saved to {plot_path}")
            plt.close()
        except Exception as e:
            logger.error(f"Could not generate final plot: {e}")


        # --- FINAL DIFFERENCE MAPS ---
        logger.info("Generating final difference maps for 12 views...")
        final_diff_dir = self.exp_path / "final_diff_maps"
        final_diff_dir.mkdir(exist_ok=True)
        
        # 1. Define View Setup
        # can_elev = torch.tensor([0.0, 0.0, 0.0, 0.0, 89.9, -89.9], device=self.device)
        # can_azim = torch.tensor([0.0, 90.0, 180.0, 270.0, 0.0, 0.0], device=self.device)
        # int_elev = torch.zeros(6, device=self.device)
        # int_azim = torch.tensor([45.0, 135.0, 225.0, 315.0, 60.0, 300.0], device=self.device)
        all_elev = torch.tensor([0.0], device=self.device)
        all_azim = torch.tensor([90.0], device=self.device)
        all_rad = torch.ones_like(all_azim) * self.fixed_radius

        # 2. Compute Maps
        with torch.no_grad():
            self.mesh_model.eval() # Freeze state for inference
            
            pred_out = self.mesh_model.render(elev=all_elev, azim=all_azim, radius=all_rad, lights=self.cfg.render.viz_lights)
            gt_out = self.mesh_model.render_texture(elev=all_elev, azim=all_azim, radius=all_rad, lights=self.cfg.render.viz_lights, texture=self.gt_texture_map)
            
            diff_maps = torch.abs(gt_out['image'] - pred_out[0]['image']).mean(dim=1, keepdim=True)
            for i in range(diff_maps.shape[0]):
                torchvision.utils.save_image(diff_maps[i], final_diff_dir / f"final_diff_view_{i}.png")
            
            self.mesh_model.train() # Reset to training state
            
        logger.info(f"Final difference maps saved to {final_diff_dir}")


        # Final Export
        self.mesh_model.export_mesh(self.exp_path, self.mesh_model.texture_img, f"{mesh_name}_final")
        # Save weights so inference can load them
        save_model(self.mesh_model, str(self.exp_path / "model.pth"))
        logger.info(f"Model saved to {self.exp_path / 'model.pth'}")
        

    @staticmethod
    def save_renders(dir, rendered_images, name):
        torchvision.utils.save_image(rendered_images, os.path.join(dir, name))

    @staticmethod
    def visualize_mesh(cfg, mesh_model, output_path, name, gt_texture_map=None):
        """
        Renders a side-by-side comparison of GT Texture vs MLP Prediction.
        Uses 12 views: 6 Canonical (Training) + 6 Intermediate (Generalization Test).
        """
        mesh_model.eval() 
        device = mesh_model.device
        
        with torch.no_grad():
            # 1. SETUP IDENTICAL CAMERA ANGLES
            # Canonical Views (0, 90, 180, 270, Top, Bottom)
            can_elev = torch.tensor([0.0, 0.0, 0.0, 0.0, 89.9, -89.9], device=device)
            can_azim = torch.tensor([0.0, 90.0, 180.0, 270.0, 0.0, 0.0], device=device)
            
            # Intermediate Views (to check if MLP filled in the gaps smoothly)
            int_elev = torch.zeros(6, device=device)
            int_azim = torch.tensor([45.0, 135.0, 225.0, 315.0, 60.0, 300.0], device=device)

            all_elev = torch.cat([can_elev, int_elev])
            all_azim = torch.cat([can_azim, int_azim])
            
            # Handle radius (support both list/tensor or float from config)
            rad_val = cfg.render.viz_radius[0] if isinstance(cfg.render.viz_radius, (list, torch.Tensor)) else cfg.render.viz_radius
            all_rad = torch.ones_like(all_azim) * float(rad_val)

            # 2. DEFINE IDENTICAL RENDERING PARAMS
            render_kwargs = {
                'elev': all_elev,
                'azim': all_azim,
                'radius': all_rad,
                'lighting': cfg.render.lighting,
                'lights': cfg.render.viz_lights
            }

            # 3. RENDER MLP PREDICTION (Row 2)
            # Uses the 'texture_img' predicted by the MLP in bake_texture()
            pred_out = mesh_model.render(**render_kwargs)
            pred_images = pred_out[0]['image'] # [12, 3, H, W]
            pred_grid = torchvision.utils.make_grid(pred_images, nrow=6, padding=2)

            if gt_texture_map is not None:
                # 4. RENDER GROUND TRUTH (Row 1)
                # Uses the exact same cameras/lights but your original PNG
                gt_out = mesh_model.render_texture(
                    **render_kwargs,
                    texture=gt_texture_map
                )
                gt_images = gt_out['image'] # [12, 3, H, W]
                gt_grid = torchvision.utils.make_grid(gt_images, nrow=6, padding=2)

                # 5. VERTICAL STACK FOR COMPARISON
                # Top half = Original GT | Bottom half = MLP Prediction
                interleaved = torch.stack([gt_images, pred_images], dim=1).view(-1, 3, gt_images.shape[2], gt_images.shape[3])
                # Create a grid where each row is GT, Pred, GT, Pred...
                # 12 pairs = 24 images total. We set nrow=4 (or 6 pairs per row)
                final_output = torchvision.utils.make_grid(interleaved, nrow=4, padding=2)

                file_name = f"renders/{name}_side_by_side.png"
            else:
                final_output = pred_grid
                file_name = f"renders/{name}.png"

            # Save result
            os.makedirs(os.path.join(output_path, "renders"), exist_ok=True)
            torchvision.utils.save_image(final_output, os.path.join(output_path, file_name))
        
        mesh_model.train()
        
    def load_model(self, model_path, strict=True):
        logger.info(f"Loading model from {model_path}")
        self.mesh_model = load_model(self.mesh_model, model_path, strict=strict)

    
    @staticmethod
    def calculate_difference_map(gt_img, pred_img):
        """
        Calculates a heat-map of errors.
        Returns: [1, H, W] grayscale map where white = high error.
        """
        # Ensure they are on the same device and same shape
        diff = torch.abs(gt_img - pred_img)
        # Convert to grayscale: [3, H, W] -> [1, H, W]
        diff_map = torch.mean(diff, dim=0, keepdim=True)
        return diff_map
    
    @staticmethod
    def inference(cfg, output_path=None, model_path=None):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Setup paths
        if output_path is None:
            output_path = Path(cfg.log.exp_dir)
        else:
            output_path = Path(output_path)
            
        (output_path / "renders").mkdir(parents=True, exist_ok=True)
        (output_path / "meshes").mkdir(parents=True, exist_ok=True)

        # 2. Load pre-trained model
        mesh_model = MeshModel(
            cfg,
            render_grid_size=cfg.render.render_size,
            texture_resolution=cfg.texture.texture_resolution,
            device=device,
        ).to(device)
        
        if model_path is None:
            model_path = output_path / "model.pth"
            
        # Load the trained MLP weights
        load_model(mesh_model, str(model_path), strict=False)
        mesh_model.eval()

        # 3. Predict & Generate Texture (The "2D Texturing Method")
        with torch.no_grad():
            logger.info("Generating texture from MLP using get_baked_texture...")
            
            # This calls the specific function you identified to get the [1, 3, H, W] map
            baked_texture = mesh_model.get_baked_texture()
            
            # Update the model's internal buffer for export/rendering
            mesh_model.texture_img.copy_(baked_texture)


            # 4. Generate Renders
            # Load the GT texture from the config path for comparison
            gt_tex = None
            if hasattr(cfg.texture, 'texture_map') and cfg.texture.texture_map:
                gt_tex = torchvision.io.read_image(cfg.texture.texture_map).to(device).float() / 255.0
                if gt_tex.shape[0] == 4: gt_tex = gt_tex[:3] # Ensure RGB
                # Interpolate to match render resolution
                gt_tex = F.interpolate(gt_tex.unsqueeze(0), 
                                       size=(cfg.texture.texture_resolution, cfg.texture.texture_resolution))

            # Pass the loaded gt_tex to visualize_mesh
            Trainer.visualize_mesh(
                cfg, 
                mesh_model, 
                output_path, 
                name="inference_result",
                gt_texture_map=gt_tex # <--- Now passing the actual GT
            )
            # 5. Export Assets
            mesh_model.export_mesh(
                output_path, 
                texture=mesh_model.texture_img, 
                file_name=f"meshes/{Path(cfg.mesh.path).stem}_inference"
            )
            
        logger.info(f"Inference complete! Assets saved to {output_path}")
