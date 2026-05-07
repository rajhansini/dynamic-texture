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

        # 2. Single-View Video Initialization
        self.video_targets = [] # Will store [30 frames, 1 view each]
        base_path = Path(self.cfg.texture.texture_map)
        
        logger.info(f"Loading 30 frames of single-view video from {base_path}...")
        
        # Loop through frames 1 to 30 directly in the folder
        for f in range(1, 31):
            view_path = base_path / f"frame_{f:04d}.png"
            img = torchvision.io.read_image(str(view_path)).to(self.device).float() / 255.0
            if img.shape[0] == 4: img = img[:3]
            
            # Resize to match render resolution
            img = F.interpolate(img.unsqueeze(0), size=(self.cfg.render.render_size, self.cfg.render.render_size)).squeeze(0)
            self.video_targets.append(img.cpu()) # Store as [3, H, W]
            
        self.num_frames = len(self.video_targets) # 30
        
        # Define the angles that correspond to view_0 through view_5
        # self.train_elevs = torch.tensor([0.0, 0.0, 0.0, 0.0, 89.9, -89.9], device=self.device)
        # self.train_azims = torch.tensor([0.0, 90.0, 180.0, 270.0, 0.0, 0.0], device=self.device)
        self.train_elevs = torch.tensor([0.0], device=self.device)
        self.train_azims = torch.tensor([90.0], device=self.device)

        # Use radius from config
        rad_val = self.cfg.render.viz_radius[0] if isinstance(self.cfg.render.viz_radius, list) else self.cfg.render.viz_radius
        self.fixed_radius = torch.tensor([float(rad_val)], device=self.device)

        # Convert to tensor, take only the first light setup [1, 9], and move to device
        all_lights = torch.Tensor(self.cfg.render.viz_lights).to(self.device)
        self.cfg.render.viz_lights = all_lights[0:1] # This forces the shape to [1, 9]


    
        #     # --- DEBUG STEP: SAVE GT IMMEDIATELY ---
        # --- DEBUG SNIPPET ---
        from torchvision.utils import make_grid, save_image

        logger.info("STOP! Checking if Ground Truth is broken...")
        # Creates a grid of the 6 views: [Front, Right, Back, Left, Top, Bottom]
        # gt_grid = make_grid(gt_renders['image'], nrow=3, padding=2)
        logger.info("Saving single-view Ground Truth check...")
        debug_file = self.exp_path / "renders" / "debug_ground_truth_views.png"
        # video_targets[0] is [3, H, W], we need [1, 3, H, W] for save_image/grid
        save_image(self.video_targets[0], debug_file)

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
        
        temporal_batch_size = 4

        while self.epoch < self.cfg.optim.epochs:
            pbar.update(1)
            self.optim.zero_grad()
            
            batch_loss = 0
            # Randomly select a subset of frames for this iteration
            batch_indices = torch.randint(0, self.num_frames, (temporal_batch_size,))

            for frame_idx in batch_indices:
                frame_idx = frame_idx.item()
                current_t = frame_idx / (self.num_frames - 1)
                
                baked_tex = self.mesh_model.get_baked_texture(t=current_t)
                
                # if frame_idx == batch_indices[-1]:
                #     self.mesh_model.texture_img.copy_(baked_tex.detach())
                
                # 3. Render only the camera angle for THIS specific frame
                # ASSUMPTION: The video is a 360 rotation
                current_azim = torch.tensor([90.0], device=self.device) 
                current_elev = torch.tensor([0.0], device=self.device)

                outputs = self.mesh_model.render(
                    elev=current_elev, 
                    azim=current_azim, 
                    # radius=self.fixed_radius,
                    radius=self.fixed_radius.repeat(current_azim.shape[0]),
                    lights=self.cfg.render.viz_lights,
                    texture=baked_tex
                )

                if not outputs or 'image' not in outputs[0]:
                    raise RuntimeError("Renderer failed: output is empty.")
                
                # 4. Compare to the single GT frame
                pred_img = outputs[0]['image'].squeeze(0) # [3, H, W]
                gt_img = self.video_targets[frame_idx].to(self.device) # [3, H, W]
                
                # mask = (gt_img < 0.95).any(dim=0, keepdim=True)
                # batch_loss += F.mse_loss(pred_img * mask, gt_img * mask)
                batch_loss += F.mse_loss(pred_img, gt_img)


            # Average the loss and backpropagate
            total_loss = batch_loss / temporal_batch_size
            total_loss.backward()  
            self.optim.step()

            self.loss_history.append(total_loss.item())
            
            # Intermediate Visualization
            if self.epoch % self.cfg.log.log_interval_viz == 0:
                # self.visualize_mesh(self.cfg, self.mesh_model, self.exp_path, f"iter_{self.epoch}", self.gt_texture_map)
                self.visualize_mesh(self.cfg, self.mesh_model, self.exp_path, f"iter_{self.epoch}", self.video_targets, t=current_t)
            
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


        logger.info("Generating final single-view difference map...")
        final_diff_dir = self.exp_path / "final_diff_maps"
        final_diff_dir.mkdir(exist_ok=True)
        
        # 1. Define View Setup
        can_elev = torch.tensor([0.0, 0.0, 0.0, 0.0, 89.9, -89.9], device=self.device)
        can_azim = torch.tensor([0.0, 90.0, 180.0, 270.0, 0.0, 0.0], device=self.device)
        int_elev = torch.zeros(6, device=self.device)
        int_azim = torch.tensor([45.0, 135.0, 225.0, 315.0, 60.0, 300.0], device=self.device)
        all_elev = torch.cat([can_elev, int_elev])
        all_azim = torch.cat([can_azim, int_azim])
        all_rad = torch.ones_like(all_azim) * self.fixed_radius

        # 2. Compute Maps
        with torch.no_grad():
            self.mesh_model.eval() # Freeze state for inference
            # pred_out = self.mesh_model.render(elev=all_elev, azim=all_azim, radius=all_rad, lights=self.cfg.render.viz_lights)
            # gt_out = self.mesh_model.render_texture(elev=all_elev, azim=all_azim, radius=all_rad, lights=self.cfg.render.viz_lights, texture=self.gt_texture_map)
            
            # Pick the middle of the sequence
            mid_idx = self.num_frames // 2
            mid_t = mid_idx / (self.num_frames - 1)
            
            baked_tex_mid = self.mesh_model.get_baked_texture(t=mid_t)
            
            # 1. Match the exact angle of the video at this index
            mid_azim = torch.tensor([90.0], device=self.device)
            mid_elev = torch.tensor([0.0], device=self.device)

            pred_out = self.mesh_model.render(
                elev=mid_elev, 
                azim=mid_azim, 
                radius=self.fixed_radius, 
                lights=self.cfg.render.viz_lights,
                texture=baked_tex_mid
            )
            
            pred_image = pred_out[0]['image'].squeeze(0) # [3, H, W]
            gt_image = self.video_targets[mid_idx].to(self.device) # [3, H, W]
            
            # 2. Calculate difference map for the single view
            diff_map = torch.abs(gt_image - pred_image).mean(dim=0, keepdim=True) # [1, H, W]
            
            torchvision.utils.save_image(diff_map, final_diff_dir / f"final_diff_mid_frame.png")
            
            # 3. Synchronize internal texture buffer for final export
            self.mesh_model.texture_img.copy_(baked_tex_mid.detach())
            self.mesh_model.train()
            
        logger.info(f"Final difference maps saved to {final_diff_dir}")

        # Final Export
        final_export_tex = self.mesh_model.texture_img.squeeze(0)        
        self.mesh_model.export_mesh(
            path=self.exp_path, 
            texture=final_export_tex, 
            file_name=f"{mesh_name}_final"
        )
        # Save weights so inference can load them
        save_model(self.mesh_model, str(self.exp_path / "model.pth"))
        logger.info(f"Model saved to {self.exp_path / 'model.pth'}")
        

    @staticmethod
    def save_renders(dir, rendered_images, name):
        torchvision.utils.save_image(rendered_images, os.path.join(dir, name))

    @staticmethod
    def visualize_mesh(cfg, mesh_model, output_path, name, video_targets=None, t=0.0):
        """
        Renders a side-by-side comparison of GT Texture vs MLP Prediction.
        Uses 12 views: 6 Canonical (Training) + 6 Intermediate (Generalization Test).
        """
        mesh_model.eval() 
        device = mesh_model.device
        
        with torch.no_grad():
            # # 1. SETUP IDENTICAL CAMERA ANGLES
            # # Canonical Views (0, 90, 180, 270, Top, Bottom)
            # can_elev = torch.tensor([0.0, 0.0, 0.0, 0.0, 89.9, -89.9], device=device)
            # can_azim = torch.tensor([0.0, 90.0, 180.0, 270.0, 0.0, 0.0], device=device)
            
            # # Intermediate Views (to check if MLP filled in the gaps smoothly)
            # int_elev = torch.zeros(6, device=device)
            # int_azim = torch.tensor([45.0, 135.0, 225.0, 315.0, 60.0, 300.0], device=device)

            # all_elev = torch.cat([can_elev, int_elev])
            # all_azim = torch.cat([can_azim, int_azim])
            
            # # Handle radius (support both list/tensor or float from config)
            # rad_val = cfg.render.viz_radius[0] if isinstance(cfg.render.viz_radius, (list, torch.Tensor)) else cfg.render.viz_radius
            # all_rad = torch.ones_like(all_azim) * float(rad_val)
            # 1. Force Front View Only
            azim = torch.tensor([90.0], device=device)
            elev = torch.tensor([0.0], device=device)
            
            # Handle radius setup
            rad_val = cfg.render.viz_radius[0] if isinstance(cfg.render.viz_radius, (list, torch.Tensor)) else cfg.render.viz_radius
            radius = torch.tensor([float(rad_val)], device=device)

            # 2. Get current MLP texture
            baked_tex_v = mesh_model.get_baked_texture(t=t)

            # 2. DEFINE IDENTICAL RENDERING PARAMS
            render_kwargs = {
                'elev': elev,
                'azim': azim,
                'radius': radius,
                'lighting': cfg.render.lighting,
                'lights': cfg.render.viz_lights,
                'texture': baked_tex_v
            }

            # 3. RENDER MLP PREDICTION (Row 2)
            # Uses the 'texture_img' predicted by the MLP in bake_texture()
            pred_out = mesh_model.render(**render_kwargs)
            pred_images = pred_out[0]['image'] # [12, 3, H, W]
            # pred_grid = torchvision.utils.make_grid(pred_images, nrow=6, padding=2)

            # --- NEW: SAVE INDIVIDUAL VIEWS ---
            render_dir = os.path.join(output_path, "renders")
            os.makedirs(render_dir, exist_ok=True)
            
            for i in range(pred_images.shape[0]):
                # Filename includes the view index (0-11)
                view_filename = f"{name}_view_{i:02d}.png"
                torchvision.utils.save_image(pred_images[i], os.path.join(render_dir, view_filename))
            # ----------------------------------

            # if gt_texture_map is not None:
            #     # 4. RENDER GROUND TRUTH (Row 1)
            #     # Uses the exact same cameras/lights but your original PNG
            #     gt_out = mesh_model.render_texture(
            #         **render_kwargs,
            #         texture=gt_texture_map
            #     )
            #     gt_images = gt_out['image'] # [12, 3, H, W]
            #     gt_grid = torchvision.utils.make_grid(gt_images, nrow=6, padding=2)

            #     # 5. VERTICAL STACK FOR COMPARISON
            #     # Top half = Original GT | Bottom half = MLP Prediction
            #     interleaved = torch.stack([gt_images, pred_images], dim=1).view(-1, 3, gt_images.shape[2], gt_images.shape[3])
            #     # Create a grid where each row is GT, Pred, GT, Pred...
            #     # 12 pairs = 24 images total. We set nrow=4 (or 6 pairs per row)
            #     final_output = torchvision.utils.make_grid(interleaved, nrow=4, padding=2)

            #     file_name = f"renders/{name}_side_by_side.png"
            # else:
            #     final_output = pred_grid
            #     file_name = f"renders/{name}.png"

            if video_targets is not None:
                # video_targets[0] is [6, 3, H, W] (training angles only)
                num_frames = len(video_targets)
                f_idx = int(t * (num_frames - 1))
                
                # Pull the training views for the CORRECT frame
                gt_training_views = video_targets[f_idx].to(device)
                pred_img_single = pred_images.squeeze(0)

                
                final_output = torch.cat([gt_training_views, pred_img_single], dim=-1)
                file_name = f"renders/{name}_side_by_side.png"
            else:
                final_output = pred_images.squeeze(0)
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

        # ground truth

        video_targets = []
        base_path = Path(cfg.texture.texture_map)
        logger.info(f"Loading Ground Truth frames from {base_path} for comparison...")
        
        for f_idx in range(1, 31):
            view_path = base_path / f"frame_{f_idx:04d}.png"
            img = torchvision.io.read_image(str(view_path)).to(device).float() / 255.0
            if img.shape[0] == 4: img = img[:3]
            img = F.interpolate(img.unsqueeze(0), size=(cfg.render.render_size, cfg.render.render_size)).squeeze(0)
            video_targets.append(img) # Store as single image
        # -----------------------------------------------------------

        # # 3. Predict & Generate Texture (The "2D Texturing Method")
        # with torch.no_grad():
        #     num_frames = len(video_targets)
        #     logger.info(f"Generating full 4D sequence for {num_frames} frames...")
        #     for f in range(num_frames):
        #         current_t = f / (num_frames - 1) if num_frames > 1 else 0.0
        #         # Bake texture for THIS specific timestamp
        #         baked_texture = mesh_model.get_baked_texture(t=current_t)
        #         mesh_model.texture_img.copy_(baked_texture)
        #         # Generate side-by-side grid (12 views) for this frame
        #         Trainer.visualize_mesh(
        #             cfg, 
        #             mesh_model, 
        #             output_path, 
        #             name=f"frame_{f:02d}",
        #             video_targets=video_targets, 
        #             t=current_t
        #         )
        #         # Export the mesh for every frame in the animation sequence
        #         final_export_tex = mesh_model.texture_img.squeeze(0)
        #         mesh_model.export_mesh(
        #             output_path, 
        #             texture=final_export_tex, 
        #             file_name=f"meshes/frame_{f:02d}_inference"
        #         )
        # logger.info(f"Inference complete! Assets saved to {output_path}")
        # 3. Predict & Generate Texture (The "2D Texturing Method")
        with torch.no_grad():
            num_frames = len(video_targets)
            
            # Create subfolders for the final video assets
            (output_path / "final_video_renders").mkdir(parents=True, exist_ok=True)
            (output_path / "final_texture_sequence").mkdir(parents=True, exist_ok=True)

            logger.info(f"Generating full 4D sequence for {num_frames} frames...")
            for f in range(num_frames):
                current_t = f / (num_frames - 1) if num_frames > 1 else 0.0
                
                # --- A. BAKE & SAVE RAW TEXTURE MAP ---
                baked_texture = mesh_model.get_baked_texture(t=current_t)
                tex_save_path = output_path / "final_texture_sequence" / f"texture_{f:04d}.png"
                torchvision.utils.save_image(baked_texture.squeeze(0), tex_save_path)

                # --- B. RENDER CLEAN SINGLE VIEW FOR VIDEO ---
                # Match the rotation logic: 360 degrees over the frame count
                current_azim = torch.tensor([90.0], device=device)
                current_elev = torch.tensor([0.0], device=device)
                
                rad_val = cfg.render.viz_radius[0] if isinstance(cfg.render.viz_radius, (list, torch.Tensor)) else cfg.render.viz_radius

                render_out = mesh_model.render(
                    elev=current_elev,
                    azim=current_azim,
                    radius=torch.tensor([float(rad_val)], device=device),
                    lights=cfg.render.viz_lights,
                    texture=baked_texture
                )
                render_save_path = output_path / "final_video_renders" / f"render_{f:04d}.png"
                torchvision.utils.save_image(render_out[0]['image'].squeeze(0), render_save_path)

                # --- C. EXISTING DEBUG EXPORTS ---
                mesh_model.texture_img.copy_(baked_texture)
                Trainer.visualize_mesh(cfg, mesh_model, output_path, name=f"frame_{f:02d}", video_targets=video_targets, t=current_t)
                
                final_export_tex = mesh_model.texture_img.squeeze(0)
                mesh_model.export_mesh(output_path, texture=final_export_tex, file_name=f"meshes/frame_{f:02d}_inference")
            logger.info(f"Inference complete! Assets saved to {output_path}")
