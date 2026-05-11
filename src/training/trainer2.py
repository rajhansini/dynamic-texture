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
        if not base_path.is_dir():
            logger.error(f"Provided texture_map path is not a directory: {base_path}")
        logger.info(f"Loading 30 frames from {base_path}...")
        
        # one view, from 30 texture maps
        # Load all 30 frames from nested structure
        for f in range(1, 31):
            # Path logic: base_path/frame_XXXX/obj_information/mvadapter_material_frame_XXXX_textured.png
            frame_dir = f"frame_{f:04d}"
            tex_name = f"mvadapter_material_frame_{f:04d}_textured.png"
            view_path = base_path / frame_dir / "obj_information" / tex_name
            
            if not view_path.exists():
                logger.warning(f"Missing frame: {view_path}")
                continue

            img = torchvision.io.read_image(str(view_path)).to(self.device).float() / 255.0
            if img.shape[0] == 4: img = img[:3]
            # Use texture resolution for the map, not render size
            img = F.interpolate(img.unsqueeze(0), size=(self.cfg.texture.texture_resolution, self.cfg.texture.texture_resolution))
            
            # --- RENDER THE ATLAS TO CREATE A 2D VIEW TARGET ---
            with torch.no_grad():
                gt_render = self.mesh_model.render_texture(
                    elev=train_elevs,
                    azim=train_azims,
                    radius=torch.ones_like(train_elevs) * self.fixed_radius.to(self.device),
                    texture=img, # The atlas we just loaded
                    lighting=self.cfg.render.lighting,
                    lights=lights_tensor
                )

            self.target_data.append({
                "img": gt_render['image'][0].cpu(), # Now it's a 2D render, not a flat skin
                "t": (f - 1) / 29.0, 
                "elev": train_elevs[0].detach().cpu(),
                "azim": train_azims[0].detach().cpu()
            })
        logger.info(f"Loaded {len(self.target_data)} temporal targets.")


        # --- FIXED DEBUG SNIPPET ---
        from torchvision.utils import save_image

        logger.info("STOP! Checking if the first Ground Truth frame loaded correctly...")
        
        # Grab the first image from your loaded target_data list
        if len(self.target_data) > 0:
            # target_data[0]["img"] is the [3, H, W] tensor you just loaded
            first_frame = self.target_data[0]["img"] 
            
            debug_file = self.exp_path / "renders" / "debug_gt_frame_0001.png"
            save_image(first_frame, debug_file)
            
            logger.info(f"Successfully saved first frame to: {debug_file}")
        else:
            logger.error("target_data is empty! No frames were loaded.")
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
            # batch_indices = torch.randperm(len(self.target_data))[:4]
            # Randomly sample 4 different timestamps per iteration to teach the MLP the video flow
            if len(self.target_data) > 1:
                batch_indices = torch.randint(0, len(self.target_data), (4,)).tolist()
            else:
                batch_indices = [0] # Fallback if only 1 frame loaded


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
            
            avg_loss = (total_loss / len(batch_indices)) # Which is 4
            avg_loss.backward() 
            if self.epoch % 100 == 0:
                with torch.no_grad():
                    # 1. Check Mask & Texture
                    active_px = mask.sum().item()
                    t_min, t_max = baked_tex.min().item(), baked_tex.max().item()
                    
                    # 2. Check Grad Flow (Aggregated)
                    grads = [p.grad.abs().mean().item() for p in self.mesh_model.neural_style_field.parameters() if p.grad is not None]
                    avg_grad = sum(grads) / len(grads) if grads else 0.0
                    max_grad = max(grads) if grads else 0.0

                # Single-line log: Easy to copy-paste and read
                # Force flush=True so it doesn't get stuck in the buffer
                print(f"DEBUG E:{self.epoch} | Loss:{avg_loss.item():.4f} | Mask:{active_px} | Tex:[{t_min:.2f},{t_max:.2f}] | GradAvg:{avg_grad:.2e} | GradMax:{max_grad:.2e}", flush=True)
            self.optim.step()

            self.loss_history.append(avg_loss.item())
            
            # 1. Update live progress bar with current loss
            pbar.set_description(f"Loss: {avg_loss.item():.6f}")
            
            # 2. Save a log entry every 100 epochs
            if self.epoch % 100 == 0:
                logger.info(f"Epoch {self.epoch} | Loss: {avg_loss.item():.6f}")
            # Intermediate Visualization
            if self.epoch % self.cfg.log.log_interval_viz == 0:
                self.visualize_mesh(self.cfg, self.mesh_model, self.exp_path, f"iter_{self.epoch}", target)
            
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
        logger.info("Generating final difference maps for specific frames in the video...")
        final_diff_dir = self.exp_path / "final_diff_maps"
        final_diff_dir.mkdir(exist_ok=True)

        # 1. Define View Setup (One View Training)
        all_elev = torch.tensor([0.0], device=self.device)
        all_azim = torch.tensor([90.0], device=self.device)
        all_rad = torch.ones_like(all_azim) * self.fixed_radius

        # 2. Compute Maps
        with torch.no_grad():
            self.mesh_model.eval() 
            
            # Check 3 key frames: Start, Middle, and End of your video
            for frame_idx in [0, 15 ,29]:
                target = self.target_data[frame_idx]
                
                # Bake texture for the exact time 't' of this frame
                baked_tex = self.mesh_model.get_baked_texture(t=target["t"])
                
                # Render the model with the temporal texture
                pred_out = self.mesh_model.render(
                    elev=all_elev, 
                    azim=all_azim, 
                    radius=all_rad, 
                    lights=self.cfg.render.viz_lights,
                    texture=baked_tex
                )
                
                # Compare to the actual Video Frame (Ground Truth)
                gt_img = target["img"].to(self.device).unsqueeze(0)
                diff_raw = torch.abs(gt_img - pred_out[0]['image']).mean(dim=1, keepdim=True)
                # Reuse the mask logic: if gt is white (>0.95), mask it out
                mask = (gt_img < 0.95).any(dim=1, keepdim=True) 
                diff_maps = diff_raw * mask
                
                torchvision.utils.save_image(diff_maps, final_diff_dir / f"diff_frame_{frame_idx}.png")
            
            self.mesh_model.train()


        final_baked_tex = self.mesh_model.get_baked_texture(t=0.0)
        # Sync the internal buffer so the .obj export sees the pixels
        self.mesh_model.texture_img.copy_(final_baked_tex) 
        self.mesh_model.export_mesh(self.exp_path, self.mesh_model.texture_img, f"{mesh_name}_final")
        # Save weights so inference can load them
        save_model(self.mesh_model, str(self.exp_path / "model.pth"))
        logger.info(f"Model saved to {self.exp_path / 'model.pth'}")
        

    @staticmethod
    def save_renders(dir, rendered_images, name):
        torchvision.utils.save_image(rendered_images, os.path.join(dir, name))

    @staticmethod
    def visualize_mesh(cfg, mesh_model, output_path, name, target_frame=None):
        """
        Renders a side-by-side comparison of GT Texture vs MLP Prediction.
        Uses 12 views: 6 Canonical (Training) + 6 Intermediate (Generalization Test).
        """
        mesh_model.eval() 
        device = mesh_model.device
        
        with torch.no_grad():
                # 1. SETUP ONLY THE ONE RELEVANT VIEW
            all_elev = torch.tensor([0.0], device=device)
            all_azim = torch.tensor([90.0], device=device)
            
            rad_val = cfg.render.viz_radius[0] if isinstance(cfg.render.viz_radius, (list, torch.Tensor)) else cfg.render.viz_radius
            all_rad = torch.ones_like(all_azim) * float(rad_val)
            
            # 2. Extract Time 't' and Bake (The Flow)
            t_val = target_frame["t"] if target_frame is not None else 0.0
            baked_tex = mesh_model.get_baked_texture(t=t_val)

            # 3. LIGHTING FIX: Ensure lights is a Tensor, not a list
            lights = cfg.render.viz_lights
            if not isinstance(lights, torch.Tensor):
                lights = torch.tensor(lights, device=device)
            if lights.dim() == 1:
                lights = lights.unsqueeze(0)

            render_kwargs = {
            'elev': all_elev,
            'azim': all_azim,
            'radius': all_rad,
            'lighting': cfg.render.lighting,
            'lights': lights,
            'texture': baked_tex # Passing the time-synced texture here
        }

                # 4. RENDER MLP PREDICTION
            pred_out = mesh_model.render(**render_kwargs)
            pred_img = pred_out[0]['image'].squeeze(0).cpu() 

            # 5. SIDE-BY-SIDE COMPARISON
            if target_frame is not None:
                gt_img = target_frame["img"].cpu()
                final_output = torch.cat([gt_img, pred_img], dim=2) # Left: GT, Right: MLP
                file_name = f"renders/{name}_comparison.png"
            else:
                final_output = pred_img
                file_name = f"renders/{name}.png"

            os.makedirs(os.path.join(output_path, "renders"), exist_ok=True)
            torchvision.utils.save_image(final_output, os.path.join(output_path, file_name))
        
        mesh_model.train()

        #     # 3. RENDER MLP PREDICTION (Row 2)
        #     # Uses the 'texture_img' predicted by the MLP in bake_texture()
        #     pred_out = mesh_model.render(**render_kwargs)
        #     pred_images = pred_out[0]['image'] # [12, 3, H, W]
        #     pred_grid = torchvision.utils.make_grid(pred_images, nrow=6, padding=2)

        #     if gt_texture_map is not None:
        #         # 4. RENDER GROUND TRUTH (Row 1)
        #         # Uses the exact same cameras/lights but your original PNG
        #         gt_out = mesh_model.render_texture(
        #             **render_kwargs,
        #             texture=gt_texture_map
        #         )
        #         gt_images = gt_out['image'] # [12, 3, H, W]
        #         gt_grid = torchvision.utils.make_grid(gt_images, nrow=6, padding=2)

        #         # 5. VERTICAL STACK FOR COMPARISON
        #         # Top half = Original GT | Bottom half = MLP Prediction
        #         interleaved = torch.stack([gt_images, pred_images], dim=1).view(-1, 3, gt_images.shape[2], gt_images.shape[3])
        #         # Create a grid where each row is GT, Pred, GT, Pred...
        #         # 12 pairs = 24 images total. We set nrow=4 (or 6 pairs per row)
        #         final_output = torchvision.utils.make_grid(interleaved, nrow=4, padding=2)

        #         file_name = f"renders/{name}_side_by_side.png"
        #     else:
        #         final_output = pred_grid
        #         file_name = f"renders/{name}.png"

        #     # Save result
        #     os.makedirs(os.path.join(output_path, "renders"), exist_ok=True)
        #     torchvision.utils.save_image(final_output, os.path.join(output_path, file_name))
        
        # mesh_model.train()
        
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
            logger.info("Generating textures from MLP across all 30 time steps...")
            
            base_path = Path(cfg.texture.texture_map)

            for f in range(1, 31):
                t_val = (f - 1) / 29.0
                
                # Use the specific time t to get the moving texture from MLP
                baked_texture = mesh_model.get_baked_texture(t=t_val)
                
                # Update the model's internal buffer for export/rendering
                mesh_model.texture_img.copy_(baked_texture)

                # 4. Generate Renders & Match GT Path
                gt_tex = None
                frame_dir = f"frame_{f:04d}"
                tex_name = f"mvadapter_material_frame_{f:04d}_textured.png"
                frame_path = base_path / frame_dir / "obj_information" / tex_name
                
                if frame_path.exists():
                    gt_tex = torchvision.io.read_image(str(frame_path)).to(device).float() / 255.0
                    if gt_tex.shape[0] == 4: gt_tex = gt_tex[:3]
                    gt_tex = F.interpolate(gt_tex.unsqueeze(0), 
                                            size=(cfg.render.render_size, cfg.render.render_size)).squeeze(0)
                else:
                    logger.warning(f"GT Frame not found for visualization: {frame_path}")

                # Create the target_frame dictionary for visualize_mesh
                target_frame = {
                    "img": gt_tex.cpu() if gt_tex is not None else None,
                    "t": t_val
                }

                # Save side-by-side comparison
                Trainer.visualize_mesh(
                    cfg, 
                    mesh_model, 
                    output_path, 
                    name=f"inference_frame_{f:04d}",
                    target_frame=target_frame
                )
                

        
            # logger.info("Generating textures from MLP across all time steps...")
            
            # # Loop through all 30 frames to handle the temporal flow
            # f=1
            # # t_val = (f - 1) / 29.0
            # t_val = 0.0
            
            # # Use the specific time t to get the moving texture
            # baked_texture = mesh_model.get_baked_texture(t=t_val)
            
            # # Update the model's internal buffer for export/rendering
            # mesh_model.texture_img.copy_(baked_texture)

            # # 4. Generate Renders
            # # Load the specific GT frame image for comparison at this time t
            # gt_tex = None
            # # Construct path to specific frame (e.g., frame_0001.png)
            # # frame_path = Path(cfg.mesh.path).parent / "targets" / f"frame_{f:04d}.png"
            # # This looks exactly where your 'ls' command showed the files are
            # frame_path = Path(cfg.texture.texture_map) / f"frame_{f:04d}.png"
            
            # if frame_path.exists():
            #     gt_tex = torchvision.io.read_image(str(frame_path)).to(device).float() / 255.0
            #     if gt_tex.shape[0] == 4: gt_tex = gt_tex[:3]
            #     gt_tex = F.interpolate(gt_tex.unsqueeze(0), 
            #                             size=(cfg.render.render_size, cfg.render.render_size)).squeeze(0)

            # # Create the target_frame dictionary so visualize_mesh knows the image and the time
            # target_frame = {
            #     "img": gt_tex.cpu() if gt_tex is not None else None,
            #     "t": t_val
            # }

            # # Pass the bundled dictionary to visualize_mesh
            # Trainer.visualize_mesh(
            #     cfg, 
            #     mesh_model, 
            #     output_path, 
            #     name=f"inference_frame_{f:04d}",
            #     target_frame=target_frame
            # )
                
                
            first_tex = mesh_model.get_baked_texture(t=0.0)
            mesh_model.export_mesh(
                output_path, 
                texture=first_tex, 
                file_name=f"meshes/{Path(cfg.mesh.path).stem}_inference_final"
            )

        logger.info(f"Inference complete! Assets saved to {output_path}")


        # # 5. Export Assets (Optional: Exports a mesh for every frame of the animation)
                # mesh_model.export_mesh(
                #     output_path, 
                #     texture=mesh_model.texture_img, 
                #     file_name=f"meshes/{Path(cfg.mesh.path).stem}_t_{t_val:.2f}"
                # )
        # # 3. Predict & Generate Texture (The "2D Texturing Method")
        # with torch.no_grad():
        #     logger.info("Generating texture from MLP using get_baked_texture...")
            
        #     # This calls the specific function you identified to get the [1, 3, H, W] map
        #     baked_texture = mesh_model.get_baked_texture()
            
        #     # Update the model's internal buffer for export/rendering
        #     mesh_model.texture_img.copy_(baked_texture)


        #     # 4. Generate Renders
        #     # Load the GT texture from the config path for comparison
        #     gt_tex = None
        #     if hasattr(cfg.texture, 'texture_map') and cfg.texture.texture_map:
        #         gt_tex = torchvision.io.read_image(cfg.texture.texture_map).to(device).float() / 255.0
        #         if gt_tex.shape[0] == 4: gt_tex = gt_tex[:3] # Ensure RGB
        #         # Interpolate to match render resolution
        #         gt_tex = F.interpolate(gt_tex.unsqueeze(0), 
        #                                size=(cfg.texture.texture_resolution, cfg.texture.texture_resolution))

        #     # Pass the loaded gt_tex to visualize_mesh
        #     Trainer.visualize_mesh(
        #         cfg, 
        #         mesh_model, 
        #         output_path, 
        #         name="inference_result",
        #         gt_texture_map=gt_tex # <--- Now passing the actual GT
        #     )
        #     # 5. Export Assets
        #     mesh_model.export_mesh(
        #         output_path, 
        #         texture=mesh_model.texture_img, 
        #         file_name=f"meshes/{Path(cfg.mesh.path).stem}_inference"
        #     )
            
        
