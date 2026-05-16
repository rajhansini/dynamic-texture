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
        print(f"\n[CONFIRMATION] MLP Rendering Resolution is: {self.cfg.render.render_size}\n")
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
        # self.mesh_model.cfg.render.white_background = False
        # self.mesh_model.backgrounds = torch.zeros((1, 3), device=self.device)

        # if hasattr(self.cfg.texture, 'texture_map') and self.cfg.texture.texture_map:
        #     gt_tex = torchvision.io.read_image(self.cfg.texture.texture_map).to(self.device).float() / 255.0
        #     if gt_tex.shape[0] == 4: gt_tex = gt_tex[:3]
        #     self.gt_texture_map = F.interpolate(gt_tex.unsqueeze(0), 
        #                                     size=(self.cfg.texture.texture_resolution, self.cfg.texture.texture_resolution))
        # else:

        #     raise ValueError("Mofo, you need to provide a texture.texture_map in the command line!")
        # Define path to the specific frame
        base_path = Path(self.cfg.texture.texture_map)
        frame_files = sorted(list(base_path.glob("frame_*.png")))
        self.total_frames = len(frame_files)
        

        if self.total_frames == 0:
            raise FileNotFoundError(f"Mofo, no sequential frames found at: {base_path}")
            
        logger.info(f"SUCCESS: Found {self.total_frames} temporal frames for 4D distillation.")

        self.target_data = []
        train_elevs = torch.tensor([0.0], device=self.device)
        train_azims = torch.tensor([0.0], device=self.device) # Your current "front"
        
        # Use radius from config
        rad_val = self.cfg.render.viz_radius[0] if isinstance(self.cfg.render.viz_radius, list) else self.cfg.render.viz_radius
        self.fixed_radius = torch.tensor([float(rad_val)], device=self.device)

        # Convert to tensor, take only the first light setup [1, 9], and move to device
        all_lights = torch.Tensor(self.cfg.render.viz_lights).to(self.device)
        self.cfg.render.viz_lights = all_lights[0:1] # This forces the shape to [1, 9]
        lights_tensor = torch.Tensor(self.cfg.render.viz_lights).to(self.device)
        # Load exactly frame_0001.png as the target
        # base_path = Path(self.cfg.texture.texture_map)
        # gt_frame_path = base_path / "frame_0030.png"
        
        # if not gt_frame_path.exists():
        #     raise FileNotFoundError(f"Mofo, missing: {gt_frame_path}")

        for i, f_path in enumerate(frame_files):
            # Load and scale image to render size
            img = torchvision.io.read_image(str(f_path)).to(self.device).float() / 255.0
            if img.shape[0] == 4: img = img[:3]
            img = F.interpolate(img.unsqueeze(0), size=(self.cfg.render.render_size, self.cfg.render.render_size)).squeeze(0)
            
            # Normalize time evenly between 0.0 (First frame) and 1.0 (Last frame)
            # This directly aligns with your NeuralStyleField scale requirements
            t_val = float(i) / max(1, self.total_frames - 1)
            
            # Store complete target mapping with its respective timestamp
            self.target_data.append({
                "img": img.detach().cpu(),
                "elev": train_elevs[0].detach().cpu(),
                "azim": train_azims[0].detach().cpu(),
                "time": t_val # Added timestamp key
            })

        # --- UPDATE DEBUG STEP FOR TEMPORAL ---
        from torchvision.utils import save_image
        logger.info("STOP! Checking if First and Last temporal frames loaded correctly...")
        debug_file_first = self.exp_path / "renders" / "debug_gt_first.png"
        debug_file_last = self.exp_path / "renders" / "debug_gt_last.png"
        save_image(self.target_data[0]["img"], debug_file_first)
        save_image(self.target_data[-1]["img"], debug_file_last)
        logger.info(f"Check debug files: {debug_file_first} and {debug_file_last}")



        # --- NEW: SAVE INITIAL GREY RENDER ---
        logger.info("Saving initial grey render (before MLP training)...")
        with torch.no_grad():
            self.mesh_model.eval()
            # Create a dummy grey texture exactly like your debug script
            initial_grey_tex = torch.full((1, 3, 1024, 1024), 0.5, device=self.device)
            
            initial_out = self.mesh_model.render(
                elev=self.target_data[0]["elev"].to(self.device).unsqueeze(0), 
                azim=self.target_data[0]["azim"].to(self.device).unsqueeze(0), 
                radius=self.fixed_radius.to(self.device),
                lights=self.cfg.render.viz_lights,
                texture=initial_grey_tex
            )
            
            grey_path = self.exp_path / "renders" / "initial_grey_cow.png"
            torchvision.utils.save_image(initial_out[0]['image'], grey_path)
            logger.info(f"Grey cow saved to: {grey_path}")
            self.mesh_model.train()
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


            frame_idx = self.epoch % self.total_frames
            target = self.target_data[frame_idx]
            
            target_elev = target["elev"].to(self.device).unsqueeze(0)
            target_azim = target["azim"].to(self.device).unsqueeze(0)
            t_val = target["time"] # Pull the pre-normalized timestamp float [0.0 - 1.0]

            # 1. Get the XYZ Coordinate Map (Training Mode)
            # By passing texture=None, we trigger the optimized XYZ path
            xyz_out = self.mesh_model.render(
                elev=target_elev, 
                azim=target_azim, 
                radius=self.fixed_radius.to(self.device),
                texture=None # Trigger XYZ Mode
            )
            xyz_map = xyz_out[0]['image'] # [1, 3, H, W]
            mask = xyz_out[0]['mask']     # [1, 1, H, W]
            if self.epoch == 0:
                with torch.no_grad():
                    # Check if map is empty
                    if xyz_map.max() == 0 and xyz_map.min() == 0:
                        logger.error("FATAL: XYZ Map is completely black! The renderer isn't outputting coordinates.")
                    
                    # Distinguish between UVs (0 to 1) and XYZ (can be anything)
                    # Most meshes are centered, so XYZ should have negative values. UVs never do.
                    logger.info(f"DIAGNOSTIC: XYZ Map Stats -> Min: {xyz_map.min().item():.3f}, Max: {xyz_map.max().item():.3f}")
                    
                    if xyz_map.min() >= 0.0 and xyz_map.max() <= 1.0:
                        logger.warning("WARNING: Map looks like UVs (0.0 to 1.0). Verify render_texture logic!")
                    else:
                        logger.success("SUCCESS: XYZ Map contains world-space coordinates (Out of 0-1 range).")
            # --- DEBUG LOGS END ---

            # 2. Query the MLP using the coordinates from the pixels
            # Reshape xyz_map to [N, 3] for the MLP
            flat_xyz = xyz_map.permute(0, 2, 3, 1).reshape(-1, 3)
            # normalization 
            flat_xyz = 2.0 * (flat_xyz - (-0.5)) / (0.75 - (-0.5)) - 1.0
            mlp_out = self.mesh_model.forward(flat_xyz, t=t_val)
            
            # 3. Reconstruct the predicted image from MLP outputs
            pred_img = mlp_out["pred_rgb"].view(1, self.cfg.render.render_size, self.cfg.render.render_size, 3)
            pred_img = pred_img.permute(0, 3, 1, 2) # [1, 3, H, W]
            
            # 4. Loss calculation against the GT frame
            gt_img = target["img"].to(self.device).unsqueeze(0)
            avg_loss = F.mse_loss(pred_img * mask, gt_img * mask)
            
            avg_loss.backward()
            self.optim.step()


            self.loss_history.append(avg_loss.item())

            # Intermediate Visualization
            if self.epoch % self.cfg.log.log_interval_viz == 0:
                self.visualize_mesh(
                    self.cfg, 
                    self.mesh_model, 
                    self.exp_path, 
                    f"iter_{self.epoch}", 
                    gt_texture_map=target["img"],
                    t_val=target["time"] # Keep visualization context perfectly synchronized
                )
            
            self.epoch += 1


        # baked_tex = self.mesh_model.get_baked_texture()
            # self.mesh_model.texture_img = baked_tex.detach().clone()
            
            # target = self.target_data[0]

            # # 3. Render only the angle matching the target
            # outputs = self.mesh_model.render(
            #     elev=target["elev"].to(self.device).unsqueeze(0), 
            #     azim=target["azim"].to(self.device).unsqueeze(0), 
            #     radius=self.fixed_radius.to(self.device),
            #     lights=self.cfg.render.viz_lights,
            #     texture=baked_tex
            # )


            # if not outputs or 'image' not in outputs[0]:
            #     raise RuntimeError("Renderer failed.")
                
            # pred_img = outputs[0]['image'].squeeze(0)
            # gt_img = target["img"].to(self.device)
            
            # # 4. Loss calculation
            # # mask = (gt_img < 0.95).any(dim=0, keepdim=True)
            # # mask = (gt_img > 0.01).any(dim=0, keepdim=True)
            # # avg_loss = F.mse_loss(pred_img * mask, gt_img * mask)
            # avg_loss = F.mse_loss(pred_img, gt_img)
            
            # avg_loss.backward()
            # # --- CRITICAL DEBUG LOGS ---
            # # --- ENHANCED MLP DIAGNOSTICS ---
            # if self.epoch % 100 == 0:
            #     with torch.no_grad():
            #         # 1. Pixel Distribution
            #         # Use a threshold (0.05) to define "Dead" vs "Active"
            #         active_mask = pred_img > 0.05
            #         dead_mask = pred_img <= 0.05
                    
            #         num_active = active_mask.sum().item()
            #         num_dead = dead_mask.sum().item()
            #         total = num_active + num_dead
                    
            #         active_pct = (num_active / total) * 100
            #         dead_pct = (num_dead / total) * 100

            #         # 2. Gradient Health
            #         grad_norms = [p.grad.norm().item() for p in self.mesh_model.get_params() if p.grad is not None]
            #         avg_grad = sum(grad_norms) / len(grad_norms) if grad_norms else 0

            #         logger.info(f"Iter {self.epoch} Diagnostics:")
            #         logger.info(f"  > MLP Output: {active_pct:.1f}% Color | {dead_pct:.1f}% Dead Black")
            #         logger.info(f"  > Grad Strength: {avg_grad:.8f}")
            #         logger.info(f"  > Range: [{pred_img.min():.4f}, {pred_img.max():.4f}]")

            #     if dead_pct > 98 and avg_grad < 1e-6:
            #         logger.error("SYSTEM CRITICAL: MLP is 98% dead and gradients have vanished. Stop training.")
            # # ---------------------------
            # self.optim.step()



            # # --- UV TEST START ---
        # # Create a pure orange texture tensor [1, 3, 1024, 1024]
        # test_orange = torch.tensor([1.0, 0.5, 0.0], device=self.device).view(1, 3, 1, 1).expand(-1, -1, 1024, 1024)
        
        # print("\n>>> STARTING UV OVERFIT TEST...")
        # while self.epoch < 10: # Just need a few frames
        #     self.optim.zero_grad()
        #     target = self.target_data[0]

        #     # We pass test_orange INSTEAD of baked_tex
        #     outputs = self.mesh_model.render(
        #         elev=target["elev"].to(self.device).unsqueeze(0), 
        #         azim=target["azim"].to(self.device).unsqueeze(0), 
        #         radius=self.fixed_radius.to(self.device),
        #         lights=self.cfg.render.viz_lights,
        #         texture=test_orange 
        #     )

        #     pred_img = outputs[0]['image'].squeeze(0)
            
        #     # SAVE IMMEDIATELY TO CHECK
        #     test_path = self.exp_path / "renders" / "uv_test_result.png"
        #     torchvision.utils.save_image(pred_img, test_path)
        #     print(f">>> TEST IMAGE SAVED TO: {test_path}")
            
        #     self.epoch += 1
        
        # print(">>> TEST FINISHED. Check the image. If it's not a solid orange cow, your UVs are dead.")
        # import sys; sys.exit() # Kill the script so you don't waste time training
        # # --- UV TEST END ---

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


        # --- FINAL DIFFERENCE MAP (Single View) ---
        logger.info("Generating final difference map for the target view...")
        final_diff_dir = self.exp_path / "final_diff_maps"
        final_diff_dir.mkdir(exist_ok=True)
        
        target = self.target_data[0]
        
        with torch.no_grad():
            self.mesh_model.eval()
            # 1. Render the MLP's final result for the target angle
            for idx in range(self.total_frames):
                target = self.target_data[idx]
                t_val = target["time"]
                
                # 1. Grab the texture specifically baked for this unique timestamp
                current_baked_texture = self.mesh_model.get_baked_texture(t_val=t_val)
                
                # 2. Render out the frame matching the timeline state
                pred_out = self.mesh_model.render(
                    elev=target["elev"].to(self.device).unsqueeze(0), 
                    azim=target["azim"].to(self.device).unsqueeze(0), 
                    radius=self.fixed_radius.to(self.device),
                    lights=self.cfg.render.viz_lights,
                    texture=current_baked_texture
                )
                pred_img = pred_out[0]['image'].squeeze(0)
                gt_img = target["img"].to(self.device)
                
                # 3. Calculate absolute error map per pixel
                diff_map = torch.abs(gt_img - pred_img).mean(dim=0, keepdim=True)
                
                # 4. Save corresponding output sequences labeled cleanly
                torchvision.utils.save_image(pred_img, final_diff_dir / f"pred_frame_{idx:04d}.png")
                torchvision.utils.save_image(diff_map, final_diff_dir / f"diff_frame_{idx:04d}.png")
                
            self.mesh_model.train()
            
        logger.info(f"Temporal evaluation complete. Frames saved to {final_diff_dir}")

        # Final Export
        self.mesh_model.export_mesh(self.exp_path, self.mesh_model.texture_img, f"{mesh_name}_final")
        # Save weights so inference can load them
        save_model(self.mesh_model, str(self.exp_path / "model.pth"))
        logger.info(f"Model saved to {self.exp_path / 'model.pth'}")
        

    @staticmethod
    def save_renders(dir, rendered_images, name):
        torchvision.utils.save_image(rendered_images, os.path.join(dir, name))

    @staticmethod
    def visualize_mesh(cfg, mesh_model, output_path, name, gt_texture_map=None, t_val=0.0):
        """
        Renders a side-by-side comparison of GT Texture vs MLP Prediction.
        Uses 1 view
        """
        mesh_model.eval() 
        device = mesh_model.device
        res = cfg.render.render_size # Ensure this matches training resolution
        
        with torch.no_grad():
            elev = torch.tensor([0.0], device=device)
            azim = torch.tensor([0.0], device=device)
            rad_val = cfg.render.viz_radius[0] if isinstance(cfg.render.viz_radius, (list, torch.Tensor)) else cfg.render.viz_radius
            radius = torch.tensor([float(rad_val)], device=device)


            xyz_out = mesh_model.render(elev=elev, azim=azim, radius=radius, texture=None)
            xyz_map = xyz_out[0]['image'] # [1, 3, H, W]
            mask = xyz_out[0]['mask']     # [1, 1, H, W]

            # 2. Query MLP directly (MUST use the same normalization as train)
            flat_xyz = xyz_map.permute(0, 2, 3, 1).reshape(-1, 3)
            
            # Use the EXACT same normalization constants as your training loop
            flat_xyz = 2.0 * (flat_xyz - (-0.5)) / (0.75 - (-0.5)) - 1.0
            
            mlp_out = mesh_model.forward(flat_xyz, t=t_val)

            
            # 3. Reconstruct image [1, 3, H, W]
            rgb_output = mlp_out["pred_rgb"] if isinstance(mlp_out, dict) else mlp_out
            
            # 3. Reconstruct
            pred_front = rgb_output.view(1, res, res, 3).permute(0, 3, 1, 2)
            pred_front = pred_front * mask
            

            os.makedirs(os.path.join(output_path, "renders"), exist_ok=True)
            # 3. Get the Target Image and Stack: GT on Left, MLP on Right
            if gt_texture_map is not None:
                # In this context, gt_texture_map is actually our target image tensor [3, H, W]
                gt_img = gt_texture_map.to(device)
                if gt_img.dim() == 3: gt_img = gt_img.unsqueeze(0)
                
                # Combine width-wise
                comparison = torch.cat([gt_img, pred_front], dim=3) 
                torchvision.utils.save_image(comparison, os.path.join(output_path, f"renders/{name}_front_comparison.png"))
            
            # # Keep the 12-view grid so you can see the whole model
            # final_output = pred_grid 
            # file_name = f"renders/{name}_full_model.png"
            torchvision.utils.save_image(pred_front, os.path.join(output_path, f"renders/{name}_full_model.png"))

            # # Save result
            # os.makedirs(os.path.join(output_path, "renders"), exist_ok=True)
            # torchvision.utils.save_image(final_output, os.path.join(output_path, file_name))
        
        mesh_model.train()


# baked_tex = mesh_model.get_baked_texture()
            # # 2. DEFINE IDENTICAL RENDERING PARAMS
            # render_kwargs = {
            #     'elev': elev,
            #     'azim': azim,
            #     'radius': radius,
            #     'lighting': cfg.render.lighting,
            #     'lights': cfg.render.viz_lights,
            #     'texture': baked_tex # FIX: Pass the texture here
            # }

            # # # 3. RENDER MLP PREDICTION (Row 2)
            # # # Uses the 'texture_img' predicted by the MLP in bake_texture()
            # pred_out = mesh_model.render(**render_kwargs)
            # pred_images = pred_out[0]['image'] # [12, 3, H, W]
            # pred_grid = torchvision.utils.make_grid(pred_images, nrow=1, padding=2)

            # # 1. Get the GT image we loaded in __init__ (The front view)
            # # 2. Render only the front view for a clear 1-to-1 comparison
            # front_elev = torch.tensor([0.0], device=device)
            # front_azim = torch.tensor([0.0], device=device)
            # front_rad = radius

            # pred_front = mesh_model.render(
            #     elev=front_elev, 
            #     azim=front_azim, 
            #     radius=front_rad,
            #     lights=cfg.render.viz_lights,
            #     texture=mesh_model.get_baked_texture()
            # )[0]['image'] # [1, 3, H, W]
            # pred_front = pred_images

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
            base_path = Path(cfg.texture.texture_map)
            frame_files = sorted(list(base_path.glob("frame_*.png")))
            total_frames = len(frame_files)

                # 4. Generate Renders
            if total_frames == 0:
                raise FileNotFoundError(f"Mofo, no sequence frames found at: {base_path}")
                
            logger.info(f"Generating full 4D temporal inference for {total_frames} video frames...")

            # Iterate over every timestamp milestone sequentially 
            for idx, f_path in enumerate(frame_files):
                # Calculate normalized timestamp token exactly like training loop scale mapping
                t_val = float(idx) / max(1, total_frames - 1)
                
                # 1. Load the corresponding frame ground truth target image
                gt_tex = torchvision.io.read_image(str(f_path)).to(device).float() / 255.0
                if gt_tex.shape[0] == 4: gt_tex = gt_tex[:3]
                gt_tex = F.interpolate(gt_tex.unsqueeze(0), 
                                        size=(cfg.render.render_size, cfg.render.render_size)).squeeze(0)

                # 2. Bake texture explicitly mapping to this specific timestamp slice
                baked_texture = mesh_model.get_baked_texture(t_val=t_val)
                mesh_model.texture_img.copy_(baked_texture)

                # 3. Execute temporal visualizer to save out step comparisons frame by frame
                Trainer.visualize_mesh(
                    cfg, 
                    mesh_model, 
                    output_path, 
                    name=f"inference_frame_{idx:04d}",
                    gt_texture_map=gt_tex,
                    t_val=t_val # Passes the current temporal condition slider location
                )
            
        logger.info(f"Inference complete! Assets saved to {output_path}")
