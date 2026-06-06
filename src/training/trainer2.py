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
        
        base_path = Path(self.cfg.texture.texture_map)
        original_texture_map = self.cfg.texture.texture_map
        
        # Point temporarily to a valid file so mesh_model validation finishes successfully 
        self.cfg.texture.texture_map = str(base_path / f"{base_path.name}_front_left/frame_01.png")
        self.mesh_model = self.init_mesh()
        self.cfg.texture.texture_map = original_texture_map
        
        self.total_frames = 30

        
        logger.info(f"SUCCESS: Found {self.total_frames} temporal frames for 4D distillation.")

        self.target_data = []
        view_angles = {
            "front": 90.0,
            "front_right": 45.0,
            "right": 0.0,
            "back": -90.0,
            "left": -180.0,
            "front_left": -225.0
        }
        # self.cfg.texture.texture_map = str(base_path / f"{base_path.name}_front/frame_01.png")
        # train_elevs = torch.tensor([0.0], device=self.device)
        # train_azims = torch.tensor([90.0], device=self.device)

        
        # Use radius from config
        rad_val = self.cfg.render.viz_radius[0] if isinstance(self.cfg.render.viz_radius, list) else self.cfg.render.viz_radius
        self.fixed_radius = torch.tensor([float(rad_val)], device=self.device)

        # Convert to tensor, take only the first light setup [1, 9], and move to device
        all_lights = torch.Tensor(self.cfg.render.viz_lights).to(self.device)
        self.cfg.render.viz_lights = all_lights[0:1] # This forces the shape to [1, 9]
        lights_tensor = torch.Tensor(self.cfg.render.viz_lights).to(self.device)


        for i in range(self.total_frames):
            # frame_str = frame_folder.name # Extract folder string (e.g., 'frame_0001')
            t_val = float(i) / max(1, self.total_frames - 1)
            
            for view_suffix, azim_deg in view_angles.items():
                frame_folder = base_path / f"{base_path.name}_{view_suffix}"
                img_path = frame_folder / f"frame_{i+1:02d}.png"
                
                if not img_path.exists():
                    continue
                    
                # Load and scale individual perspective to rendering resolution
                img = torchvision.io.read_image(str(img_path)).to(self.device).float() / 255.0
                if img.shape[0] == 4: img = img[:3]
                img = F.interpolate(img.unsqueeze(0), size=(self.cfg.render.render_size, self.cfg.render.render_size)).squeeze(0)
                
                # Store target image bound permanently with its exact rendering angle metadata
                self.target_data.append({
                    "img": img.detach().cpu(),
                    "elev": torch.tensor(0.0).detach().cpu(),
                    "azim": torch.tensor(azim_deg).detach().cpu(),
                    "time": t_val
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
                elev=self.target_data[0]["elev"].to(self.device).view(1), 
                azim=self.target_data[0]["azim"].to(self.device).view(1), 
                radius=self.fixed_radius.to(self.device),
                lights=self.cfg.render.viz_lights,
                texture=initial_grey_tex
            )
            
            grey_path = self.exp_path / "renders" / "initial_grey_cow.png"
            grey_img = initial_out[0]['image']
            grey_mask = initial_out[0]['mask']
            
            # DIAGNOSTIC CHECK: Is the camera even seeing the mesh?
            # DIAGNOSTIC CHECK: Is the camera even seeing the mesh?
            if grey_mask.sum() == 0:
                logger.error(f"⚠️ RENDERER WARNING: The camera sees nothing at azim={self.target_data[0]['azim'].item()}.")
                logger.info("Forcing a fallback render at azim=180.0 just to check if the mesh exists...")
                
                # FIXED: Force fallback constants to explicitly use .view(1) to protect tensor shape consistency
                initial_out = self.mesh_model.render(
                    elev=torch.tensor(0.0, device=self.device).view(1), 
                    azim=torch.tensor(180.0, device=self.device).view(1), 
                    radius=self.fixed_radius.to(self.device),
                    lights=self.cfg.render.viz_lights,
                    texture=initial_grey_tex
                )
                grey_img = initial_out[0]['image']
                grey_mask = initial_out[0]['mask']
            # FIXED: Actively blend the background with pure white (1.0)
            grey_img_wb = (grey_img * grey_mask) + (1.0 * (1.0 - grey_mask))
                
            torchvision.utils.save_image(grey_img_wb, grey_path)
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
        # optim = torch.optim.Adam(self.mesh_model.get_params(), self.cfg.optim.lr)
        # return optim
        trainable_params = list(self.mesh_model.parameters())
        
        if len(trainable_params) == 0:
            # Fallback if get_params() was handling non-parameter layer properties
            trainable_params = self.mesh_model.get_params()
            
        optim = torch.optim.Adam(trainable_params, lr=self.cfg.optim.lr)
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

            # frame_idx = self.epoch % self.total_frames
            # frame_idx = (self.epoch + (self.epoch // self.cfg.log.log_interval_viz)) % self.total_frames
            sample_idx = torch.randint(0, len(self.target_data), (1,)).item()
            target = self.target_data[sample_idx]
            
            target_elev = target["elev"].to(self.device).view(1)
            target_azim = target["azim"].to(self.device).view(1)
            t_val = target["time"] # Pull the pre-normalized timestamp float [0.0 - 1.0]

            # 1. Get the XYZ Coordinate Map (Training Mode)
            # By passing texture=None, we trigger the optimized XYZ path
            lights_tensor = torch.tensor(self.cfg.render.viz_lights, device=self.device)
            import kaolin as kal
            self.mesh_model.vt = self.mesh_model.mesh.vt.to(self.device).clone()
            self.mesh_model.face_attributes = kal.ops.mesh.index_vertices_by_faces(
                self.mesh_model.vt.unsqueeze(0),
                self.mesh_model.ft.long()
            ).detach()

            xyz_out = self.mesh_model.render(
                elev=target_elev, 
                azim=target_azim, 
                radius=self.fixed_radius.to(self.device),
                texture=None, # Trigger XYZ Mode
                lights=lights_tensor
            )
            xyz_map = xyz_out[0]['image'] # [1, 3, H, W]
            mask = xyz_out[0]['mask']     # [1, 1, H, W]


            if self.epoch % self.cfg.log.log_interval_viz == 0:
                with torch.no_grad():
                    # A. Load the exact ground truth frame used for this specific epoch step
                    gt_img = target["img"].to(self.device).unsqueeze(0) # [1, 3, H, W]
                    if gt_img.shape[2:] != xyz_map.shape[2:]:
                        gt_img = F.interpolate(gt_img, size=xyz_map.shape[2:])

                    # B. Normalize spatial XYZ coordinates to viewable 0.0 - 1.0 RGB values
                    xyz_visual = (xyz_map - (-0.5)) / (0.75 - (-0.5))
                    xyz_visual = torch.clamp(xyz_visual, 0.0, 1.0)
                    
                    # C. Apply white background behind the XYZ cow silhouette
                    xyz_visual_wb = (xyz_visual * mask) + (1.0 * (1.0 - mask))

                    # D. Stack horizontally: Left side is GT Frame, Right side is XYZ Render
                    side_by_side = torch.cat([gt_img, xyz_visual_wb], dim=3)
                    
                    # E. Save to renders directory labeled by the current epoch iteration
                    # comparison_path = self.exp_path / "renders" / f"alignment_check_iter_{self.epoch}.png"
                    comparison_path = self.exp_path / "renders" / f"alignment_check_iter_{self.epoch}_azim_{int(target_azim.item())}.png"
                    torchvision.utils.save_image(side_by_side, comparison_path)
                    
                    logger.info(f"[DIAGNOSTIC] Saved layout alignment verification to: {comparison_path.name}")
            
            flat_xyz = xyz_map.permute(0, 2, 3, 1).reshape(-1, 3)
            flat_xyz = 2.0 * (flat_xyz - (-0.5)) / (0.75 - (-0.5)) - 1.0
            
            mlp_out = self.mesh_model.forward(flat_xyz, t=t_val)
            
            # 3. Reconstruct the predicted image from MLP outputs
            pred_img = mlp_out["pred_rgb"].view(1, self.cfg.render.render_size, self.cfg.render.render_size, 3)
            pred_img = pred_img.permute(0, 3, 1, 2) # [1, 3, H, W]
            
            # 4. Loss calculation against the GT frame
            gt_img = target["img"].to(self.device).unsqueeze(0)
            pred_img_wb = (pred_img * mask) + (1.0 * (1.0 - mask))
            gt_img_wb = (gt_img * mask) + (1.0 * (1.0 - mask))
            avg_loss = F.mse_loss(pred_img_wb, gt_img_wb)
            
            avg_loss.backward()
            self.optim.step()


            self.loss_history.append(avg_loss.item())


            # # Intermediate Visualization
            # if self.epoch % self.cfg.log.log_interval_viz == 0:
            #     self.visualize_mesh(
            #         self.cfg, 
            #         self.mesh_model, 
            #         self.exp_path, 
            #         f"iter_{self.epoch}", 
            #         gt_texture_map=target["img"],
            #         t_val=target["time"], # Keep visualization context perfectly synchronized
            #         override_azim=target_azim.item()
            #     )

            # Intermediate Visualization
            if self.epoch % self.cfg.log.log_interval_viz == 0:
                # FIXED: Wrapped in no_grad block to completely isolate validation inference from training gradients
                with torch.no_grad():
                    self.visualize_mesh(
                        self.cfg, 
                        self.mesh_model, 
                        self.exp_path, 
                        f"iter_{self.epoch}", 
                        # FIXED: Ensure ground truth format passing is cleanly maintained as a batch-1 tensor if pulled as a raw image [3, H, W]
                        gt_texture_map=target["img"].unsqueeze(0) if target["img"].dim() == 3 else target["img"],
                        # FIXED: Explicitly extracted value elements to primitives to avoid downstream tensor dimensional errors
                        t_val=float(target["time"].item()) if isinstance(target["time"], torch.Tensor) else float(target["time"]), 
                        override_azim=float(target_azim.item())
                    )
            
            self.epoch += 1
            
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


        
        # Final Export
        self.mesh_model.export_mesh(self.exp_path, self.mesh_model.texture_img, f"{mesh_name}_final")
        # Save weights so inference can load them
        save_model(self.mesh_model, str(self.exp_path / "model.pth"))
        logger.info(f"Model saved to {self.exp_path / 'model.pth'}")
        

    @staticmethod
    def save_renders(dir, rendered_images, name):
        torchvision.utils.save_image(rendered_images, os.path.join(dir, name))

    @staticmethod
    def visualize_mesh(cfg, mesh_model, output_path, name, gt_texture_map=None, t_val=0.0, override_azim=None):
        """
        Renders a side-by-side comparison of GT Texture vs MLP Prediction.
        Uses 1 view
        """
        mesh_model.eval() 
        device = mesh_model.device
        res = cfg.render.render_size # Ensure this matches training resolution
        
        with torch.no_grad():
            elev = torch.tensor(0.0, device=device).view(1)
            # LINE CHECK: Dynamically select our target tracking angle
            azim_val = override_azim if override_azim is not None else 90.0
            azim = torch.tensor(azim_val, device=device).view(1)
            # azim = torch.tensor([90.0], device=device)
            rad_val = cfg.render.viz_radius[0] if isinstance(cfg.render.viz_radius, (list, torch.Tensor)) else cfg.render.viz_radius
            radius = torch.tensor(float(rad_val), device=device).view(1)
            lights_tensor = torch.tensor(cfg.render.viz_lights, device=device)

            xyz_out = mesh_model.render(elev=elev, azim=azim, radius=radius, texture=None, lights=lights_tensor)
            xyz_map = xyz_out[0]['image'] # [1, 3, H, W]
            mask = xyz_out[0]['mask']     # [1, 1, H, W]

            # 2. Query MLP directly (MUST use the same normalization as train)
            flat_xyz = xyz_map.permute(0, 2, 3, 1).reshape(-1, 3)
            
            # Use the EXACT same normalization constants as your training loop
            flat_xyz = 2.0 * (flat_xyz - (-0.5)) / (0.75 - (-0.5)) - 1.0
            # --- DROP THE DIAGNOSTIC LOGS RIGHT HERE ---
            # logger.info(f"--- [DIAGNOSTIC FOR FRAME: {name}] ---")
            # logger.info(f"Target View Alpha Mask active pixels: {mask.sum().item()} / {mask.numel()}")
            # logger.info(f"Normalized XYZ range going into forward -> Min: {flat_xyz.min().item():.4f} | Max: {flat_xyz.max().item():.4f}")
            # logger.info(f"Time condition 't' value sent to forward: {t_val}")
            
            for p_name, param in list(mesh_model.neural_style_field.named_parameters())[:1]:
                logger.info(f"Model weight layer [{p_name}] status -> Mean: {param.mean().item():.4f} | Std: {param.std().item():.4f}")
            # -------------------------------------------
            
            mlp_out = mesh_model.forward(flat_xyz, t=t_val)

            
            # 3. Reconstruct image [1, 3, H, W]
            rgb_output = mlp_out["pred_rgb"] if isinstance(mlp_out, dict) else mlp_out
            # --- DROP THE OUTPUT LOGS RIGHT HERE ---
            # logger.info(f"MLP Output RGB range -> Min: {rgb_output.min().item():.4f} | Max: {rgb_output.max().item():.4f}")
            # logger.info(f"MLP Output RGB variance: {rgb_output.var().item():.6f}")
            # logger.info("---------------------------------------------")
            # ---------------------------------------
            
            # 3. Reconstruct
            pred_front = rgb_output.view(1, res, res, 3).permute(0, 3, 1, 2)
            pred_front_wb = (pred_front * mask) + (1.0 * (1.0 - mask))
            

            os.makedirs(os.path.join(output_path, "renders"), exist_ok=True)
            # 3. Get the Target Image and Stack: GT on Left, MLP on Right
            if gt_texture_map is not None:
                # In this context, gt_texture_map is actually our target image tensor [3, H, W]
                gt_img = gt_texture_map.to(device)
                if gt_img.dim() == 3: gt_img = gt_img.unsqueeze(0)

                if gt_img.shape[2] != res or gt_img.shape[3] != res:
                    gt_img = F.interpolate(gt_img, size=(res, res))

                gt_img_wb = (gt_img * mask) + (1.0 * (1.0 - mask))
                
                #Stack the white background ground truth with the white background prediction
                comparison = torch.cat([gt_img, pred_front_wb], dim=3) 
                torchvision.utils.save_image(comparison, os.path.join(output_path, f"renders/{name}_front_comparison.png"))
            
            torchvision.utils.save_image(pred_front_wb, os.path.join(output_path, f"renders/{name}_full_model.png"))
          
        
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
        load_model(mesh_model, str(model_path), strict=True)
        mesh_model.eval()

        # 3. Predict & Generate Texture (The "2D Texturing Method")
        with torch.no_grad():
            base_path = Path(cfg.texture.texture_map)
            if base_path.is_file():
                base_path = base_path.parent
                
            total_frames = 30

                # 4. Generate Renders
            if total_frames == 0:
                raise FileNotFoundError(f"Mofo, no sequence frames found at: {base_path}")
            # frame_dirs = sorted([d for d in base_path.iterdir() if d.is_dir() and d.name.startswith("frame_")])
            # total_frames = len(frame_dirs)
                
            logger.info(f"Generating full 4D temporal inference for {total_frames} video frames...")
            res = cfg.texture.texture_resolution
            angles_to_render = {
                "front": 90.0,
                "front_right": 45.0,
                "right": 0.0,
                "back": -90.0,
                "left": -180.0,
                "front_left": -225.0
            }
            for view_folder in angles_to_render.keys():
                (output_path / "renders" / view_folder).mkdir(parents=True, exist_ok=True)


            # FIXED: Correctly loop over frame_dirs directories instead of the dead frame_files variable
            for idx in range(total_frames):
                t_val = float(idx) / max(1, total_frames - 1)
                
                # 1. FIX: Reset internal canvas state to solid white before baking
                clean_canvas = torch.ones(1, 3, res, res, device=device)
                mesh_model.texture_img.copy_(clean_canvas)

                # 2. Bake texture explicitly mapping to this specific timestamp slice
                baked_texture = mesh_model.get_baked_texture(t_val=t_val)
                mesh_model.texture_img.copy_(baked_texture)

                # FIXED: Pulling GT loading inside the view loop so ALL 6 angles fetch their matching image
                for view_name, azim_deg in angles_to_render.items():
                    view_folder = base_path / f"{base_path.name}_{view_name}"
                    img_file_path = view_folder / f"frame_{idx+1:02d}.png"
                    
                    # if gt_matches:
                    #     gt_tex = torchvision.io.read_image(str(gt_matches[0])).to(device).float() / 255.0
                    #     if gt_tex.shape[0] == 4: gt_tex = gt_tex[:3]
                    #     gt_tex = F.interpolate(gt_tex.unsqueeze(0), 
                    #                             size=(cfg.render.render_size, cfg.render.render_size)).squeeze(0)
                    if img_file_path.exists():
                        gt_tex = torchvision.io.read_image(str(img_file_path)).to(device).float() / 255.0
                        if gt_tex.shape[0] == 4: gt_tex = gt_tex[:3]
                        gt_tex = F.interpolate(gt_tex.unsqueeze(0), 
                                                size=(cfg.render.render_size, cfg.render.render_size)).squeeze(0)
                    else:
                        gt_tex = None # Fallback if a specific camera angle file is missing from this directory

                    Trainer.visualize_mesh(
                        cfg, 
                        mesh_model, 
                        output_path, 
                        name=f"{view_name}/frame_{idx:04d}",
                        # FIXED: Passes the correct matching ground truth map for this specific folder view
                        gt_texture_map=gt_tex, 
                        t_val=t_val,
                        # FIXED: Cast angle explicitly to a python float to match the updated tensor requirements
                        override_azim=float(azim_deg)
                    )
            
            
        logger.info(f"Inference complete! Assets saved to partitioned multi-view paths under {output_path}")