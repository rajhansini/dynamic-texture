import os
import torch
import torchvision
import torch.nn.functional as F
import argparse
import json
from pathlib import Path
from tqdm import tqdm
from loguru import logger
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Core modules from your codebase
from models.mesh_model import MeshModel
from utils import load_model, save_model, seed_everything
from configs.train_config import TrainConfig

def run_self_distillation(cfg: TrainConfig, texture_map_path: str, distill_epochs: int = 5000):
    seed_everything(cfg.optim.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Base input experiment path (Phase-1 outputs location)
    exp_path = Path("/net/projects/ranalab/rajhansini/MV-Adapter-Experimental/outputs/spot_effect/spot_effect_kling_premium_one_epoch_fresh")
    
    # Explicitly hardcoded clean destination output folder for distillation results
    phase2_path = Path("/net/projects/ranalab/rajhansini/MV-Adapter-Experimental/outputs/spot_effect/spot_effect_kling_premium_one_epoch_fresh_second_distillation")
    phase2_path.mkdir(parents=True, exist_ok=True)
    (phase2_path / "renders").mkdir(parents=True, exist_ok=True)
    
    logger.info("🚀 [PHASE 2] Starting Multi-View Disk-Based Distillation Script")
    logger.info(f"📁 Phase-1 Source Directory: {exp_path}")
    logger.info(f"💾 Phase-2 Output Directory: {phase2_path}")

    # 1. Re-initialize Mesh Model & Load Phase 1 Optimized Weights
    mesh_model = MeshModel(
        cfg,
        render_grid_size=cfg.render.render_size,
        texture_resolution=cfg.texture.texture_resolution,
        device=device,
    ).to(device)
    
    model_path = exp_path / "model.pth"
    if not model_path.exists():
        raise FileNotFoundError(f"❌ Missing base model checkpoint at {model_path}. Run Phase-1 training first!")
    
    mesh_model = load_model(mesh_model, str(model_path), strict=True)
    logger.info("✅ Success: Loaded Phase-1 base model weights.")

    # 2. Extract Radius Setup
    rad_val = cfg.render.viz_radius[0] if isinstance(cfg.render.viz_radius, list) else cfg.render.viz_radius
    fixed_radius = torch.tensor([float(rad_val)], device=device)

    # =========================================================================
    # 3. HARVEST DATASET FRAMES DIRECTLY FROM PHASE-1 DISK DIRECTORIES
    # =========================================================================
    target_data = []
    
    # Points back to the original folders to pull your saved input data
    view_directories = {
        "front": {"azim": 270.0, "path": exp_path / "renders" / "front"},
        "left_60": {"azim": 270.0 - 60.0, "path": exp_path / "renders" / "left_60"},
        "right_60": {"azim": 270.0 + 60.0, "path": exp_path / "renders" / "right_60"},
    }

    logger.info("📥 Harvesting multi-view sequences from generated render directories...")

    GLOBAL_MAX_FRAME_ID = 29

    for view_name, properties in view_directories.items():
        dir_path = properties["path"]
        azim_deg = properties["azim"]
        
        # FIXED: Explicitly target only the pure inference renders, avoiding side-by-side files
        frame_files = sorted(list(dir_path.glob("frame_*_full_model.png")))
        view_frame_count = len(frame_files)
        
        if view_frame_count == 0:
            logger.error(f"❌ Missing Assets! No valid inference frames (*_full_model.png) discovered under: {dir_path}")
            continue
            
        logger.info(f" -> Pooled {view_frame_count} frames for view [{view_name}] at {azim_deg}°")
        
        import re  # <--- CRITICAL: Missing import added inline to prevent NameError
        for f_path in frame_files:  # <--- Cleaned up unused idx variable
            match = re.search(r'frame_(\d+)', f_path.name)
            if not match:
                continue
            frame_idx = int(match.group(1))
            
            # Locked to 29.0 matching your exact 0000-0029 terminal frame count
            t_val = float(frame_idx) / 29.0
                    
            # Load frame, strip alpha if present, and resize to target render size
            img = torchvision.io.read_image(str(f_path)).to(device).float() / 255.0
            if img.shape[0] == 4: 
                img = img[:3]
                
            img = F.interpolate(
                img.unsqueeze(0), 
                size=(cfg.render.render_size, cfg.render.render_size)
            ).squeeze(0)
            
            # Store elements inside RAM memory to preserve active GPU workspace space
            target_data.append({
                "img": img.detach().cpu(),
                "elev": torch.tensor(0.0),
                "azim": torch.tensor(azim_deg),
                "time": t_val
            })

    logger.info(f"🥞 Frame pool complete! Total combined dataset size: {len(target_data)}")

    # =========================================================================
    # 4. SECONDARY DISTILLATION OPTIMIZATION SETUP
    # =========================================================================
    mesh_model.train()
    trainable_params = list(mesh_model.parameters())
    if len(trainable_params) == 0:
        trainable_params = mesh_model.get_params()
    
    # 0.5x learning rate for fine-grained multi-view blending without exploding details
    optimizer = torch.optim.Adam(trainable_params, lr=cfg.optim.lr * 0.5)
    loss_history = []
    
    # Initialize Kaolin face attributes for training mode coordinate queries
    import kaolin as kal
    mesh_model.vt = mesh_model.mesh.vt.to(device).clone()
    mesh_model.face_attributes = kal.ops.mesh.index_vertices_by_faces(
        mesh_model.vt.unsqueeze(0),
        mesh_model.ft.long()
    ).detach()

    # =========================================================================
    # 5. TRAINING DISTILLATION LOOP
    # =========================================================================
    logger.info(f"🏋️ Training MLP on consolidated pool for {distill_epochs} smoothing iterations...")
    pbar = tqdm(total=distill_epochs)
    
    for epoch in range(distill_epochs):
        optimizer.zero_grad()
        
        # Pick a target perspective uniformly at random from the multi-view pool
        frame_idx = torch.randint(0, len(target_data), (1,)).item()
        target = target_data[frame_idx]
        
        target_elev = target["elev"].to(device).unsqueeze(0)
        target_azim = target["azim"].to(device).unsqueeze(0)
        t_val = target["time"]
        
        # Render spatial coordinate mapping matching the chosen perspective 
        xyz_out = mesh_model.render(
            elev=target_elev, 
            azim=target_azim, 
            radius=fixed_radius,
            texture=None,
            lights=torch.tensor(cfg.render.viz_lights, device=device) if hasattr(cfg.render, 'viz_lights') else None
        )
        xyz_map = xyz_out[0]['image']
        mask = xyz_out[0]['mask']
        
        # Format and normalize input coordinates for MLP forward pass
        flat_xyz = xyz_map.permute(0, 2, 3, 1).reshape(-1, 3)
        flat_xyz = 2.0 * (flat_xyz - (-0.5)) / (0.75 - (-0.5)) - 1.0
        
        mlp_out = mesh_model.forward(flat_xyz, t=t_val)
        
        pred_img = mlp_out["pred_rgb"].view(1, cfg.render.render_size, cfg.render.render_size, 3).permute(0, 3, 1, 2)
        gt_img = target["img"].to(device).unsqueeze(0)
        
        # Background canvas blending boundary layer calculations
        pred_img_wb = (pred_img * mask) + (1.0 * (1.0 - mask))
        gt_img_wb = (gt_img * mask) + (1.0 * (1.0 - mask))
        
        loss = F.mse_loss(pred_img_wb, gt_img_wb)
        loss.backward()
        optimizer.step()
        
        loss_history.append(loss.item())
        pbar.set_description(f"Loss: {loss.item():.5f}")
        pbar.update(1)
        
        # Periodic validation outputs saved into your NEW storage directory path
        if epoch % cfg.log.log_interval_viz == 0:
            with torch.no_grad():
                xyz_visual = (xyz_map - (-0.5)) / (1.0 - (-0.5))
                xyz_visual_wb = (torch.clamp(xyz_visual, 0.0, 1.0) * mask) + (1.0 * (1.0 - mask))
                side_by_side = torch.cat([gt_img_wb, xyz_visual_wb], dim=3)
                torchvision.utils.save_image(side_by_side, phase2_path / "renders" / f"distill_verify_step_{epoch}.png")

    pbar.close()

    # =========================================================================
    # 6. EXPORTING UPDATED RUN WEIGHTS TO NEW DIRECTORY
    # =========================================================================
    logger.info("💾 Exporting smoothed neural weights and logging telemetry...")
    save_model(mesh_model, str(phase2_path / "model_distilled.pth"))
    
    plt.figure(figsize=(10, 5))
    plt.plot(loss_history)
    plt.yscale('log')
    plt.title("Phase-2 Self-Distillation Fine-Tuning Convergence")
    plt.grid(True, which="both", alpha=0.3)
    plt.savefig(str(phase2_path / "distill_loss_plot.png"))
    plt.close()
    

    # =========================================================================
    # 7. MULTI-VIEW INFERENCE GENERATION USING PIPELINE ARCHITECTURE
    # =========================================================================
    cfg.log.exp_dir = str(phase2_path)
    cfg.texture.texture_map = texture_map_path
    logger.info("🎬 Invoking static inference pipeline method...")
    
    # Corrected import path based on your src file tree structure
    from training.trainer import Trainer
    
    # Triggers your existing pipeline inference method automatically
    Trainer.inference(
        cfg=cfg, 
        output_path=phase2_path, 
        model_path=phase2_path / "model_distilled.pth"
    )
    
    logger.info(f"🎉 Distillation & Multi-View Rendering complete! Results: {phase2_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh_path", type=str, required=True, help="Path to input OBJ mesh")
    parser.add_argument("--texture_map", type=str, required=True, help="Base path to textures or target maps")
    parser.add_argument("--exp_dir", type=str, required=True, help="Path to your active experiment output folder")
    parser.add_argument("--epochs", type=int, default=5000, help="Number of fine-tuning updates")
    args = parser.parse_args()

    # Emulate your pipeline's exact configurations class structures
    cfg = TrainConfig()
    cfg.mesh.path = args.mesh_path
    cfg.texture.texture_map = args.texture_map
    cfg.log.exp_dir = args.exp_dir
    
    run_self_distillation(cfg, texture_map_path=str(args.texture_map), distill_epochs=args.epochs)