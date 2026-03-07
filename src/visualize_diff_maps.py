import torch
import torchvision
import os
from pathlib import Path
from models.mesh_model import MeshModel
from configs.train_config import TrainConfig
from utils import load_model

def save_diff_maps():
    # 1. Absolute paths
    base_dir = Path("/net/projects/ranalab/rajhansini/dynamic_texture/src/outputs/sword_test_run/distillation")
    mesh_path = base_dir / "sword_green_shaded_final_mesh.obj" # Use the specific sword mesh
    diff_dir = base_dir / "diff_maps"
    diff_dir.mkdir(exist_ok=True)
    
    cfg = TrainConfig() 
    cfg.mesh.path = str(mesh_path)
    device = torch.device("cuda")
    
    # 2. Init model and load weights
    model = MeshModel(cfg, render_grid_size=cfg.render.render_size, 
                      texture_resolution=cfg.texture.texture_resolution, 
                      device=device).to(device)
    load_model(model, str(base_dir / "model.pth"), strict=False)
    model.eval()
    
    # 3. Use the exact 12-view config from your visualize_mesh
    can_elev = torch.tensor([0.0, 0.0, 0.0, 0.0, 89.9, -89.9], device=device)
    can_azim = torch.tensor([0.0, 90.0, 180.0, 270.0, 0.0, 0.0], device=device)
    int_elev = torch.zeros(6, device=device)
    int_azim = torch.tensor([45.0, 135.0, 225.0, 315.0, 60.0, 300.0], device=device)

    all_elev = torch.cat([can_elev, int_elev])
    all_azim = torch.cat([can_azim, int_azim])
    all_rad = torch.ones_like(all_azim) * float(cfg.render.viz_radius[0])
    lights = torch.Tensor(cfg.render.viz_lights).to(device)[0:1]
    
    # 4. Load GT texture
    gt_tex = torchvision.io.read_image(cfg.texture.texture_map).to(device).float() / 255.0
    
    with torch.no_grad():
        # Render 12 views
        pred_out = model.render(elev=all_elev, azim=all_azim, radius=all_rad, lights=lights)
        gt_out = model.render_texture(elev=all_elev, azim=all_azim, radius=all_rad, lights=lights, texture=gt_tex)
        
        pred_imgs = pred_out[0]['image']
        gt_imgs = gt_out['image']
        
        # Calculate per-pixel absolute difference maps [12, 1, H, W]
        diff_maps = torch.abs(gt_imgs - pred_imgs).mean(dim=1, keepdim=True)
        
        # Save as individual grayscale files
        for i in range(diff_maps.shape[0]):
            save_path = diff_dir / f"diff_view_{i}.png"
            torchvision.utils.save_image(diff_maps[i], str(save_path))
            
    print(f"12-view Difference maps saved to: {diff_dir}")

if __name__ == "__main__":
    save_diff_maps()