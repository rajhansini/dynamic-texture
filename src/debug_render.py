import torch
import torchvision
import torch.nn.functional as F
from pathlib import Path
from models.mesh_model import MeshModel
from argparse import Namespace

# Handles nested attributes (cfg.mesh.path, etc.)
class Map(Namespace):
    def __getattr__(self, name):
        return self.__dict__.get(name, Map()) 
    def __getitem__(self, key):
        return self.__dict__.get(key, Map())

def debug_render():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # --- PATHS (Change these if needed) ---
    obj_path = "/net/projects/ranalab/rajhansini/multi_iSeg/meshes/meshestotrain/teapot_homogenized.obj"
    # texture_path = "/net/projects/ranalab/rajhansini/MV-Adapter-Fresh/outputs/monster_distillation_from_video_model/monster_lava_luma_ray_3.14/frame_0013/obj_information/mvadapter_material_frame_0013_textured.png"
    texture_path = "none"
    obj_name = Path(obj_path).stem
    log_dir = "./renders_temporal_mlp"
    Path(log_dir).mkdir(exist_ok=True)

    # --- MATCHING YOUR EXACT CFG STRUCTURE ---
    cfg = Map()
    cfg.mesh = Map(path=obj_path, dy=0, shape_scale=1.0)
    cfg.texture = Map(
        texture_map=texture_path, 
        texture_resolution=1024,
        global_map_cache=False,
        overwrite_inverse_map=True,
        aa_scale=1,
        anti_aliasing=False,
        bake_aa_scale=1,
        bake_anti_aliasing=False
    )
    cfg.render = Map(
        render_size=512, 
        viz_lights=[[1,1,1, 0,0,0, 0,0,0]],
        lighting=True,
        white_background=True
    )
    cfg.network = Map(
        background_mlp=False,
        texture_depth=2,
        width=64,
        positional_encoding='fourier',
        texture_sigma=10.0,
        clamp='none',
        localization_depth=2,
        localization_sigma=10.0
    )
    cfg.log = Map(exp_dir=log_dir)

    # 1. Initialize Model
    print("Initializing MeshModel...")
    model = MeshModel(cfg, render_grid_size=1024, device=device).to(device)

    # 2. Setup Texture (Loading the Atlas)
    atlas_img = torch.full((1, 3, 1024, 1024), 0.5, device=device)

    # 3. Test Loop
    with torch.no_grad():
        # We test both because we suspect your MeshModel needs the flip enabled
        for flip_val in [False]: # Only need one render for solid grey
            label = "grey_render"
            
            model.vt = model.mesh.vt.to(device).clone()
            
            import kaolin as kal
            model.face_attributes = kal.ops.mesh.index_vertices_by_faces(
                model.vt.unsqueeze(0),
                model.ft.long()).detach()

            # Dictionary mapping descriptive view names to their specific azimuth degrees
            canonical_views = {
                "view_0_front": 90.0,
                "view_1_front_right": 45.0,
                "view_2_right": 0.0,
                "view_3_back": -90.0,
                "view_4_left": -180.0,
                "view_5_front_left": -225.0
            }

            for view_name, ang in canonical_views.items():
                out = model.render(
                    elev=torch.tensor([0.0]).to(device),
                    azim=torch.tensor([float(ang)]).to(device),
                    radius=torch.tensor([2.5]).to(device),
                    texture=atlas_img, # Passes the grey tensor,
                    lights=torch.tensor(cfg.render.viz_lights, device=device)
                )
                # Extract image tensor (Expected shape: [Channels, Height, Width])
                render_img = out[0]['image'] 
                
                # Check if Kaolin returned an alpha channel (4 channels: R, G, B, A)
                if render_img.shape[0] == 4:
                    rgb = render_img[:3, :, :]
                    alpha = render_img[3:4, :, :]
                    # Mathematically blend with white: background * (1 - alpha) + rgb * alpha
                    final_img = (1.0 - alpha) + (rgb * alpha)
                else:
                    # If it's 3 channels, find where the pixels are completely empty (0.0) 
                    # and replace those specific pixels with pure white (1.0)
                    bg_mask = (render_img.sum(dim=0, keepdim=True) == 0.0)
                    final_img = torch.where(bg_mask, torch.ones_like(render_img), render_img)

                # save_path = f"{log_dir}/hammer_{view_name}.png"
                save_path = f"{log_dir}/{obj_name}_{view_name}.png"
                torchvision.utils.save_image(final_img, save_path)
                print(f"Saved: {save_path} with solid white background (Azimuth: {ang}°)")

if __name__ == "__main__":
    debug_render()