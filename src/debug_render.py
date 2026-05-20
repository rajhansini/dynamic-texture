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
    log_dir = "./debug_output"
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
        lighting=False,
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

            for ang in [90]:
                out = model.render(
                    elev=torch.tensor([0.0]).to(device),
                    azim=torch.tensor([float(ang)]).to(device),
                    radius=torch.tensor([2.5]).to(device),
                    texture=atlas_img # Passes the grey tensor
                )
                save_path = f"{log_dir}/teapot_lava_azim_{ang}.png"
                torchvision.utils.save_image(out[0]['image'], save_path)
                print(f"Saved: {save_path}")

if __name__ == "__main__":
    debug_render()