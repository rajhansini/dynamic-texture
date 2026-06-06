import torch
import torchvision
from pathlib import Path
from models.mesh_model import MeshModel
from argparse import Namespace
import kaolin as kal

class Map(Namespace):
    def __getattr__(self, name): return self.__dict__.get(name, Map()) 
    def __getitem__(self, key): return self.__dict__.get(key, Map())

def test_isolated_render():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # --- ABSOLUTE PATH SETUPS ---
    obj_path = "/net/projects/ranalab/rajhansini/multi_iSeg/meshes/meshestotrain/teapot_homogenized.obj"
    log_dir = "./debug_output_fixed"
    Path(log_dir).mkdir(exist_ok=True, parents=True)

    # --- CONFIGURATIONS MATCHING YOUR TRAINER ---
    cfg = Map()
    cfg.mesh = Map(path=obj_path, dy=0, shape_scale=1.0)
    # cfg.texture = Map(texture_resolution=1024, global_map_cache=False)
    cfg.network = Map(
        background_mlp=False,
        texture_depth=2,
        width=64,
        mapping_size=64,              # Fallback key
        positional_encoding='fourier',
        texture_sigma=10.0,
        localization_sigma=10.0,
        sigma=10.0,                   # Added direct key to pass float(scale)
        clamp='none',
        localization_depth=2
    )
    cfg.render = Map(
        render_size=512, 
        viz_lights=[[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], # Matching Trainer setup matrix
        viz_radius=[2.5],
        lighting=True # <-- Ensure this stays true to test surface shading normal bugs
    )
    cfg.network = Map(background_mlp=False)
    cfg.log = Map(exp_dir=log_dir) # <-- ADD THIS LINE TO FIX THE PATHLIB CRASH

    # 1. Initialize Mesh Model Architecture
    print("Loading MeshModel architecture...")
    model = MeshModel(cfg, render_grid_size=512, device=device).to(device)

    # 2. Setup a neutral canvas gray atlas texture
    atlas_img = torch.full((1, 3, 1024, 1024), 0.5, device=device)

    # 3. View Settings (Targeting your front diagnostic angle)
    target_elev = torch.tensor([0.0], device=device).unsqueeze(0)
    target_azim = torch.tensor([90.0], device=device).unsqueeze(0)
    target_radius = torch.tensor([2.5], device=device)
    lights_tensor = torch.tensor(cfg.render.viz_lights, device=device)

    # Force face evaluation properties
    model.vt = model.mesh.vt.to(device).clone()
    model.face_attributes = kal.ops.mesh.index_vertices_by_faces(
        model.vt.unsqueeze(0),
        model.ft.long()).detach()

    print("Running diagnostic tests...")
    with torch.no_grad():
        model.eval()

        # -------------------------------------------------------------
        # TEST RUN A: Standard Call (Shows if Backface Culling drops the bottom faces)
        # -------------------------------------------------------------
        out_a = model.render(
            elev=target_elev,
            azim=target_azim,
            radius=target_radius,
            lights=lights_tensor,
            texture=atlas_img
        )
        img_a = out_a[0]['image']
        mask_a = out_a[0]['mask']
        img_wb_a = (img_a * mask_a) + (1.0 * (1.0 - mask_a))
        torchvision.utils.save_image(img_wb_a, f"{log_dir}/test_standard_culling.png")
        print(f"Saved: {log_dir}/test_standard_culling.png")

        # -------------------------------------------------------------
        # TEST RUN B: Overriding Face Vertex Winding (Flips Inside-Out Normals)
        # -------------------------------------------------------------
        # If the homogenization algorithm inverted face connectivity sequences,
        # reversing the face tensor indices patches missing geometry instantly.
        original_ft = model.ft.clone()
        model.ft = model.ft.flip(dims=[1]) # Reverses triangle drawing sequence orders (e.g. [0,1,2] -> [2,1,0])
        
        # Re-index texture attributes matching new order topology
        model.face_attributes = kal.ops.mesh.index_vertices_by_faces(
            model.vt.unsqueeze(0),
            model.ft.long()).detach()

        out_b = model.render(
            elev=target_elev,
            azim=target_azim,
            radius=target_radius,
            lights=lights_tensor,
            texture=atlas_img
        )
        img_b = out_b[0]['image']
        mask_b = out_b[0]['mask']
        img_wb_b = (img_b * mask_b) + (1.0 * (1.0 - mask_b))
        torchvision.utils.save_image(img_wb_b, f"{log_dir}/test_flipped_winding_order.png")
        print(f"Saved: {log_dir}/test_flipped_winding_order.png")
        
        # Reset model properties back to state normal
        model.ft = original_ft

if __name__ == "__main__":
    test_isolated_render()