import os
import sys

# Force the current directory into the path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

import torch
import torchvision
from loguru import logger

# Now these should work if the files are in the same folder
try:
    from models.mesh import Mesh
    from utils import inverse_map_batched, bake_surface_features
except ImportError as e:
    logger.error(f"Import failed: {e}")
    logger.info(f"Files in current dir: {os.listdir(current_dir)}")
    sys.exit(1)


def test_sword_mapping():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load your Sword Mesh using Paintbrush's Mesh class
    # Update this path to where your sword.obj is
    mesh_path = "/net/projects/ranalab/rajhansini/MV-Adapter-Fresh/outputs/sword_test_run/uv_sword_final/1ccd5c1563ea4f5fb8152eac59dabd5c_textured.obj"
    mesh = Mesh(mesh_path, device)
    
    # 2. Get UV Triangles (vt and ft from the mesh)
    # Note: Ensure your Mesh class populates vt and ft during init
    # If not, you'll need the xatlas part from MeshModel
    vt, ft = mesh.vt.to(device), mesh.ft.to(device) # <--- ADD .to(device) HERE
    triangles = vt[ft.long()]

    # 3. Run Inverse Map (The core test)
    res = 1024
    surface_points, texel_indices = inverse_map_batched(
        triangles, 
        res, 
        mesh, 
        device=device,
        anti_aliasing=True
    )
    
    logger.success(f"Inverse map computed! Surface points: {surface_points.shape}")

    # 4. Load your generated 2D Texture
    tex_path = "/net/projects/ranalab/rajhansini/MV-Adapter-Fresh/outputs/sword_test_run/uv_sword_final/1ccd5c1563ea4f5fb8152eac59dabd5c_texture.png"
    texture_img = torchvision.io.read_image(tex_path).float().div(255).to(device)
    # Flatten texture for sampling
    # texture_img shape is [3, 1024, 1024]
    
    # 5. Sample features from the texture using texel_indices
    # This simulates what the MLP would do
    C, H, W = texture_img.shape
    flat_tex = texture_img.view(C, -1).T # [N, 3]
    sampled_features = flat_tex[texel_indices]

    # 6. Bake it back to see if it aligns
    re_baked_tex = bake_surface_features(
        sampled_features, 
        texel_indices, 
        torch.zeros((res, res, 3), device=device),
        anti_aliasing=True
    )

    final_img = re_baked_tex.squeeze().permute(2, 0, 1).cpu()

    torchvision.utils.save_image(final_img, "inverse_map_test_result.png")
    logger.info("Test finished. Check inverse_map_test_result.png")

if __name__ == "__main__":
    test_sword_mapping()