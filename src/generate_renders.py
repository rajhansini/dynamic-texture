import torch
import torchvision
from pathlib import Path
import sys
import argparse
import trimesh
import numpy as np
from PIL import Image
import kaolin as kal

# THIS IS THE FIX: Import Renderer from your render.py file
from models.render import Renderer 

def render_6_views(mesh_path, texture_path, output_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mesh_name = Path(mesh_path).stem
    output_path = Path(output_dir) / mesh_name
    output_path.mkdir(parents=True, exist_ok=True)

    # 1. Load Mesh
    # process=True is mandatory to align the UV indices with the vertices
    mesh = trimesh.load(mesh_path, process=True)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.geometry[list(mesh.geometry.keys())[0]]

    verts = torch.from_numpy(mesh.vertices).float().to(device)
    faces = torch.from_numpy(mesh.faces).long().to(device)
    uvs = torch.from_numpy(mesh.visual.uv).float().to(device)

    # 2. Map UVs to Faces [1, num_faces, 3, 2]
    # This ensures Kaolin knows which part of the PNG goes on which triangle
    face_uvs = kal.ops.mesh.index_vertices_by_faces(uvs.unsqueeze(0), faces).to(device)

    # 3. Load Texture
    tex = Image.open(texture_path).convert('RGB')
    # Standard UV mapping often requires a vertical flip for images
    # We use [1.0 - v] logic internally in the mapping if needed, 
    # but for now, we load the raw pixels.
    tex_np = np.array(tex)
    tex_tensor = torch.from_numpy(tex_np).float().permute(2, 0, 1) / 255.0
    tex_tensor = tex_tensor.to(device).unsqueeze(0) 

    # 4. Initialize Renderer
    renderer = Renderer(device=device, dim=(2048, 2048), interpolation_mode='bilinear')

    # 5. Define 6 Viewpoints (Front, Right, Back, Left, Top, Bottom)
    elevations = torch.tensor([0, 0, 0, 0, 89.9, -89.9]).float()
    azimuths = torch.tensor([0, 90, 180, 270, 0, 0]).float()

    print(f"🚀 Starting render: {mesh_name}")

    for i in range(6):
        # Using the render_texture method specifically for UV-mapped OBJs
        image, mask = renderer.render_texture(
            verts, 
            faces, 
            face_uvs, 
            tex_tensor, 
            elev=elevations[i:i+1], 
            azim=azimuths[i:i+1], 
            radius=2.5,
            white_background=True,
            lighting=True  # ENABLE THIS for more clarity and depth
        )
        
        image_final = torch.nn.functional.interpolate(
        image, 
        size=(1024, 1024), 
        mode='bilinear', 
        align_corners=False
        )
    
        save_file = output_path / f"view_{i}.png"
        torchvision.utils.save_image(image_final, save_file)
        print(f"  ✅ Anti-aliased view {i} saved.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=str, required=True)
    parser.add_argument("--texture", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()
    render_6_views(args.mesh, args.texture, args.output)