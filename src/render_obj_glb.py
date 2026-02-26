import os
# MUST BE AT THE TOP: Tells the system to render without a display
os.environ['PYOPENGL_PLATFORM'] = 'egl'

import trimesh
import pyrender
import numpy as np
from PIL import Image
from pathlib import Path
import argparse

def render_mesh(mesh_path, texture_path, output_dir, size=1024):
    print(f"--- Loading: {Path(mesh_path).name} ---")
    
    # 1. Load Mesh using Trimesh
    tm = trimesh.load(mesh_path, process=False)
    
    # Handle Scene vs Mesh
    if isinstance(tm, trimesh.Scene):
        tm = trimesh.util.concatenate([m for m in tm.geometry.values()])

    # 2. Normalize Geometry
    tm.vertices -= tm.center_mass
    tm.vertices /= (np.max(np.abs(tm.vertices)) * 1.1)

    # 3. Setup Pyrender Scene
    mesh = pyrender.Mesh.from_trimesh(tm)
    scene = pyrender.Scene(ambient_light=[0.5, 0.5, 0.5])
    scene.add(mesh)

    # Add lighting
    light = pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=3.0)
    scene.add(light, pose=np.eye(4))

    # 4. Offscreen Renderer (This is why it won't crash on the cluster)
    r = pyrender.OffscreenRenderer(size, size)

    # 5. Define Camera Poses
    dist = 2.0
    views = {
        "front":  trimesh.transformations.translation_matrix([0, 0, dist]),
        "back":   trimesh.transformations.rotation_matrix(np.pi, [0, 1, 0]) @ trimesh.transformations.translation_matrix([0, 0, dist]),
        "left":   trimesh.transformations.rotation_matrix(-np.pi/2, [0, 1, 0]) @ trimesh.transformations.translation_matrix([0, 0, dist]),
        "right":  trimesh.transformations.rotation_matrix(np.pi/2, [0, 1, 0]) @ trimesh.transformations.translation_matrix([0, 0, dist]),
        "top":    trimesh.transformations.rotation_matrix(-np.pi/2, [1, 0, 0]) @ trimesh.transformations.translation_matrix([0, 0, dist]),
        "bottom": trimesh.transformations.rotation_matrix(np.pi/2, [1, 0, 0]) @ trimesh.transformations.translation_matrix([0, 0, dist]),
    }

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 6. Render Loop
    for i, (name, pose) in enumerate(views.items()):
        camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0)
        cam_node = scene.add(camera, pose=pose)
        
        color, _ = r.render(scene)
        
        save_file = output_path / f"view_{i}_{name}.png"
        Image.fromarray(color).save(save_file)
        print(f"  [✓] Saved {name}")
        
        scene.remove_node(cam_node)

    r.delete()
    print(f"Done! Renders saved to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=str, required=True)
    parser.add_argument("--texture", type=str, help="Optional texture for OBJ")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--size", type=int, default=1024)
    args = parser.parse_args()
    render_mesh(args.mesh, args.texture, args.out, args.size)