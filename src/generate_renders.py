"""
Simple script to generate 8 reference renders of a mesh without any texture mapping.
Just renders the mesh geometry from 8 canonical views.
"""
import torch
import torchvision
from pathlib import Path
import sys
import argparse
from loguru import logger

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from models.mesh import Mesh
from models.render import Renderer


def generate_reference_renders(mesh_path: str, output_dir: str = "./reference_renders", render_size: int = 1024):
    """
    Generate 8 reference renders of a mesh from canonical viewpoints.

    Args:
        mesh_path: Path to .obj file
        output_dir: Directory to save renders
        render_size: Resolution of rendered images
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Setup output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    mesh_name = Path(mesh_path).stem
    logger.info(f"Loading mesh: {mesh_name}")

    # Load and normalize mesh
    mesh = Mesh(mesh_path, device)
    mesh.normalize_mesh(inplace=True, target_scale=0.6, dy=0.25)

    # Initialize renderer
    renderer = Renderer(device=device, dim=(render_size, render_size))

    # Setup 8 canonical views (every 45 degrees)
    elevations = torch.tensor([0.0] * 8, device=device)
    azimuths = torch.tensor([0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0], device=device)
    radius = torch.tensor([1.5], device=device)

    # Create uniform gray vertex colors
    num_vertices = mesh.vertices.shape[0]
    vertex_colors = torch.tensor([0.7, 0.7, 0.7], device=device).unsqueeze(0).repeat(num_vertices, 1)

    logger.info(f"Generating 8 reference renders at {render_size}x{render_size}...")

    # Render each view
    for i, (elev, azim) in enumerate(zip(elevations, azimuths)):
        # Render mesh with vertex colors
        pred_features, mask = renderer.render_mesh(
            mesh,
            vertex_colors,
            elev.unsqueeze(0),
            azim.unsqueeze(0),
            radius
        )

        # Composite with white background
        mask = mask.detach()
        pred_map = (pred_features * mask) + (1 * (1 - mask))

        # Save render
        save_path = output_path / f"{mesh_name}_v{i}_ref.png"
        torchvision.utils.save_image(pred_map, save_path)
        logger.info(f"  Saved view {i}: {save_path}")

    logger.info(f"✓ All renders saved to {output_path}")
    logger.info(f"  Files: {mesh_name}_v0_ref.png through {mesh_name}_v7_ref.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate 8 reference renders of a mesh")
    parser.add_argument("--mesh", type=str, required=True, help="Path to .obj file")
    parser.add_argument("--output", type=str, default="./reference_renders", help="Output directory")
    parser.add_argument("--size", type=int, default=1024, help="Render resolution")

    args = parser.parse_args()

    generate_reference_renders(args.mesh, args.output, args.size)