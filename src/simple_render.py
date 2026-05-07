import torch
import torchvision
import kaolin as kal
import numpy as np
from pathlib import Path
from loguru import logger

# ==========================================
# 1. THE RENDERER CLASS
# ==========================================
class Renderer:
    def __init__(self, device, dim=(1024, 1024), lights=None):
        camera = kal.render.camera.generate_perspective_projection(np.pi / 3).to(device)
        self.device = device
        self.camera_projection = camera
        self.dim = dim # <--- This sets your resolution
        self.lights = lights if lights is not None else torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unsqueeze(0).to(device)

    @staticmethod
    def get_camera_from_view(elev, azim, r=3.0, look_at_height=0.0, device=torch.device('cuda')):
        elev = torch.as_tensor(elev, device=device).float() * (np.pi / 180.0)
        azim = torch.as_tensor(azim, device=device).float() * (np.pi / 180.0)
        x = r * torch.cos(elev) * torch.cos(azim)
        y = r * torch.sin(elev)
        z = r * torch.cos(elev) * torch.sin(azim)
        B = elev.shape[0] if elev.dim() > 0 else 1
        pos = torch.stack([x, y, z], dim=-1).view(B, 3).to(device)
        look_at = torch.zeros_like(pos)
        look_at[:, 1] = look_at_height
        up = torch.tensor([0.0, 1.0, 0.0], device=device).unsqueeze(0).repeat(B, 1)
        return kal.render.camera.generate_transformation_matrix(pos, look_at, up).to(device)

    def render_mesh(self, mesh, colors, elev, azim, radius=2, lighting=True):
        B = elev.shape[0]
        face_attributes = kal.ops.mesh.index_vertices_by_faces(colors.unsqueeze(0).repeat(B, 1, 1), mesh.faces.long())
        camera_transform = self.get_camera_from_view(elev, azim, r=radius).to(self.device)
        
        face_vertices_camera, face_vertices_image, face_normals = kal.render.mesh.prepare_vertices(
            mesh.vertices.to(self.device), mesh.faces.to(self.device).long(), self.camera_projection, camera_transform=camera_transform)

        image_features, face_idx = kal.render.mesh.rasterize(self.dim[1], self.dim[0], face_vertices_camera[:, :, :, -1],
                                                              face_vertices_image, face_attributes)
        mask = (face_idx > -1).float()[..., None]
        
        if lighting:
            image_normals = []
            for i in range(B):
                image_normals.append(face_normals[i, face_idx[i], :])
            image_normals = torch.stack(image_normals)
            image_lighting = kal.render.mesh.spherical_harmonic_lighting(image_normals, self.lights.repeat(B, 1))
            image_features = torch.clamp(image_features * image_lighting.unsqueeze(-1), 0.0, 1.0)

        return image_features.permute(0, 3, 1, 2), mask.permute(0, 3, 1, 2)

# ==========================================
# 2. RUN LOGIC
# ==========================================
@torch.no_grad()
def run_render():
    OBJ_PATH = "/net/projects/ranalab/rajhansini/dynamic_texture/meshes/spot.obj"
    SAVE_DIR = Path("/net/projects/ranalab/rajhansini/MV-Adapter-Fresh/outputs/renders_of_spot")
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info(f"Loading Mesh: {OBJ_PATH}")
    mesh = kal.io.obj.import_mesh(OBJ_PATH).to(device)
    
    # RESOLUTION IS SET HERE (1024x1024)
    renderer = Renderer(device=device, dim=(1024, 1024))

    # 12 Angles for a full set
    elev = torch.tensor([0.0, 0.0, 0.0, 0.0, 89.9, -89.9, 20.0, 20.0, 20.0, 20.0, -20.0, -20.0], device=device)
    azim = torch.tensor([0.0, 90.0, 180.0, 270.0, 0.0, 0.0, 45.0, 135.0, 225.0, 315.0, 45.0, 135.0], device=device)
    
    logger.info(f"Rendering 12 views at {renderer.dim[0]}x{renderer.dim[1]}...")
    colors = torch.ones_like(mesh.vertices) * 0.8
    
    imgs, masks = renderer.render_mesh(
        mesh=mesh,
        colors=colors,
        elev=elev,
        azim=azim,
        radius=2.0,
        lighting=True
    )

    # SAVE INDIVIDUAL PHOTOS
    for i in range(imgs.shape[0]):
        out_path = SAVE_DIR / f"spot_view_{i:02d}.png"
        torchvision.utils.save_image(imgs[i], out_path)
        logger.info(f"Saved: {out_path}")

    logger.success(f"Successfully saved 12 individual photos to {SAVE_DIR}")

if __name__ == "__main__":
    run_render()