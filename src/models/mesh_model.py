import os

import kaolin as kal
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from loguru import logger

from .mesh import Mesh
from .render import Renderer
from utils import bake_surface_features  # Adjust the path if it's in a different file
from pathlib import Path
from models.neural_highlighter import NeuralHighlighter
from models.neural_style_field import NeuralStyleField
from utils import inverse_map_batched
from PIL import Image
from torchvision import transforms

class MeshModel(nn.Module):
    def __init__(
        self,
        cfg: dict,
        render_grid_size: int = 64,
        texture_resolution: int = 1024,
        device=torch.device("cuda"),
    ):
        super().__init__()
        self.device = device
        self.cfg = cfg
        self.dy = self.cfg.mesh.dy
        self.mesh_scale = self.cfg.mesh.shape_scale
        self.texture_resolution = texture_resolution
        
        # 1. Initialize Renderer
        self.renderer = Renderer(device=self.device, dim=(render_grid_size, render_grid_size))
        
        # 2. Initialize Mesh (Pulls internal_vertex_colors from GLB)
        self.mesh = self.init_mesh()

        # 3. 3D-to-3D Setup: MLP inputs are vertex positions
        logger.info("3D-to-3D Mode active: Using vertex colors from GLB.")
        self.vt = self.mesh.vt.to(self.device).clone() 
        self.vt[:, 1] = 1.0 - self.vt[:, 1] # Flip V
        self.ft = self.mesh.ft.to(self.device)
        
        # 2. Compute face attributes for the renderer
        self.face_attributes = kal.ops.mesh.index_vertices_by_faces(
            self.vt.unsqueeze(0),
            self.ft.long()).detach()
        # 3. Dense Texture Setup: Get 1M surface points and their UVs
        self.surface_points, self.surface_uvs = self.init_texture_map() 

        # 1. Define geometry
        self.vertices = self.mesh.vertices.unsqueeze(0) 
        self.faces = self.mesh.faces.long()
        
        # 2. Use 'self.' to check the bounds
        max_v_idx = self.vertices.shape[1] - 1 
        if self.faces.max() > max_v_idx:
            logger.warning(f"Face indices out of bounds! Clamping.")
            self.faces = torch.clamp(self.faces, min=0, max=max_v_idx)

        # 6. Initialize Neural Networks
        self.neural_style_field = self.init_neural_style_field()
        if self.cfg.network.background_mlp:
            self.bg_nsf = self.init_neural_style_field()
        self.neural_highlighter = self.init_neural_highlighter()
        self.backgrounds = torch.FloatTensor([[1, 1, 1]]).to(self.device)
        res = self.texture_resolution
        
        texture_path = str(self.cfg.texture.texture_map)
        
        # Check if the parser gave us "True" or "False" strings by mistake
        if texture_path.lower() in ["true", "false", "none"] or not os.path.exists(texture_path):
            logger.warning(f"Texture path is INVALID or NOT FOUND: {texture_path}! Using white bullshit.")
            self.texture_img = torch.ones(1, 3, res, res).to(self.device)
        else:
            logger.info(f"Loading REAL texture: {texture_path}")
            pil_img = Image.open(texture_path).convert('RGB')
            
            # Resize to the 2048 you specified in the command line
            transform = transforms.Compose([
                transforms.Resize((res, res)),
                transforms.ToTensor()
            ])
            # This results in [1, 3, 2048, 2048]
            self.texture_img = transform(pil_img).unsqueeze(0).to(self.device)
        # 2. Update all the secondary "shit" buffers to match the real image
        self.masked_texture_img = self.texture_img
        self.binary_texture_img = self.texture_img
        self.masked_background_texture_img = self.texture_img
        
        # This is the probability mask - keeping it as 1s so it doesn't block any pixels
        self.texture_prob = torch.ones(1, 1, res, res).to(self.device)
        print(f"DEBUG: vt max value: {self.vt.max().item()}") 
        print(f"DEBUG: ft max index: {self.ft.max().item()} | vt count: {self.vt.shape[0]}")
        print(f"DEBUG: face_attributes shape: {self.face_attributes.shape}")

    def init_mesh(self):
        mesh = Mesh(self.cfg.mesh.path, self.device)
        mesh.normalize_mesh(inplace=True, target_scale=self.mesh_scale, dy=self.dy)

        return mesh


    def init_neural_highlighter(self):
        nh = NeuralHighlighter(
                self.cfg.network.localization_depth,
                self.cfg.network.width,
                2, # output dim
                input_dim=3,
                positional_encoding=self.cfg.network.positional_encoding,
                sigma=self.cfg.network.localization_sigma,
        )
        return nh
    
    def init_neural_style_field(self):
        nsf = NeuralStyleField(
                self.cfg.network.texture_depth,
                self.cfg.network.width,
                3, # output dim
                input_dim=3,
                positional_encoding=self.cfg.network.positional_encoding,
                sigma=self.cfg.network.texture_sigma,
                clamp=self.cfg.network.clamp,
        )
        return nsf
    
    def init_texture_map(self):
        logger.info("Texture-Based Mode: Computing dense surface points and UVs.")
        triangles_uv = self.vt[self.ft.long()]
        surface_points, pt_idx = inverse_map_batched(
            triangles_uv,
            self.texture_resolution,
            self.mesh,
            device=self.device
        )
        self.texel_indices = pt_idx
        self.texel_indices = pt_idx
        
        
        u = (pt_idx % self.texture_resolution).float() / self.texture_resolution
        v = (pt_idx // self.texture_resolution).float() / self.texture_resolution
        self.surface_uvs = torch.stack([u, v], dim=-1)
        # -----------------------------

        # 3. Store the surface points
        self.surface_points = surface_points

        return self.surface_points.detach(), self.surface_uvs.detach()

    
    def get_ground_truth_colors(self, uv_coords):
        """
        Samples the ground truth color from the loaded texture image using UVs.
        If uv_coords is None, this will purposefully raise an error because 
        the pipeline requires texture data to proceed.
        """
        if uv_coords is None:
            raise ValueError("No UV coordinates provided! The pipeline cannot sample the texture map.")
            
        # Sample directly from the 2048x2048 texture image loaded in __init__
        # This returns the [N, 3] colors for the MLP to learn.
        return self.mesh.sample_texture(uv_coords, self.texture_img)

    def get_baked_texture(self):
        # 1. Query the MLP
        preds = self.forward(self.surface_points)
        pred_rgbs = preds['pred_rgb']
        
        # 2. Extract the template canvas [H, W, 3] from our new high-res buffer
        canvas = self.texture_img[0].permute(1, 2, 0).contiguous()

        # 3. Bake onto the real canvas
        baked_map = bake_surface_features(
            pred_rgbs, 
            self.texel_indices, 
            canvas
        )
        
        # 4. Return as [1, 3, H, W]
        return baked_map.permute(2, 0, 1).unsqueeze(0)

    def init_xatlas_texture_map(self):
        cache_path = Path(self.cfg.log.exp_dir) / 'uv_map'
        Path(cache_path).mkdir(parents=True, exist_ok=True)
        vt_cache, ft_cache = cache_path / 'vt.pth', cache_path / 'ft.pth'
        if vt_cache.exists() and ft_cache.exists():
            logger.info("Loading xatlas texture map from cache")
            vt = torch.load(vt_cache).cuda()
            ft = torch.load(ft_cache).cuda()
        else:
            # unwrap uvs
            import xatlas
            v_np = self.mesh.vertices.cpu().numpy()
            f_np = self.mesh.faces.int().cpu().numpy()
            logger.info(f'Running xatlas to unwrap UVs for mesh: v={v_np.shape} f={f_np.shape}')
            atlas = xatlas.Atlas()
            atlas.add_mesh(v_np, f_np)
            chart_options = xatlas.ChartOptions()
            chart_options.max_iterations = 4
            atlas.generate(chart_options=chart_options)
            vmapping, ft_np, vt_np = atlas[0]  # [N], [M, 3], [N, 2]
            vt = torch.from_numpy(vt_np.astype(np.float32)).float().cuda()
            ft = torch.from_numpy(ft_np.astype(np.int64)).int().cuda()
            os.makedirs(cache_path, exist_ok=True)
            torch.save(vt.cpu(), vt_cache)
            torch.save(ft.cpu(), ft_cache)
        return vt, ft

    def forward(self, x):
        return_dict = {
            "pred_rgb": self.neural_style_field(x),
            "pred_prob": self.neural_highlighter(x)[:, 0]
        }
        if self.cfg.network.background_mlp:
            return_dict["pred_rgb_bg"] = self.bg_nsf(x)
        return return_dict

    def get_params(self):
        params = [*self.neural_style_field.parameters()]
        if self.cfg.network.background_mlp:
            params += [*self.bg_nsf.parameters()]
        params += [*self.neural_highlighter.parameters()]
        return params

    # adapted from https://github.com/eladrich/latent-nerf
    @torch.no_grad()
    def export_ply(self, path, file_name='pred_mesh'):
        v = self.mesh.vertices.cpu()
        faces = self.mesh.faces.cpu()
        
        # Get the predicted colors from your trained MLP
        # We need to predict colors specifically for the vertices to save a valid PLY
        vertex_preds = self.neural_style_field(self.mesh.vertices)
        colors = (vertex_preds.clamp(0, 1) * 255).cpu().byte()
        
        os.makedirs(path, exist_ok=True)
        out_file = os.path.join(path, f'{file_name}.ply')
        
        with open(out_file, 'w') as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {v.shape[0]}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f.write(f"element face {faces.shape[0]}\n")
            f.write("property list uchar int vertex_indices\nend_header\n")
            
            # Write Vertices + Colors
            for i in range(v.shape[0]):
                f.write(f"{v[i,0]} {v[i,1]} {v[i,2]} {colors[i,0]} {colors[i,1]} {colors[i,2]}\n")
            
            # Write Faces
            for i in range(faces.shape[0]):
                f.write(f"3 {faces[i,0]} {faces[i,1]} {faces[i,2]}\n")

                
    @torch.no_grad()
    def export_mesh(self, path, texture, file_name=''):
        v, f = self.mesh.vertices, self.mesh.faces.int()
        h0, w0 = 256, 256

        # v, f: torch Tensor
        v_np = v.cpu().numpy()  # [N, 3]
        f_np = f.cpu().numpy()  # [M, 3]

        vt_np = self.vt.detach().cpu().numpy()
        ft_np = self.ft.detach().cpu().numpy()

        # save the texture image
        torchvision.utils.save_image(texture, os.path.join(path, f'{file_name}_albedo.png'))

        # save obj (v, vt, f /)
        obj_file = os.path.join(path, f'{file_name}_mesh.obj')
        mtl_file = os.path.join(path, f'{file_name}_mesh.mtl')

        logger.info(f'writing obj mesh to {obj_file}')
        with open(obj_file, "w") as fp:
            fp.write(f'mtllib {file_name}_mesh.mtl \n')

            for v in v_np:
                fp.write(f'v {v[0]} {v[1]} {v[2]} \n')

            for v in vt_np:
                fp.write(f'vt {v[0]} {v[1]} \n')

            fp.write(f'usemtl mat0 \n')
            for i in range(len(f_np)):
                fp.write(
                    f"f {f_np[i, 0] + 1}/{ft_np[i, 0] + 1} {f_np[i, 1] + 1}/{ft_np[i, 1] + 1} {f_np[i, 2] + 1}/{ft_np[i, 2] + 1} \n")

        with open(mtl_file, "w") as fp:
            fp.write(f'newmtl mat0 \n')
            fp.write(f'Ka 1.000000 1.000000 1.000000 \n')
            fp.write(f'Kd 1.000000 1.000000 1.000000 \n')
            fp.write(f'Ks 0.000000 0.000000 0.000000 \n')
            fp.write(f'Tr 1.000000 \n')
            fp.write(f'illum 1 \n')
            fp.write(f'Ns 0.000000 \n')
            fp.write(f'map_Kd {file_name}_albedo.png \n')

    def render(self, elev, azim, radius, lights=None, test=False, dims=None, texture_lighting=False):
        self.eval()
        with torch.no_grad():
            # 1. Get current 3D colors from MLP once
            colors = self.neural_style_field(self.mesh.vertices)
            
            # 2. Use your existing render_vertices function
            # This projects the 3D vertex colors into 2D images
            res = self.render_vertices(elev, azim, radius, colors)
            
        return [res, res, res]

    def render_vertices(self, elev, azim, radius, colors):
        pred_features, mask = self.renderer.render_mesh(self.mesh, colors, elev, azim, radius)
        mask = mask.detach()
        pred_map = (pred_features * mask) + (1 * (1 - mask))
        rtn = {'image': pred_map, 'mask': mask, 'foreground': pred_features}
        return rtn

    
   
    def render_texture(self, elev, azim, radius, texture, lighting=False, lights=None):
        # Use the 2D texture renderer correctly
        pred_features, mask = self.renderer.render_texture(
            self.mesh.vertices,
            self.mesh.faces,
            self.face_attributes,
            texture,
            elev=elev,
            azim=azim,
            radius=radius,
            look_at_height=self.dy,
            lighting=lighting,
            lights=lights,
        )
        mask = mask.detach()
        
        # Broadcast background (Fixes the 256x256 crash)
        # Ensure the background is expanded to match the render resolution [B, 3, H, W]
        B, C, H, W = pred_features.shape
        if self.cfg.render.white_background:
            background = torch.ones(B, 3, H, W).to(self.device)
        else:
            # Pick a color and expand it to the full image size
            bg_color = self.backgrounds[torch.randint(len(self.backgrounds), (1,))]
            background = bg_color.view(1, 3, 1, 1).expand(B, 3, H, W)
            
        # Composite the foreground and background
        pred_map = (pred_features * mask) + (background * (1 - mask))
        return {'image': pred_map, 'mask': mask, 'foreground': pred_features}
    