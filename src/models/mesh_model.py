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
        self.surface_points = self.mesh.vertices.detach()
        self.texel_indices = None 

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

        num_vertices = self.vertices.shape[1]
        self.vt = torch.zeros((num_vertices, 2)).to(self.device)
        self.ft = self.faces.clone()
        
        self.face_attributes = kal.ops.mesh.index_vertices_by_faces(
            self.vt.unsqueeze(0),
            self.ft.long()).detach()

        # 8. Optimized output buffers
        # We use a single white background for consistency
        self.backgrounds = torch.FloatTensor([[1, 1, 1]]).to(self.device)
        
        # Use 1x1 tensors for textures to save VRAM 
        # (Since we render via vertices, these aren't used for data)
        self.texture_img = torch.ones(1, 3, 1, 1).to(self.device)
        self.masked_texture_img = self.texture_img
        self.binary_texture_img = self.texture_img
        self.masked_background_texture_img = self.texture_img
        self.texture_prob = torch.ones(1, 1, 1, 1).to(self.device)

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
    
    # def init_texture_map(self):
    #     logger.info("Using mesh texture map")
    #     self.vt = self.mesh.vt
    #     self.ft = self.mesh.ft
        
    #     if self.cfg.texture.global_map_cache:
    #         mesh_path = Path(self.cfg.mesh.path)
    #         cache_path = Path('data/inverse_map_cache') / mesh_path.stem / Path(f"{self.cfg.texture.aa_scale}@{self.cfg.texture.texture_resolution}")
    #         if self.cfg.texture.bake_anti_aliasing:
    #             cache_path = cache_path + '_bake_aa'
    #     else:
    #         cache_path = Path(self.cfg.log.exp_dir)
    #     sp_cache, ti_cache = cache_path / 'surface_points.pth', cache_path / 'texel_indices.pth'
    #     if (not self.cfg.texture.overwrite_inverse_map) and sp_cache.exists() and ti_cache.exists():
    #         logger.info("Loading inverse map from cache")
    #         surface_points = torch.load(sp_cache).to(self.device)
    #         texel_indices = torch.load(ti_cache).to(self.device)
    #     else:
    #         logger.info("Computing inverse map and caching for later. This may take a few minutes, but is only required once per mesh. Consider downloading our precomputed inverse maps as specified in the README to skip this step.")
    #         triangles = self.vt[self.ft.long()]
    #         tolerance = 1e-6 # Hard coded for now
    #         pooling_op = torch.nn.MaxPool2d(kernel_size=self.cfg.texture.aa_scale, stride=self.cfg.texture.aa_scale, return_indices=True)
    #         surface_points, texel_indices = inverse_map_batched(
    #             triangles,
    #             self.texture_resolution,
    #             self.mesh,
    #             tolerance=tolerance,
    #             anti_aliasing=self.cfg.texture.anti_aliasing,
    #             aa_scale=self.cfg.texture.aa_scale,
    #             bake_aa_scale=self.cfg.texture.bake_aa_scale,
    #             pooling_operation=pooling_op,
    #             device=self.device,
    #         )
    #         os.makedirs(cache_path, exist_ok=True)
    #         torch.save(surface_points.cpu(), sp_cache)
    #         torch.save(texel_indices.cpu(), ti_cache)
    #         logger.info("Finished computing and caching inverse map")

    #     logger.info("Initialized texture map")
    #     return surface_points.detach(), texel_indices.detach()
    def init_texture_map(self):
        # In 3D-to-3D mode, our "surface points" are just the vertices of the car
        logger.info("3D-to-3D Comparison Mode: Using mesh vertices as MLP input.")
        surface_points = self.mesh.vertices.detach()
        texel_indices = None # We aren't using a 2D texture map anymore
        return surface_points, texel_indices

    
    def get_ground_truth_colors(self):
        # No more sampling from a PNG. 
        # We return the exact color assigned to each 3D vertex in the GLB.
        colors = self.mesh.vertex_colors.to(self.device)
        if colors.max() > 1.0:
            colors = colors.float() / 255.0
        return colors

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
        """Saves the mesh with MLP-predicted colors at each vertex."""
        from torch_geometric.io import save_ply # or use a simple open() write
        
        v = self.mesh.vertices.cpu()
        faces = self.mesh.faces.cpu()
        # Get the MLP colors for every vertex
        colors = (self.neural_style_field(self.surface_points).clamp(0, 1) * 255).cpu().byte()
        
        out_file = os.path.join(path, f'{file_name}.ply')
        logger.info(f"Exporting 3D vertex-colored mesh to {out_file}")
        
        with open(out_file, 'w') as f_out:
            f_out.write("ply\nformat ascii 1.0\n")
            f_out.write(f"element vertex {v.shape[0]}\n")
            f_out.write("property float x\nproperty float y\nproperty float z\n")
            f_out.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f_out.write(f"element face {f.shape[0]}\n")
            f_out.write("property list uchar int vertex_indices\nend_header\n")
            
            for i in range(v.shape[0]):
                f_out.write(f"{v[i,0]} {v[i,1]} {v[i,2]} {colors[i,0]} {colors[i,1]} {colors[i,2]}\n")
            for i in range(f.shape[0]):
                f_out.write(f"3 {f[i,0]} {f[i,1]} {f[i,2]}\n")
                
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

    # def render(self, elev, azim, radius, lights=None, test=False, dims=None, texture_lighting=False):
    #     rtn = []
    #     rtn.append(self.render_texture(elev, azim, radius, self.binary_texture_img, lighting=self.cfg.render.lighting, lights=lights))
    #     if texture_lighting:
    #         rtn.append(self.render_texture(elev, azim, radius, self.masked_texture_img, lighting=self.cfg.render.lighting, lights=lights))
    #     else:
    #         rtn.append(self.render_texture(elev, azim, radius, self.masked_texture_img))
    #     rtn.append(self.render_texture(elev, azim, radius, self.masked_background_texture_img))
    #     return rtn
    def render(self, elev, azim, radius, lights=None, test=False, dims=None, texture_lighting=False):
        self.eval()
        with torch.no_grad():
            # 1. Get current 3D colors from MLP once
            colors = self.neural_style_field(self.surface_points)
            
            # 2. Use your existing render_vertices function
            # This projects the 3D vertex colors into 2D images
            res = self.render_vertices(elev, azim, radius, colors)
            
    # 3. Return a list so the Trainer (which expects a list of passes) doesn't break
    # We return the same result 3 times because you only care about the vertex colors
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
        if self.cfg.render.white_background:
            background = torch.ones(1, 3, 1, 1).to(self.device)
        else:
            background = self.backgrounds[torch.randint(len(self.backgrounds), (1,))].view(1, 3, 1, 1)
            
        pred_map = (pred_features * mask) + (background * (1 - mask))
        return {'image': pred_map, 'mask': mask, 'foreground': pred_features}
    # def render_texture(self, elev, azim, radius, texture, lighting=False, lights=None):
    #     # Use the 2D texture renderer correctly
    #     pred_features, mask = self.renderer.render_texture(
    #         self.mesh.vertices,
    #         self.mesh.faces,
    #         self.face_attributes,
    #         texture,
    #         elev=elev,
    #         azim=azim,
    #         radius=radius,
    #         look_at_height=self.dy,
    #         lighting=lighting,
    #         lights=lights,
    #     )
    #     mask = mask.detach()
        
    #     # Broadcast background (Fixes the 256x256 crash)
    #     if self.cfg.render.white_background:
    #         background = torch.ones(1, 3, 1, 1).to(self.device)
    #     else:
    #         background = self.backgrounds[torch.randint(len(self.backgrounds), (1,))].view(1, 3, 1, 1)
            
    #     pred_map = (pred_features * mask) + (background * (1 - mask))
    #     return {'image': pred_map, 'mask': mask, 'foreground': pred_features}

    # def render_texture(self, elev, azim, radius, texture, background_aug=False, lighting=False, lights=None):
    #     pred_features, mask = self.renderer.render_texture(
    #                                     self.mesh.vertices,
    #                                     self.mesh.faces,
    #                                     self.face_attributes,
    #                                     texture,
    #                                     elev=elev,
    #                                     azim=azim,
    #                                     radius=radius,
    #                                     look_at_height=self.dy,
    #                                     lighting=lighting,
    #                                     lights=lights,
    #                                 )
    #     # mask = mask.detach()
    #     # if self.cfg.render.white_background:
    #     #     pred_map = (pred_features * mask) + (1 * (1 - mask))
    #     #     rtn = {'image': pred_map, 'mask': mask, 'foreground': pred_features}
    #     # else:
    #     #     # Pick a random background color from your list
    #     #     background = self.backgrounds[torch.randint(len(self.backgrounds), (1,))]
            
    #     #     # Use the actual height/width of the mask to ensure shapes match perfectly
    #     #     B, C, H, W = mask.shape
    #     #     # View the background as [1, 3, 1, 1] so it broadcasts over [B, 3, H, W]
    #     #     pred_map = (pred_features * mask) + (background.view(1, 3, 1, 1) * (1 - mask))
            
    #     #     rtn = {'image': pred_map, 'mask': mask, 'foreground': pred_features}
    #     # return rtn
    #     with torch.no_grad():
    #         colors = self.neural_style_field(self.surface_points) # Get RGB from MLP
        
    #     # Use the renderer's ability to render vertex colors directly
    #     pred_features, mask = self.renderer.render_mesh(
    #         self.mesh, 
    #         colors, 
    #         elev, 
    #         azim, 
    #         radius,
    #         look_at_height=self.dy
    #     )
        
    #     mask = mask.detach()
    #     pred_map = (pred_features * mask) + (1 * (1 - mask)) # White background
    #     return {'image': pred_map, 'mask': mask, 'foreground': pred_features}
    