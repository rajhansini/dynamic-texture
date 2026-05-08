import os

import kaolin as kal
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from loguru import logger
from PIL import Image
from torchvision import transforms 
from .mesh import Mesh
from .render import Renderer
from pathlib import Path
from models.neural_highlighter import NeuralHighlighter
from models.neural_style_field import NeuralStyleField
from utils import inverse_map_batched, bake_surface_features


class MeshModel(nn.Module):
    def __init__(
        self,
        cfg: dict,
        render_grid_size: int = 64,
        texture_resolution: int = 1024,
        device=torch.device("cuda"),
        skip_texture_init: bool = False,
    ):
        super().__init__()
        self.device = device
        self.cfg = cfg
        self.dy = self.cfg.mesh.dy
        self.mesh_scale = self.cfg.mesh.shape_scale
        self.texture_resolution = texture_resolution
        self.renderer = Renderer(device=self.device, dim=(render_grid_size, render_grid_size))
        self.mesh = self.init_mesh()

        self.vt = self.mesh.vt.to(self.device).clone() 
        # --- NEW LOGS START ---
        v_min, v_max = self.vt[:, 1].min().item(), self.vt[:, 1].max().item()
        logger.info(f"UV STATS | V-Range: [{v_min:.4f}, {v_max:.4f}]")

                # 1. Find the vertex physically at the very TOP of the 3D mesh (Highest Y)
        v_pos = self.mesh.vertices # [N, 3]
        top_v_index = torch.argmax(v_pos[:, 1]).item()

        # 2. Get the V-coordinate for that specific vertex from the OBJ's raw UVs
        # (Use the index from the face table 'ft' to map vertex to UV)
        # We look at the first face that contains our 'top' vertex
        face_mask = (self.mesh.faces == top_v_index).any(dim=1)
        first_face_idx = torch.where(face_mask)[0][0]
        # Find which corner of that face corresponds to our vertex
        corner_idx = torch.where(self.mesh.faces[first_face_idx] == top_v_index)[0][0]
        # Get the corresponding UV index and then the V value
        uv_idx = self.mesh.ft[first_face_idx, corner_idx].long()
        v_value = self.mesh.vt[uv_idx, 1].item()

        logger.info(f"--- ORIENTATION CHECK ---")
        logger.info(f"Top Mesh Vertex Index: {top_v_index} at Y={v_pos[top_v_index, 1]:.4f}")
        logger.info(f"Corresponding Raw V-coord: {v_value:.4f}")

        if v_value > 0.8:
            logger.info("ORIENTATION: Bottom-to-Top (Standard OpenGL). You NEED the 1-V flip.")
        elif v_value < 0.2:
            logger.info("ORIENTATION: Top-to-Bottom (Image Space). You DO NOT need the 1-V flip.")
        else:
            logger.info("ORIENTATION: Ambiguous. Check your UV unwrap.")

        # Add this right after you load self.vt
        logger.info(f"DEBUG: Checking UV distribution (Sample 5 indices):")
        for i in range(min(5, self.vt.shape[0])):
            logger.info(f"UV[{i}]: {self.vt[i].tolist()}")

        # After the flip operation:
        # self.vt[:, 1] = 1.0 - self.vt[:, 1] 
        logger.info("DEBUG: V-Flip performed. Sample 5 indices AFTER flip:")
        for i in range(min(5, self.vt.shape[0])):
            logger.info(f"UV_flipped[{i}]: {self.vt[i].tolist()}")
        # self.vt[:, 1] = 1.0 - self.vt[:, 1] # Flip V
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
        #  # Check if the parser gave us "True" or "False" strings by mistake
        # if texture_path.lower() in ["true", "false", "none"] or not os.path.exists(texture_path):
        #     logger.warning(f"Texture path is INVALID or NOT FOUND: {texture_path}! Using white bullshit.")
        #     self.texture_img = torch.ones(1, 3, res, res).to(self.device)
        # else:
        #     logger.info(f"Loading REAL texture: {texture_path}")
        #     pil_img = Image.open(texture_path).convert('RGB')
            
        #     # Resize to the 2048 you specified in the command line
        #     transform = transforms.Compose([
        #         transforms.Resize((res, res)),
        #         transforms.ToTensor()
        #     ])
        #     # This results in [1, 3, 2048, 2048]
        #     self.texture_img = transform(pil_img).unsqueeze(0).to(self.device)
        #     # --- NEW LOGS START ---
        #     # Sample the very first pixel (Row 0, Col 0) 
        #     # and the very last pixel (Row N, Col N)
        #     top_left = self.texture_img[0, :, 0, 0].cpu().numpy()
        #     bottom_right = self.texture_img[0, :, -1, -1].cpu().numpy()
        #     logger.info(f"TEXTURE TENSOR DEBUG | Shape: {self.texture_img.shape}")
        #     logger.info(f"Top-Left Pixel (Row 0): {top_left}")
        #     logger.info(f"Bottom-Right Pixel (Last Row): {bottom_right}")


        if os.path.isfile(texture_path):
            logger.info(f"Loading REAL texture: {texture_path}")
            pil_img = Image.open(texture_path).convert('RGB')
            transform = transforms.Compose([
                transforms.Resize((res, res)),
                transforms.ToTensor()
            ])
            self.texture_img = transform(pil_img).unsqueeze(0).to(self.device)
            
            top_left = self.texture_img[0, :, 0, 0].cpu().numpy()
            bottom_right = self.texture_img[0, :, -1, -1].cpu().numpy()
            logger.info(f"TEXTURE TENSOR DEBUG | Shape: {self.texture_img.shape}")
            logger.info(f"Top-Left Pixel (Row 0): {top_left}")
            logger.info(f"Bottom-Right Pixel (Last Row): {bottom_right}")
        else:
            # This handles the "IsADirectoryError" and the "Mismatched Parameter" logic
            logger.warning(f"No valid texture file at {texture_path}. Initializing with blank canvas.")
            # Create a neutral gray canvas [1, 3, res, res]
            self.texture_img = torch.full((1, 3, res, res), 0.5, device=self.device)
            logger.info(f"TEXTURE TENSOR DEBUG | Initialized Blank Shape: {self.texture_img.shape}")

            # ----------------------
        # 2. Update all the secondary "shit" buffers to match the real image
        self.masked_texture_img = self.texture_img
        self.binary_texture_img = self.texture_img
        self.masked_background_texture_img = self.texture_img
        
        # This is the probability mask - keeping it as 1s so it doesn't block any pixels
        self.texture_prob = torch.ones(1, 1, res, res).to(self.device)
        print(f"DEBUG: vt max value: {self.vt.max().item()}") 
        print(f"DEBUG: ft max index: {self.ft.max().item()} | vt count: {self.vt.shape[0]}")
        print(f"DEBUG: face_attributes shape: {self.face_attributes.shape}")
        
        # --- NEW LOGS START ---
        # Check if face_attributes V-coord matches self.vt
        fa_v_min = self.face_attributes[..., 1].min().item()
        fa_v_max = self.face_attributes[..., 1].max().item()
        logger.info(f"RENDERER CHECK | Face Attr V-Range: [{fa_v_min:.4f}, {fa_v_max:.4f}]")
        # ----------------------



        # if not skip_texture_init: # Guan - added to skip texture initialization
        #     # Initialize neural textures
        #     self.texture_img = torch.randn(1, 3, self.texture_resolution, self.texture_resolution).to(self.device)
        #     self.background_img = torch.randn(1, 3, self.texture_resolution, self.texture_resolution).to(self.device)
        #     self.neural_style_field = self.init_neural_style_field()
        #     #if self.cfg.network.background_mlp:
        #     #    self.bg_nsf = self.init_neural_style_field()
        #     self.texture_prob = torch.zeros(self.texture_resolution, self.texture_resolution).to(self.device)
        #     #self.neural_highlighter = self.init_neural_highlighter()

        #     # Initialize texture map
        #     self.surface_points, self.texel_indices = self.init_texture_map()
        #     self.face_attributes = kal.ops.mesh.index_vertices_by_faces(
        #         self.vt.unsqueeze(0),
        #         self.ft.long()
        #     ).detach().to(self.device)
        # else:
        #     # Minimal initialization for rendering only
        #     self.texture_img = torch.ones(1, 3, self.texture_resolution, self.texture_resolution).to(self.device) * 0.7
        #     # Still need UV map and face_attributes for render_texture() to work (this is cheap)

        #     self.vt, self.ft = self.init_xatlas_texture_map()
        #     self.face_attributes = kal.ops.mesh.index_vertices_by_faces(
        #         self.vt.unsqueeze(0),
        #         self.ft.long()
        #     ).detach().to(self.device)

        #     logger.info("Skipped expensive inverse mapping (reference render mode)")

        # # self.backgrounds = torch.FloatTensor([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [1, 1, 1]]).to(self.device)

    def bake_texture(self, t=0.0):
    # No @torch.no_grad() here!
        preds = self.forward(self.surface_points, t=t)
        rgb = preds["pred_rgb"]

        # Create a fresh canvas that is part of the current graph
        # Using zeros_like ensures it's on the same device/dtype
        flat_texture = torch.ones((1, 3, self.texture_resolution**2), device=self.device)

        # Scatter the RGB values into the flat texture
        # This maintains the gradient connection
        flat_texture[:, :, self.texel_indices] = rgb.t()

        # Update the attribute
        self.texture_img = flat_texture.view(1, 3, self.texture_resolution, self.texture_resolution)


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
                input_dim=4,
                positional_encoding=self.cfg.network.positional_encoding,
                sigma=self.cfg.network.texture_sigma,
                clamp=self.cfg.network.clamp,
        )
        return nsf

    def get_baked_texture(self, t=0.0):
        # 1. Query the MLP
        preds = self.forward(self.surface_points, t=t)
        pred_rgbs = preds['pred_rgb']
        
        # 2. Extract the template canvas [H, W, 3] from our new high-res buffer
        canvas = self.texture_img[0].permute(1, 2, 0).contiguous()

        # 3. Bake onto the real canvas
        baked_map = bake_surface_features(
            pred_rgbs, 
            self.texel_indices, 
            canvas
        )
        # --- BAKE ORIENTATION LOG ---
        # We check the top vs bottom of the tensor
        top_color = baked_map[0, :].mean().item()    # Row 0
        bottom_color = baked_map[-1, :].mean().item() # Row H-1
        # logger.info(f"DEBUG: Baked Tensor - Row 0 Mean: {top_color:.4f} | Row H-1 Mean: {bottom_color:.4f}")
        # ----------------------------
        
        # 4. Return as [1, 3, H, W]
        return baked_map.permute(2, 0, 1).unsqueeze(0)
    # map building between 3d surface points and 2d points on the texture map
    def init_texture_map(self):
        #logger.info("Using xatlas texture map")
        if hasattr(self.mesh, 'vt') and self.mesh.vt is not None:
            logger.info("Using UVs already present in MeshModel (preserving flips).")
            #logger.info("Using original UVs found in the OBJ file.")
            # self.vt = self.mesh.vt.to(self.device)
            # self.ft = self.mesh.ft.to(self.device)
        else:
            raise ValueError("FATAL: The OBJ file has no UV coordinates! Export it with UVs from your 3D tool.")

        if self.cfg.texture.global_map_cache:
            mesh_path = Path(self.cfg.mesh.path)
            cache_path = Path('data/inverse_map_cache') / mesh_path.stem / Path(f"{self.cfg.texture.aa_scale}@{self.cfg.texture.texture_resolution}")
            if self.cfg.texture.bake_anti_aliasing:
                cache_path = cache_path + '_bake_aa'
        else:
            cache_path = Path(self.cfg.log.exp_dir)
        sp_cache, ti_cache = cache_path / 'surface_points.pth', cache_path / 'texel_indices.pth'
        if (not self.cfg.texture.overwrite_inverse_map) and sp_cache.exists() and ti_cache.exists():
            logger.info("Loading inverse map from cache")
            self.surface_points = torch.load(sp_cache).to(self.device)
            self.texel_indices = torch.load(ti_cache).to(self.device)
        else:
            logger.info("Computing inverse map and caching for later. This may take a few minutes, but is only required once per mesh. Consider downloading our precomputed inverse maps as specified in the README to skip this step.")
            triangles = self.vt[self.ft.long()]
            tolerance = 1e-6 # Hard coded for now
            pooling_op = torch.nn.MaxPool2d(kernel_size=self.cfg.texture.aa_scale, stride=self.cfg.texture.aa_scale, return_indices=True)
            self.surface_points, self.texel_indices = inverse_map_batched(
                triangles,
                self.texture_resolution,
                self.mesh,
                tolerance=tolerance,
                anti_aliasing=self.cfg.texture.anti_aliasing,
                aa_scale=self.cfg.texture.aa_scale,
                bake_aa_scale=self.cfg.texture.bake_aa_scale,
                pooling_operation=pooling_op,
                device=self.device,
            )
            os.makedirs(cache_path, exist_ok=True)
            torch.save(self.surface_points.cpu(), sp_cache)
            torch.save(self.texel_indices.cpu(), ti_cache)
            logger.info("Finished computing and caching inverse map")

        logger.info("Initialized texture map")
        return self.surface_points.detach(), self.texel_indices.detach()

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

    def forward(self, x, t=0.0):
        """
        x: Spatial points [N, 3]
        t: Scalar time value [0, 1]
        """
        # 1. Create a time column of the same length as our points
        t_tensor = torch.full((x.shape[0], 1), t, device=self.device)
        
        # 2. Concatenate to create [N, 4] vector (Early Fusion)
        x_temporal = torch.cat([x, t_tensor], dim=-1)
        
        return_dict = {
            "pred_rgb": self.neural_style_field(x_temporal),
            "pred_prob": torch.ones(x.shape[0]).to(self.device) 
        }
        return return_dict
    def get_params(self):
        params = [*self.neural_style_field.parameters()]
        return params

    # adapted from https://github.com/eladrich/latent-nerf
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


    def render(self, elev, azim, radius, lights=None, texture=None, **kwargs):
        rtn = []
        # Now it can take the "live" baked texture from the Trainer
        tex = texture if texture is not None else self.texture_img
        
        rtn.append(self.render_texture(
            elev, azim, radius, tex, 
            lighting=self.cfg.render.lighting, 
            lights=lights
        ))
        return rtn


    def render_vertices(self, elev, azim, radius, colors):
        pred_features, mask = self.renderer.render_mesh(self.mesh, colors, elev, azim, radius)
        mask = mask.detach()
        pred_map = (pred_features * mask) + (1 * (1 - mask))
        rtn = {'image': pred_map, 'mask': mask, 'foreground': pred_features}
        return rtn


    def render_texture(self, elev, azim, radius, texture, background_aug=False, lighting=False, lights=None):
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
        # Get actual height and width from the rendered features
        h, w = pred_features.shape[2], pred_features.shape[3]

        if self.cfg.render.white_background:
            pred_map = (pred_features * mask) + (1 * (1 - mask))
        else:
            # Pick a random background color from your list
            bg_color = self.backgrounds[torch.randint(len(self.backgrounds), (1,))]
            # Reshape bg_color to [1, 3, 1, 1] then expand to match image size
            bg_img = bg_color.view(1, 3, 1, 1).expand(-1, -1, h, w)
            pred_map = (pred_features * mask) + (bg_img * (1 - mask))

        rtn = {'image': pred_map, 'mask': mask, 'foreground': pred_features}
        return rtn