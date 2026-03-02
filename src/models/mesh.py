import kaolin as kal
import torch
import copy

class Mesh:
    def __init__(self, obj_path, device):
        self.device = device
        
        # Change 1: Added .glb to the check
        if obj_path.endswith(".obj"):
            try:
                mesh = kal.io.obj.import_mesh(obj_path, with_normals=True, with_materials=True)
            except:
                mesh = kal.io.obj.import_mesh(obj_path, with_normals=True, with_materials=False)
        elif obj_path.endswith(".off"):
            mesh = kal.io.off.import_mesh(obj_path)
        elif obj_path.endswith(".glb") or obj_path.endswith(".gltf"):
            import trimesh
            import numpy as np
            scene = trimesh.load(obj_path)
            t_mesh = scene.dump(concatenate=True) if isinstance(scene, trimesh.Scene) else scene

            # Grab RGB for every single vertex (This is your 3D Ground Truth)
            # to_color() ensures we get colors regardless of how the GLB stores them
            v_colors = t_mesh.visual.to_color().vertex_colors[:, :3] # Take RGB, ignore Alpha
            v_colors_tensor = torch.from_numpy(v_colors).float() / 255.0

            class KaolinLikeMesh:
                def __init__(self, m, colors):
                    self.vertices = torch.from_numpy(m.vertices).float()
                    self.faces = torch.from_numpy(m.faces).long()
                    self.normals = torch.from_numpy(m.vertex_normals).float()
                    self.uvs = None           # Not needed for 3D-to-3D
                    self.face_uvs_idx = None  # Not needed for 3D-to-3D
                    self.vertex_colors = colors # The direct 3D color targets
            
            mesh = KaolinLikeMesh(t_mesh, v_colors_tensor)
        else:
            raise ValueError(f"{obj_path} extension not implemented in mesh reader.")

        # This part remains identical to your original code
        self.vertices = mesh.vertices.to(device)
        self.faces = mesh.faces.to(device)
        self.ft = mesh.face_uvs_idx.to(device) if mesh.face_uvs_idx is not None else None
        self.vt = mesh.uvs.to(device) if mesh.uvs is not None else None
        # NEW: Save the actual image data for supervision
        if hasattr(mesh, 'materials') and mesh.materials and 'map_Kd' in mesh.materials[0]:
            tex = mesh.materials[0]['map_Kd'].to(device).float()
            # Normalize to [0, 1] if it's currently 0-255
            if tex.max() > 1.0: tex /= 255.0
            # Rearrange [H, W, 3] -> [3, H, W]
            if tex.ndim == 3 and tex.shape[-1] == 3:
                tex = tex.permute(2, 0, 1)
            self.texture_map = tex
        else:
            self.texture_map = None
        self.normals = mesh.normals.to(device) if mesh.normals is not None else None
        v_col = getattr(mesh, 'vertex_colors', None)
        self.vertex_colors = v_col.to(device) if v_col is not None else None

    
    
    def sample_texture(self, uv_coords, texture_img): # Add texture_img here
        # Force uv_coords to be 2D [N, 2]
        if uv_coords.ndim == 1:
            uv_coords = uv_coords.unsqueeze(0)

        uvs_flipped = uv_coords.clone()
        uvs_flipped[:, 1] = 1.0 - uvs_flipped[:, 1] 
        
        # Grid sample expects [-1, 1]
        grid = uvs_flipped.view(1, 1, -1, 2) * 2.0 - 1.0
        
        samples = torch.nn.functional.grid_sample(
            texture_img, # Use the high-res image passed from MeshModel
            grid, 
            mode='bilinear', 
            padding_mode='border',
            align_corners=True
        )
        
        return samples.view(3, -1).t()
    def standardize_mesh(self,inplace=False):
        mesh = self if inplace else copy.deepcopy(self)

        verts = mesh.vertices
        center = verts.mean(dim=0)
        verts -= center
        scale = torch.std(torch.norm(verts, p=2, dim=1))
        verts /= scale
        mesh.vertices = verts
        return mesh

    def normalize_mesh(self,inplace=False, target_scale=1, dy=0):
        mesh = self if inplace else copy.deepcopy(self)

        verts = mesh.vertices
        center = verts.mean(dim=0)
        verts -= center
        scale = torch.max(torch.norm(verts, p=2, dim=1))
        verts /= scale
        verts *= target_scale
        verts[:, 1] += dy
        mesh.vertices = verts
        return mesh
