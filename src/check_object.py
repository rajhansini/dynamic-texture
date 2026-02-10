import torch
import pytorch3d
from pytorch3d.io import load_objs_as_meshes
from pytorch3d.renderer import TexturesUV

def check_mesh(obj_path):
    print(f"--- Checking Mesh: {obj_path} ---")
    
    try:
        # Load the mesh
        mesh = load_objs_as_meshes([obj_path])
        
        # 1. Check Vertices
        verts = mesh.verts_packed()
        print(f"[1] Vertices: {verts.shape[0]} found.")
        
        # 2. Check Faces
        faces = mesh.faces_packed()
        print(f"[2] Faces: {faces.shape[0]} found.")

        # 3. Check UV Coordinates (The most common cause of your error)
        # PyTorch3D loads UVs into the textures attribute
        if mesh.textures is not None and isinstance(mesh.textures, TexturesUV):
            uvs = mesh.textures.verts_uvs_packed()
            print(f"[3] UV Coordinates: {uvs.shape[0]} found. (SUCCESS)")
            
            # Check if UV indices match up correctly
            uv_faces = mesh.textures.faces_uvs_packed()
            if uv_faces.max() >= uvs.shape[0]:
                print(f"    CRITICAL: UV face index {uv_faces.max()} is out of bounds for UV list size {uvs.shape[0]}!")
        else:
            print(f"[3] UV Coordinates: NONE FOUND. (FAILURE)")
            print("    Reason: Your OBJ file doesn't have 'vt' lines or is not unwrapped.")

    except Exception as e:
        print(f"ERROR loading mesh: {e}")

if __name__ == "__main__":
    # Replace this with your actual mesh path
    MESH_PATH = "/net/projects/ranalab/rajhansini/multi_iSeg/meshes/meshestotrain/hammer.obj"
    check_mesh(MESH_PATH)