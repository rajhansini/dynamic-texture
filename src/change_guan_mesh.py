import trimesh

# Source path for the raw bunny mesh
mesh_path = "/net/projects/ranalab/guanc/vace/sliders/diffusion-sliders/assets/multi_iSeg_meshestotrain/teapot.obj"

# Target path inside your project directory
fixed_mesh_path = "/net/projects/ranalab/rajhansini/multi_iSeg/meshes/meshestotrain/teapot_homogenized.obj"

print(f"Loading mesh from {mesh_path}...")
mesh = trimesh.load(mesh_path, force="mesh")

# Generate UV coordinates if missing or unallocated
if not hasattr(mesh, 'visual') or not hasattr(mesh.visual, 'uv') or mesh.visual.uv is None:
    print("No UV coordinates found. Unwrapping bunny mesh...")
    mesh.visual = trimesh.visual.texture.automap_unwrap(mesh)

mesh.process(validate=True)

print(f"Saving safe triangulated mesh with UVs to: {fixed_mesh_path}")
mesh.export(fixed_mesh_path)
print("Done!")