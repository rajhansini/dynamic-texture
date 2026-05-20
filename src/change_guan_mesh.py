import trimesh

# Source path
mesh_path = "/net/projects/ranalab/guanc/vace/sliders/diffusion-sliders/assets/multi_iSeg_meshestotrain/teapot.obj"

# Output safe path inside your own project directory
fixed_mesh_path = "/net/projects/ranalab/rajhansini/multi_iSeg/meshes/meshestotrain/teapot_homogenized.obj"

print(f"Loading mesh from {mesh_path}...")
mesh = trimesh.load(mesh_path, force='mesh')

mesh.process(validate=True)

print(f"Saving safe triangulated mesh to: {fixed_mesh_path}")
mesh.export(fixed_mesh_path)
print("Done! Use the updated path in your main.py training command.")