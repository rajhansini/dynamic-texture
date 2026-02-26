import trimesh
mesh_path = "/net/projects/ranalab/rajhansini/MV-Adapter-Fresh/outputs/sanity_check/conversiontoobj/demo_test_shaded.obj"
m = trimesh.load(mesh_path, process=False)

# Look at the geometry object directly
mesh = m.geometry[list(m.geometry.keys())[0]] if hasattr(m, 'geometry') else m

print(f"Points (v): {len(mesh.vertices)}")
print(f"UVs (vt):    {len(mesh.visual.uv) if hasattr(mesh.visual, 'uv') else 'NONE'}")