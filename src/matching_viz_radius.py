import trimesh
import numpy as np

mesh = trimesh.load("/net/projects/ranalab/guanc/vace/sliders/diffusion-sliders/outputs/cow_spot_size_runs/mesh_norm.obj", force="mesh")
# This mimics the GT script's depth axis alignment logic for the cow (world frame, long axis = axis 2)
ranges = mesh.vertices.max(axis=0) - mesh.vertices.min(axis=0)
depth_axis = int(np.argsort(ranges.astype(np.float64))[2]) # "long"
uv_axes = [i for i in range(3) if i != depth_axis]

# Calculate the exact 2D span used by matplotlib
uv_coords = mesh.vertices[:, uv_axes]
xmin, ymin = uv_coords.min(axis=0)
xmax, ymax = uv_coords.max(axis=0)
span = max(xmax - xmin, ymax - ymin)
print(f"EXACT GT COW SPAN: {span}")