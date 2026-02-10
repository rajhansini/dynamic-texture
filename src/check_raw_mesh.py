import os
path = "/net/projects/ranalab/rajhansini/multi_iSeg/meshes/meshestotrain/hammer.obj"
if not os.path.exists(path):
    print("File not found")
else:
    v = sum(1 for line in open(path) if line.startswith('v '))
    vt = sum(1 for line in open(path) if line.startswith('vt '))
    print(f"Vertices (v): {v}")
    print(f"UV coordinates (vt lines): {vt}")
