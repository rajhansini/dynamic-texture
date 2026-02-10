mesh_path = "/net/projects/ranalab/rajhansini/multi_iSeg/meshes/meshestotrain/chair_1.obj"

v_count = 0
f_indices = []

with open(mesh_path, 'r') as f:
    for line in f:
        if line.startswith('v '):
            v_count += 1
        elif line.startswith('f '):
            # OBJ faces can be 'v', 'v/vt', or 'v/vt/vn'
            parts = line.split()[1:]
            for p in parts:
                v_idx = int(p.split('/')[0])
                f_indices.append(v_idx)

max_idx = max(f_indices)
min_idx = min(f_indices)

print(f"--- Mesh Analysis ---")
print(f"Total 'v' lines (Vertices): {v_count}")
print(f"Highest vertex index found in faces: {max_idx}")
print(f"Lowest vertex index found in faces: {min_idx}")

if max_idx > v_count:
    print(f"\n[!] CRASH DETECTED: Your face indices go up to {max_idx}, but you only have {v_count} vertices.")
    print(f"This is a 1-based vs 0-based indexing error.")
else:
    print("\nIndices look okay for a standard OBJ.")