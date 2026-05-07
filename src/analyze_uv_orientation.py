import numpy as np

def get_concrete_orientation(obj_path):
    verts = []
    uvs = []
    # Store vertex-to-UV mapping from the face definitions
    v_to_uv = {}
    
    with open(obj_path, 'r') as f:
        for line in f:
            if line.startswith('v '): 
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith('vt '): 
                uvs.append([float(x) for x in line.split()[1:3]])
            elif line.startswith('f '):
                # OBJ faces look like: f v1/vt1/vn1 v2/vt2/vn2 v3/vt3/vn3
                parts = line.split()[1:]
                for p in parts:
                    sub_parts = p.split('/')
                    v_idx = int(sub_parts[0]) - 1
                    vt_idx = int(sub_parts[1]) - 1
                    if v_idx not in v_to_uv:
                        v_to_uv[v_idx] = []
                    v_to_uv[v_idx].append(vt_idx)

    verts = np.array(verts)
    uvs = np.array(uvs)
    
    # Sort vertices by Y height (ascending)
    sorted_y_indices = np.argsort(verts[:, 1])
    
    avg_v_top = None
    avg_v_bot = None

    # Search from the absolute top down until we find a vertex with a UV mapping
    for idx in reversed(sorted_y_indices):
        if idx in v_to_uv:
            avg_v_top = np.mean([uvs[u_idx, 1] for u_idx in v_to_uv[idx]])
            top_y = verts[idx, 1]
            break

    # Search from the absolute bottom up until we find a vertex with a UV mapping
    for idx in sorted_y_indices:
        if idx in v_to_uv:
            avg_v_bot = np.mean([uvs[u_idx, 1] for u_idx in v_to_uv[idx]])
            bot_y = verts[idx, 1]
            break

    print("--- CONCRETE ORIENTATION REPORT ---")
    if avg_v_top is not None:
        print(f"HIGHEST MAPPED POINT (Head) Y={top_y:.4f} maps to V={avg_v_top:.4f}")
    if avg_v_bot is not None:
        print(f"LOWEST MAPPED POINT  (Feet) Y={bot_y:.4f} maps to V={avg_v_bot:.4f}")

    print("\n--- INTERPRETATION ---")
    if avg_v_top is not None and avg_v_bot is not None:
        if avg_v_top > avg_v_bot:
            print("ORIENTATION: Standard (OpenGL). V increases with Y.")
        else:
            print("ORIENTATION: Inverted (DirectX). V decreases as Y increases.")
    else:
        print("ERROR: Could not find any UV mappings in the face definitions.")

get_concrete_orientation("/net/projects/ranalab/rajhansini/MV-Adapter-Fresh/outputs/monster_steer_-20_obj_folder/monster_texture_shaded.obj")