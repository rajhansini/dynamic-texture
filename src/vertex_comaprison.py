import trimesh

def check():
    # Paths based on your terminal output
    # GLB is one level up, OBJ is in the current folder
    glb_path = "/net/projects/ranalab/rajhansini/MV-Adapter-Fresh/outputs/sword_test_run/sword_green_shaded.glb"
    obj_path = "/net/projects/ranalab/rajhansini/MV-Adapter-Fresh/outputs/sword_test_run/conversiontoobj/sword_green_shaded.obj"

    try:
        glb = trimesh.load(glb_path, force='mesh', process=False)
        obj = trimesh.load(obj_path, force='mesh', process=False)

        print("-" * 30)
        print(f"GLB Vertices: {len(glb.vertices)}")
        print(f"OBJ Vertices: {len(obj.vertices)}")
        print("-" * 30)
        print(f"GLB Faces:    {len(glb.faces)}")
        print(f"OBJ Faces:    {len(obj.faces)}")
        print("-" * 30)

        if len(glb.vertices) == len(obj.vertices) and len(glb.faces) == len(obj.faces):
            print("RESULT: EXACT GEOMETRY MATCH")
        else:
            print("RESULT: GEOMETRY CHANGED")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    check()