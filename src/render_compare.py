import trimesh
import numpy as np
from PIL import Image
import os

def check_alignment(glb_path, obj_path):
    # 1. Load the original GLB (Scene)
    original_scene = trimesh.load(glb_path)
    
    # 2. Load your converted OBJ
    # Note: trimesh needs the .mtl and .png in the same folder as the .obj
    converted_mesh = trimesh.load(obj_path, process=False)

    print(f"--- Data Check ---")
    # Check UV existence
    if hasattr(converted_mesh.visual, 'uv'):
        print(f"OBJ UVs found: {converted_mesh.visual.uv.shape}")
        print(f"UV Range: Min {converted_mesh.visual.uv.min(axis=0)}, Max {converted_mesh.visual.uv.max(axis=0)}")
    else:
        print("❌ Error: OBJ has no UV coordinates. Check your exporter.")

    # 3. Visual Verification (Headless Save)
    # This creates a PNG render of both so you can eyeball them
    try:
        # Render the original GLB
        img_original = original_scene.save_image(resolution=[512, 512])
        with open("verify_original_glb.png", "wb") as f:
            f.write(img_original)
            
        # Render the converted OBJ
        img_converted = converted_mesh.show(viewer='gl', return_image=True) # Needs pyglet/xvfb
        with open("verify_converted_obj.png", "wb") as f:
            f.write(img_converted)
            
        print("✅ Renders saved to 'verify_original_glb.png' and 'verify_converted_obj.png'")
        print("Compare them: if the texture is inverted vertically on the OBJ, you have a UV flip.")
    except Exception as e:
        print(f"Skipping render check (likely no display/Xvfb): {e}")

if __name__ == "__main__":
    GLB_FILE = "outputs/sword_test_run/sword_green_shaded.glb"
    OBJ_FILE = "outputs/sword_test_run/conversiontoobj/sword_green_shaded.obj"
    check_alignment(GLB_FILE, OBJ_FILE)