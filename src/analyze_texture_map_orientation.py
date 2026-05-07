import torch
import torchvision
from PIL import Image
import numpy as np

def check_tensor_orientation():
    # 1. Create a 100x100 image: Top half RED, Bottom half BLUE
    # [R, G, B]
    data = np.zeros((100, 100, 3), dtype=np.uint8)
    data[:50, :, 0] = 255  # Top is Red
    data[50:, :, 2] = 255  # Bottom is Blue
    Image.fromarray(data).save("orientation_test.png")

    # 2. Load it exactly like your snippet
    gt_tex = torchvision.io.read_image("orientation_test.png").float() / 255.0
    
    # 3. Inspect the Tensor
    top_pixel = gt_tex[:, 0, 0]    # Row 0
    bot_pixel = gt_tex[:, -1, 0]   # Last Row
    
    print("--- TENSOR ORIENTATION EVIDENCE ---")
    print(f"Row 0 (First Row in memory)  : {top_pixel.tolist()} (Expected Red: [1,0,0])")
    print(f"Row 99 (Last Row in memory) : {bot_pixel.tolist()} (Expected Blue: [0,0,1])")
    
    if top_pixel[0] > 0.5:
        print("\nCONCLUSION: Row 0 is the TOP of your image file.")
        print("ORIENTATION: Image is stored Top-to-Bottom in the tensor.")

check_tensor_orientation()