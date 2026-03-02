import os
import torch
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path

def generate_diff_map(comparison_path, out_path):
    """
    Slices the [GT | Pred] comparison image created by Trainer.visualize_mesh
    and calculates the absolute difference map.
    """
    if not os.path.exists(comparison_path):
        return

    # 1. Load the concatenated image
    comp_img = Image.open(comparison_path).convert('RGB')
    w, h = comp_img.size
    
    # 2. Slice the image
    # Based on your Trainer code: final_output = torch.cat([gt_3d, padding, pred_3d], dim=2)
    # Padding is 10 pixels.
    slice_w = (w - 10) // 2
    gt_img = comp_img.crop((0, 0, slice_w, h))
    pred_img = comp_img.crop((w - slice_w, 0, w, h))

    # 3. Convert to Tensors
    transform = T.ToTensor()
    gt_ts = transform(gt_img)
    pred_ts = transform(pred_img)

    # 4. Calculate Mean Absolute Error (MAE) Map
    diff = torch.abs(gt_ts - pred_ts).mean(dim=0).numpy()
    
    # 5. Plot and Save Heatmap
    plt.figure(figsize=(10, 8))
    plt.imshow(diff, cmap='magma', vmin=0, vmax=0.15) # Magma often shows detail better than Hot
    plt.colorbar(label='Pixel Difference Intensity')
    plt.title(f"Difference Heatmap: {os.path.basename(comparison_path)}")
    plt.axis('off')
    plt.savefig(out_path, bbox_inches='tight', pad_inches=0.1)
    plt.close()

if __name__ == "__main__":
    # PATHS FILLED BASED ON YOUR RUN COMMAND
    EXP_DIR = "/net/projects/ranalab/rajhansini/dynamic_texture/src/outputs/sanity_check/3dcomparison_with_texture"
    RENDER_DIR = os.path.join(EXP_DIR, "renders")
    
    print(f"Scanning for renders in: {RENDER_DIR}")
    
    # Process all comparison files found in the directory
    for file_name in os.listdir(RENDER_DIR):
        if file_name.endswith("_comparison.png"):
            input_path = os.path.join(RENDER_DIR, file_name)
            output_path = os.path.join(RENDER_DIR, file_name.replace("_comparison.png", "_diff_map.png"))
            
            print(f"Processing: {file_name}")
            generate_diff_map(input_path, output_path)

    print("Done. Check the 'renders' folder for *_diff_map.png files.")