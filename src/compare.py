import torch
import torchvision
from PIL import Image

# 1. Load the images
target_path = "/net/projects/ranalab/rajhansini/dynamic_texture/images/wrapping_penguin_v0.png"
result_grid = "results/penguin_final_run/renders/inference.png"

target = Image.open(target_path).convert("RGB")
grid = Image.open(result_grid).convert("RGB")

# 2. Extract just the first view from your 8-view grid
w, h = grid.size
learned = grid.crop((0, 0, w // 8, h))
target = target.resize((w // 8, h))

# 3. Create an Overlay (50% transparency)
overlay = Image.blend(target, learned, alpha=0.5)
overlay.save("CHECK_ALIGNMENT.png")
print("Open CHECK_ALIGNMENT.png. If you see two 'ghost' penguins of different sizes, the scale is the bug.")