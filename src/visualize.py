import os
from PIL import Image

# 1. Setup paths
target_dir = "/net/projects/ranalab/rajhansini/dynamic_texture/images"
mesh_name = "wrapping_penguin"
inference_grid_path = "results/penguin_final_run/renders/inference.png"

# 2. Load the 8-view inference grid
grid_img = Image.open(inference_grid_path).convert("RGB")
w, h = grid_img.size
view_width = w // 8

# 3. Create a tall canvas for 8 rows (Reference on Left, Learned on Right)
# Width = view_width * 2, Height = h * 8
final_stack = Image.new("RGB", (view_width * 2, h * 8))

# 4. Loop through all 8 views and pair them up
for i in range(8):
    # Load the specific Reference View (The "Texture Image")
    ref_path = os.path.join(target_dir, f"{mesh_name}_v{i}.png")
    ref_img = Image.open(ref_path).convert("RGB").resize((view_width, h), Image.Resampling.LANCZOS)
    
    # Extract the corresponding Learned View from the inference grid
    learned_view = grid_img.crop((i * view_width, 0, (i + 1) * view_width, h))
    
    # Paste them side-by-side in the i-th row
    final_stack.paste(ref_img, (0, i * h))             # Left side
    final_stack.paste(learned_view, (view_width, i * h)) # Right side

# 5. Save the 8-row stack
output_name = "EIGHT_VIEW_COMPARISON_STACK.png"
final_stack.save(output_name)
print(f"Success! 8-row comparison saved as: {output_name}")