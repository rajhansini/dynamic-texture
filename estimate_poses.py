import os
import json

def get_single_image_pose(file_path, output_json="poses.json"):
    # Ensure the file exists
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found.")
        return

    # Extract filename and set it as the 0,0 anchor
    filename = os.path.basename(file_path)
    
    pose_results = {
        filename: {
            "elev": 0.0, 
            "azim": 0.0, 
            "radius": 4.0
        }
    }

    # Save to JSON
    with open(output_json, 'w') as f:
        json.dump(pose_results, f, indent=4)
    
    print(f"--- SUCCESS ---")
    print(f"Mapped {filename} to Azim: 0.0, Elev: 0.0")
    print(f"JSON saved to: {os.path.abspath(output_json)}")

if __name__ == "__main__":
    # Your exact file path
    path = "/net/projects/ranalab/rajhansini/multi_iSeg/images/chair.png"
    get_single_image_pose(path)