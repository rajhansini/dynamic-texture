import matplotlib.pyplot as plt
import re
import os

def plot_loss_final(log_file, save_path):
    data_dict = {}
    pattern = re.compile(r"Step:\s+(\d+).*Loss:\s+([\d\.]+)")

    if not os.path.exists(log_file):
        print(f"File not found: {log_file}")
        return

    with open(log_file, 'r') as f:
        for line in f:
            match = pattern.search(line)
            if match:
                step = int(match.group(1))
                loss = float(match.group(2))
                # FILTER: Ignore impossible losses (spikes) that ruin the log scale
                if loss > 1e-5: 
                    data_dict[step] = loss

    if not data_dict:
        print("No valid loss data found.")
        return

    sorted_steps = sorted(data_dict.keys())
    sorted_losses = [data_dict[s] for s in sorted_steps]

    plt.figure(figsize=(12, 6))
    plt.plot(sorted_steps, sorted_losses, color='#2ca02c', linewidth=1.5, label='Filtered Training Loss')
    
    plt.yscale('log')
    plt.grid(True, which="both", ls="-", alpha=0.2)
    plt.xlabel('Global Step')
    plt.ylabel('MSE Loss (Log Scale)')
    plt.title('Sword Run: Cleaned & Filtered Convergence')
    plt.legend()
    
    # Save to a NEW filename to avoid cache issues
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"\nSUCCESS: New plot saved to {save_path}")

if __name__ == "__main__":
    BASE = "/net/projects/ranalab/rajhansini/dynamic_texture/src/outputs/sanity_check/3dcomparison_with_texture"
    plot_loss_final(os.path.join(BASE, "log.txt"), os.path.join(BASE, "loss_fixed.png"))