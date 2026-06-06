import torch.nn as nn
import torch
from models.positional_encoding import FourierFeatureTransform


class NeuralStyleField(nn.Module):
    def __init__(
        self,
        depth,
        width,
        out_dim,
        input_dim=4,
        positional_encoding=True,
        sigma=12.0,
        clamp="sigmoid",
    ):
        super(NeuralStyleField, self).__init__()
        self.clamp = clamp
        layers = []
        if positional_encoding:
            # Assign sigma (12.0) to XYZ and a lower scale (2.0) to Time
            self.enc_space = FourierFeatureTransform(3, mapping_size=width, scale=sigma)
            self.enc_time = FourierFeatureTransform(1, mapping_size=width//4, scale=2.0)
            space_dim = 3 + (width * 2)
            time_dim = 1 + (width // 4 * 2)
            input_vec_dim = space_dim + time_dim

            # sigma_list = [sigma, sigma, sigma, 2.0] if input_dim == 4 else sigma



            # layers.append(FourierFeatureTransform(input_dim, width, sigma))
            # layers.append(nn.Linear(width * 2 + input_dim, width))
            layers.append(nn.Linear(input_vec_dim, width))
            layers.append(nn.ReLU())
            layers.append(nn.LayerNorm([width]))
        else:
            layers.append(nn.Linear(input_dim, width))
            layers.append(nn.ReLU())
            layers.append(nn.LayerNorm([width]))
        for i in range(depth):
            layers.append(nn.Linear(width, width))
            layers.append(nn.ReLU())
            layers.append(nn.LayerNorm([width]))
        layers.append(nn.Linear(width, out_dim))

        self.mlp = nn.ModuleList(layers)
        print(self.mlp)

    def forward(self, x):
        # 1. Coordinate Setup & Early Fusion
        # We split the [Batch, 4] input into Space [Batch, 3] and Time [Batch, 1]
        xyz = x[:, :3] 
        t = x[:, 3:]

        # 2. Apply separate encodings (High-freq Space, Low-freq Time)
        feat_space = self.enc_space(xyz)
        feat_time = self.enc_time(t)

        # if torch.rand(1).item() < 0.01:
        #     print(f"\n=== [NSF FORWARD DIAGNOSTICS] ===")
        #     print(f"Expected Input Channels for First Linear Layer: {self.mlp[0].with_features if hasattr(self.mlp[0], 'with_features') else self.mlp[0].in_features}")
        #     print(f"Raw Input Shape: {x.shape} | XYZ Min/Max: {xyz.min().item():.3f}/{xyz.max().item():.3f} | Time Min/Max: {t.min().item():.3f}/{t.max().item():.3f}")
        #     print(f"Space Encoded Shape: {feat_space.shape} | Space Encoded Variance: {feat_space.var().item():.6f}")
        #     print(f"Time Encoded Shape: {feat_time.shape} | Time Encoded Variance: {feat_time.var().item():.6f}")
        # # -----------------------------

        # 3. Concatenate (This is the 'Fusion' your pipeline requires)
        input_vec = torch.cat([feat_space, feat_time], dim=-1)
        x = input_vec
        # if torch.rand(1).item() < 0.01:
        #     print(f"Concatenated Vector Shape going to MLP: {x.shape}")

        # 4. Standard MLP Forward Pass
        # Note: We skip the first element of self.mlp if it's the encoder 
        # and just loop through the Linear layers
        # for layer in self.mlp:
        #     x = layer(x)

        linear_layers = [i for i, layer in enumerate(self.mlp) if isinstance(layer, nn.Linear)]
        mid_linear_idx = linear_layers[len(linear_layers) // 2] if len(linear_layers) > 2 else -1
        for idx, layer in enumerate(self.mlp):
            if idx == mid_linear_idx and x.shape[-1] == 256:
                # Project original high-freq encoding down to 256 and add to the latent feature map
                spatial_skip = feat_space[:, 3:259]
                x = x + spatial_skip
        
            x = layer(x)
            # Log after Linear, after ReLU, and after LayerNorm steps to catch where variance dies
            # if torch.rand(1).item() < 0.01:
            #     print(f"  -> Layer {idx} ({layer.__class__.__name__}) Output Shape: {x.shape} | Var: {x.var().item():.6f} | Min/Max: {x.min().item():.3f}/{x.max().item():.3f}")

        # if torch.rand(1).item() < 0.01:
        #     print(f"=================================\n")
        if self.clamp == "sigmoid":
            x = torch.sigmoid(x)
        elif self.clamp == "clamp":
            x = torch.clamp(x, 0, 1)
        elif self.clamp == "tanh":
            x = torch.tanh(x) * 0.5 + 0.5
        return x
