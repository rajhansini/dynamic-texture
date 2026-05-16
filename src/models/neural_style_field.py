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

        # 3. Concatenate (This is the 'Fusion' your pipeline requires)
        x = torch.cat([feat_space, feat_time], dim=-1)

        # 4. Standard MLP Forward Pass
        # Note: We skip the first element of self.mlp if it's the encoder 
        # and just loop through the Linear layers
        for layer in self.mlp:
            x = layer(x)
        if self.clamp == "sigmoid":
            x = torch.sigmoid(x)
        elif self.clamp == "clamp":
            x = torch.clamp(x, 0, 1)
        elif self.clamp == "tanh":
            x = torch.tanh(x) * 0.5 + 0.5
        return x
