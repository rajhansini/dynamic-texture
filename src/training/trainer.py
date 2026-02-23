import os
import torch
import torchvision
from pathlib import Path
from torchvision import transforms
from tqdm import tqdm
from models.mesh_model import MeshModel
from training.views import ViewsDataset
from typing import Dict, Union, List
from loguru import logger
from torch.utils.data import DataLoader
from utils import bake_surface_features, load_model, save_model, seed_everything
from configs.train_config import TrainConfig
from guidance.csd import CSD
import torch.nn.functional as F

class Trainer:
    def __init__(self, cfg: TrainConfig):
        seed_everything(cfg.optim.seed)

        # Set up config
        self.cfg = cfg
        self.exp_path = Path(self.cfg.log.exp_dir)
        self.exp_path.mkdir(parents=True, exist_ok=True)

        # Save config
        import yaml
        with open(cfg.log.exp_dir + '/config.yml', 'w') as f:
            yaml.dump(cfg, f, default_flow_style=False)

        # Create output paths
        render_path = os.path.join(self.cfg.log.exp_dir, "renders")
        Path(render_path).mkdir(parents=True, exist_ok=True)
        texture_path = os.path.join(self.cfg.log.exp_dir, "textures")
        Path(texture_path).mkdir(parents=True, exist_ok=True)
        mesh_path = os.path.join(self.cfg.log.exp_dir, "meshes")
        Path(mesh_path).mkdir(parents=True, exist_ok=True)

        # Get device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.epoch = 0
        self.init_logger()
        self.mesh_model = self.init_mesh()
        # self.diffusion = self.init_diffusion()

        # # Initialize text embeddings
        # self.preprocess_text()
        # self.text_z, self.text_z_neg = self.calc_text_embeddings(self.cfg.guidance.localization_prompt)
        # self.style_text_z, self.style_text_z_neg = self.calc_text_embeddings(self.cfg.guidance.style_prompt)
        # self.background_text_z, self.background_text_z_neg = self.calc_text_embeddings(self.cfg.guidance.background_prompt)
        # del self.diffusion.pipe.text_encoder # delete text encoder to save memory
        self.target_colors = self.mesh_model.get_ground_truth_colors()
        torch.cuda.empty_cache()

        # Initialize optimizer and dataloader
        self.optim = self.init_optimizer()
        self.dataloaders = self.init_dataloaders()

        # Initialize logging
        self.losses = []
        self.style_losses = []
        self.prob_losses = []
        self.background_losses = []

        # Highlighter colors
        full_colors = [self.cfg.texture.primary_col, self.cfg.texture.secondary_col]
        self.colors = torch.tensor(full_colors).to(self.device)
        # c1, c2 = self.colors[0], self.colors[1]
        # self.c1 = c1.unsqueeze(0).repeat(1, self.mesh_model.texture_resolution, self.mesh_model.texture_resolution, 1).permute(0, 3, 1, 2)
        # self.c2 = c2.unsqueeze(0).repeat(1, self.mesh_model.texture_resolution, self.mesh_model.texture_resolution, 1).permute(0, 3, 1, 2)

        # Initialize visualization
        self.cfg.render.viz_elev = torch.deg2rad(torch.Tensor(self.cfg.render.viz_elev).to(self.device) + self.cfg.render.init_elev)
        self.cfg.render.viz_azim = torch.deg2rad(torch.Tensor(self.cfg.render.viz_azim).to(self.device) + self.cfg.render.init_azim)
        self.cfg.render.viz_radius = torch.Tensor([self.cfg.render.viz_radius]).to(self.device).repeat(self.cfg.render.viz_elev.shape[0])
        self.cfg.render.viz_lights = torch.Tensor(self.cfg.render.viz_lights).to(self.device)

    def init_mesh(self):
        return MeshModel(
            self.cfg,
            render_grid_size=self.cfg.render.render_size,
            texture_resolution=self.cfg.texture.texture_resolution,
            device=self.device,
        ).to(self.device)

    def init_diffusion(self):
        diffusion = CSD()
        if self.cfg.guidance.cascaded:
            self.diffusion_II = CSD(stage=2)
            del self.diffusion_II.pipe.text_encoder
            torch.cuda.empty_cache()

        return diffusion

    def preprocess_text(self):
        if self.cfg.guidance.prefix != "":
            self.cfg.guidance.prefix += " "
        if self.cfg.guidance.localization_prompt is None:
            self.cfg.guidance.localization_prompt = f"a 3d render of a gray {self.cfg.guidance.object_name} with {self.cfg.guidance.prefix}yellow {self.cfg.guidance.edit}"
        if self.cfg.guidance.style_prompt is None:
            if self.cfg.guidance.style == '':
                self.cfg.guidance.style_prompt = f"a 3d render of a gray {self.cfg.guidance.object_name} with {self.cfg.guidance.prefix}{self.cfg.guidance.edit}"    
            else:
                self.cfg.guidance.style_prompt = f"a 3d render of a gray {self.cfg.guidance.object_name} with {self.cfg.guidance.prefix}{self.cfg.guidance.style} {self.cfg.guidance.edit}"
        if self.cfg.guidance.background_prompt is None:
            self.cfg.guidance.background_prompt = f"a 3d render of a {self.cfg.guidance.object_name} with {self.cfg.guidance.prefix}yellow {self.cfg.guidance.edit}"
        logger.info(f"Localization prompt: {self.cfg.guidance.localization_prompt}")
        logger.info(f"Style prompt: {self.cfg.guidance.style_prompt}")
        logger.info(f"Background prompt: {self.cfg.guidance.background_prompt}")

    def calc_text_embeddings(self, text) -> Union[torch.Tensor, List[torch.Tensor]]:
        text_z, text_z_neg = self.diffusion.encode_prompt(text)
        return text_z, text_z_neg

    def init_optimizer(self):
        optim = torch.optim.Adam(self.mesh_model.get_params(), self.cfg.optim.lr)
        return optim

    # TODO: clean this up
    def init_dataloaders(self) -> Dict[str, DataLoader]:
        train_dataloader = ViewsDataset(self.cfg, device=self.device, type='train', size=self.cfg.log.dataloader_size).dataloader()
        val_loader = ViewsDataset(self.cfg, device=self.device, type='val',
                                  size=self.cfg.render.eval_size).dataloader()
        # Will be used for creating the final video
        val_large_loader = ViewsDataset(self.cfg, device=self.device, type='val',
                                        size=self.cfg.render.full_eval_size).dataloader()
        dataloaders = {'train': train_dataloader, 'val': val_loader, 'val_large': val_large_loader}
        return dataloaders

    def init_logger(self):
        logger.remove()  # Remove default logger
        log_format = "<cyan>{time:YYYY-MM-DD HH:mm:ss}</cyan> <level>{message}</level>"
        logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True, format=log_format)
        logger.add(Path(self.exp_path) / 'log.txt', colorize=False, format=log_format)

    
    def update_visualization_textures(self):
        """Bakes the current MLP state into the texture image for rendering previews."""
        # with torch.no_grad():
        #     # 1. Get current MLP predictions for the whole mesh
        #     preds = self.mesh_model(self.mesh_model.surface_points)
        #     pred_rgbs = preds['pred_rgb']
        #     texel_indices = self.mesh_model.texel_indices
            
        #     # 2. Bake the predicted RGB values into a 2D texture map
        #     all_channels = []
        #     for rgb_idx in range(3):
        #         channel = bake_surface_features(
        #             pred_rgbs[:, rgb_idx],
        #             texel_indices,
        #             self.mesh_model.texture_img[0, rgb_idx, :, :].clone().detach(),
        #         )
        #         all_channels.append(channel)
            
        #     # 3. Update the main texture image
        #     self.mesh_model.texture_img = torch.stack(all_channels, dim=0).unsqueeze(0)
            
        #     # 4. Prepare tensors for the renderer (Transposing/Flipping to match UV space)
        #     # This is what the 'Style' render pass uses
        #     self.mesh_model.masked_texture_img = self.mesh_model.texture_img.transpose(2, 3).flip(2)

        #     # 5. Dummy initialization for other render passes to prevent crashes
        #     # Since we aren't doing 'Localization' anymore, we just fill these with defaults
        #     # This makes the 'Localization' render pass show a solid color (using your c1/c2)
        #     # 5. Dummy initialization for other render passes
        #     probs = torch.ones_like(self.mesh_model.texture_img) 
        #     curr_device = probs.device
        #     curr_dtype = probs.dtype
            
        #     # Corrected step 5
        #     self.mesh_model.binary_texture_img = (probs * self.c1.to(device=curr_device, dtype=curr_dtype) + 
        #                                         (1 - probs) * self.c2.to(device=curr_device, dtype=curr_dtype))
        #     self.mesh_model.masked_background_texture_img = self.mesh_model.masked_texture_img
        pass 

    def train(self):
        self.mesh_model.train()
        pbar = tqdm(total=self.cfg.optim.epochs, initial=self.epoch)
        logger.info('Starting optimization')

        while self.epoch < self.cfg.optim.epochs:
            for data in self.dataloaders['train']:
                pbar.update(1)
                self.optim.zero_grad()

                # 1. Sample points for the MLP
                if self.cfg.texture.sample_points:
                    sampled_indices = torch.randint(0, self.mesh_model.surface_points.shape[0], (self.cfg.texture.mlp_batch_size,))
                    network_input = self.mesh_model.surface_points[sampled_indices]
                    targets = self.target_colors[sampled_indices] # Get matching GT colors
                else:
                    network_input = self.mesh_model.surface_points
                    targets = self.target_colors

                # 2. Get MLP predictions
                preds = self.mesh_model(network_input)
                pred_rgbs = preds['pred_rgb']

                # 3. Direct 3D-to-3D MSE Loss
                loss = F.mse_loss(pred_rgbs, targets)

                # 4. Backprop
                loss.backward()
                self.optim.step()

                # 5. Logging (Simplified)
                if self.epoch % self.cfg.log.log_interval == 0:
                    logger.info(f"Epoch: {self.epoch} | Loss: {loss.item():.6f}")

                if self.epoch % self.cfg.log.log_interval_viz == 0:
                    # self.update_visualization_textures() 
                    self.visualize_mesh(self.cfg, self.mesh_model, output_path=self.exp_path, name=f"iter_{self.epoch}")
                    save_model(self.mesh_model, os.path.join(self.exp_path, "model.pth"))

            self.epoch += 1

        logger.info('Finished training')

        # # Export mesh
        # # Visualize mesh and textures
        # self.visualize_mesh(self.cfg, self.mesh_model, output_path=self.exp_path, name=f"final_renders")
        # self.save_renders(self.exp_path, self.mesh_model.masked_texture_img, name=f"textures/final_local_edit_texture.png")
        # self.save_renders(self.exp_path, self.mesh_model.binary_texture_img, name=f"textures/final_localization_texture.png")
        # self.mesh_model.export_mesh(self.exp_path, texture=self.mesh_model.binary_texture_img, file_name="meshes/localization")
        # self.mesh_model.export_mesh(self.exp_path, texture=self.mesh_model.masked_texture_img, file_name="meshes/local_edit")
        # if self.cfg.log.log_all_intermediate_results:
        #     self.mesh_model.export_mesh(self.exp_path, texture=self.mesh_model.masked_background_texture_img, file_name="meshes/background_edit")
        self.visualize_mesh(self.cfg, self.mesh_model, output_path=self.exp_path, name=f"final_renders")

        # 2. Export the final 3D PLY file
        mesh_out_path = os.path.join(self.exp_path, "meshes")
        self.mesh_model.export_ply(mesh_out_path, file_name="final_3d_result")

        logger.info('\tDone!')

    @staticmethod
    def save_renders(dir, rendered_images, name):
        torchvision.utils.save_image(rendered_images, os.path.join(dir, name))

    @staticmethod
    def visualize_mesh(cfg, mesh_model, output_path, name, texture_lighting=False):
        # 1. Get the 3D predictions from the MLP for all vertices
        mesh_model.eval() # Set to eval mode for inference
        with torch.no_grad():
            preds = mesh_model(mesh_model.surface_points)
            pred_rgbs = preds['pred_rgb'] # These are your 3D colors [N, 3]

        # 2. Use the direct vertex renderer
        # This projects the 3D points (with colors) into 2D images based on camera angles
        res = mesh_model.render_vertices(
            cfg.render.viz_elev, 
            cfg.render.viz_azim, 
            cfg.render.viz_radius, 
            pred_rgbs
        )
        
        # 3. res['image'] is already a grid of renders from different angles
        # Save the projected 3D color field
        Trainer.save_renders(output_path, res['image'], name=f"renders/{name}.png")
        mesh_model.train() # Set back to train mode
    # def visualize_mesh(cfg, mesh_model, output_path, name, texture_lighting=False):
    #     render = mesh_model.render(cfg.render.viz_elev, cfg.render.viz_azim, cfg.render.viz_radius, lights=cfg.render.viz_lights, texture_lighting=texture_lighting)
    #     localization_render = render[0]['image']
    #     style_render = render[1]['image']
    #     background_render = render[2]['image']
    #     renders = [localization_render]
    #     if cfg.render.viz_style:
    #         renders.append(style_render)
    #     renders = torch.cat(renders, dim=0)
    #     Trainer.save_renders(output_path, renders, name=f"renders/{name}.png")

    def load_model(self, model_path, strict=True):
        logger.info(f"Loading model from {model_path}")
        self.mesh_model = load_model(self.mesh_model, model_path, strict=strict)

    @staticmethod
    def inference(cfg, output_path=None, model_path=None, threshold=0.5):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Create output paths
        if output_path is None:
            output_path = cfg.log.exp_dir
        render_path = os.path.join(output_path, "renders")
        Path(render_path).mkdir(parents=True, exist_ok=True)
        mesh_path = os.path.join(output_path, "meshes")
        Path(mesh_path).mkdir(parents=True, exist_ok=True)

        # Load pre-trained model
        mesh_model = MeshModel(
            cfg,
            render_grid_size=cfg.render.render_size,
            texture_resolution=cfg.texture.texture_resolution,
            device=device,
        ).to(device)
        if model_path is None:
            model_path = output_path + "/model.pth"
        load_model(mesh_model, model_path, strict=False)
        mesh_model.eval()

        # # Set colors
        # c1 = torch.Tensor([0.8, 1.0, 0.0]).to(device)
        # c2 = torch.Tensor([0.71, 0.71, 0.71]).to(device)
        # c1 = c1.unsqueeze(0).repeat(1, mesh_model.texture_resolution, mesh_model.texture_resolution, 1).permute(0, 3, 1, 2)
        # c2 = c2.unsqueeze(0).repeat(1, mesh_model.texture_resolution, mesh_model.texture_resolution, 1).permute(0, 3, 1, 2)

        # Initialize visualization
        if cfg.render.inference_azim is None:
            cfg.render.viz_elev = torch.deg2rad(torch.Tensor(cfg.render.viz_elev).to(device) + cfg.render.init_elev)
            cfg.render.viz_azim = torch.deg2rad(torch.Tensor(cfg.render.viz_azim).to(device) + cfg.render.init_azim)
            cfg.render.viz_radius = torch.Tensor([cfg.render.viz_radius]).to(device).repeat(cfg.render.viz_elev.shape[0])
            cfg.render.viz_lights = torch.Tensor(cfg.render.inference_viz_lights).to(device)
        else:
            cfg.render.viz_elev = torch.deg2rad(torch.Tensor([cfg.render.inference_elev]).to(device) + cfg.render.init_elev)
            cfg.render.viz_azim = torch.deg2rad(torch.Tensor([cfg.render.inference_azim]).to(device) + cfg.render.init_azim)
            cfg.render.viz_radius = torch.Tensor([cfg.render.viz_radius]).to(device)
            cfg.render.viz_lights = torch.Tensor((1.5, 0., 1., 1., 0., 0., 0., 0., 0.)).to(device)

        # Predict textures with pre-trained model
        with torch.no_grad():
            Trainer.visualize_mesh(cfg, mesh_model, output_path=output_path, name="inference_result")
            
            # 3. Export the 3D-colored vertex mesh
            mesh_out_path = os.path.join(output_path, "meshes")
            os.makedirs(mesh_out_path, exist_ok=True)
            mesh_model.export_ply(mesh_out_path, file_name="inference_3d_result")
            # preds = mesh_model(mesh_model.surface_points)
            # texel_indices = mesh_model.texel_indices

            # # Localization branch
            # pred_probs = preds['pred_prob']
            # # FIX: Slice to 2D for the bake function template
            # mesh_model.texture_prob = bake_surface_features(
            #     pred_probs,
            #     texel_indices,
            #     mesh_model.texture_prob[0, 0, :, :].clone().detach(),
            #     anti_aliasing=cfg.texture.bake_anti_aliasing,
            # ).unsqueeze(0).unsqueeze(0) 
            
            # # Align orientation [2, 3] and flip [2] to match texture_img
            # probs = mesh_model.texture_prob.repeat(1, 3, 1, 1).transpose(2, 3).flip(2)

            # # Texture branch
            # pred_rgbs = preds['pred_rgb']
            # all_channels = []
            # for rgb_idx in range(3):
            #     single_channel = bake_surface_features(
            #         pred_rgbs[:, rgb_idx],
            #         texel_indices,
            #         mesh_model.texture_img[0, rgb_idx, :, :].clone().detach(),
            #         anti_aliasing=cfg.texture.bake_anti_aliasing,
            #     )
            #     all_channels.append(single_channel)
            # mesh_model.texture_img = torch.stack(all_channels, dim=0).unsqueeze(0)
            # texture_img = mesh_model.texture_img.transpose(2, 3).flip(2)

            # # Background texture branch
            # pred_rgbs_bg = preds['pred_rgb_bg']
            # all_channels_bg = [] # Clean list for BG
            # for rgb_idx in range(3):
            #     single_channel = bake_surface_features(
            #         pred_rgbs_bg[:, rgb_idx],
            #         texel_indices,
            #         mesh_model.texture_img[0, rgb_idx, :, :].clone().detach(),
            #         anti_aliasing=cfg.texture.bake_anti_aliasing,
            #     )
            #     all_channels_bg.append(single_channel)
            
            # background_img_tensor = torch.stack(all_channels_bg, dim=0).unsqueeze(0)
            # background_img = background_img_tensor.transpose(2, 3).flip(2)

            # # Perform masks with the predicted localization
            # # FIX: Binary mask prevents "blurry/transparent" object edges
            # mask = (probs > threshold).float()
            
            # mesh_model.binary_texture_img = mask * c1 + (1 - mask) * c2
            # mesh_model.masked_texture_img = mask * texture_img + (1 - mask) * c2
            
            # # FIX: Use texture_img (the object) over background_img (the environment)
            # mesh_model.masked_background_texture_img = mask * texture_img + (1 - mask) * background_img

            # # Save renders
            # Trainer.visualize_mesh(cfg, mesh_model, output_path=output_path, name="inference", texture_lighting=cfg.render.inference_texture_lighting)
            # # Export mesh
            # # Create the directory if it doesn't exist
            # mesh_path = os.path.join(output_path, "meshes")
            # os.makedirs(mesh_path, exist_ok=True)

            # # Export the 3D-colored vertex mesh (The PLY format we added)
            # self.mesh_model.export_ply(mesh_path, file_name="final_3d_painted_mesh")

        logger.info('Finished inference!')
