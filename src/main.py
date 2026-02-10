import pyrallis
import copy
from configs.train_config import TrainConfig
from training.trainer2 import Trainer



@pyrallis.wrap()
def main(cfg: TrainConfig): 
    # If we just want to test an existing model
    if cfg.log.inference:
        Trainer.inference(cfg, model_path=cfg.log.model_path, threshold=cfg.log.inference_threshold)
    else:
        # 1. TRAIN
        trainer = Trainer(cfg)
        trainer.train()
        
        # 2. INFERENCE (Only if we want to)
        # Check if the model actually exists before trying to load it
        model_just_trained = trainer.exp_path / "model.pth"
        if model_just_trained.exists():
            print(f"Training complete. Running inference on: {model_just_trained}")
            Trainer.inference(
                cfg, 
                model_path=str(model_just_trained), 
                threshold=cfg.log.inference_threshold
            )
        else:
            print("Training finished, but no model.pth found to run inference on.")

if __name__ == '__main__':
    main()
