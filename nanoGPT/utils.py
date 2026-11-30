import torch
import os
from datetime import datetime
from dataclasses import dataclass, asdict
import json
def get_date_time_str():
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    return timestamp_str

def save_checkpoint(model, path):
    torch.save(model.state_dict(), path)

def load_checkpoint(model_skeleton, path, device):
    state_dict = torch.load(path, weights_only=True, map_location=device)
    model_skeleton.load_state_dict(state_dict)
    return model_skeleton

def save_experiment_config(cfg, save_dir, config_name):
    cfg_dict = asdict(cfg)
    cfg_save_file_path = os.path.join(save_dir, config_name)
    with open(cfg_save_file_path, mode="w", encoding= "utf-8") as f:
        json.dump(cfg_dict, f, indent = 2)

def load_model_config(model_config_dir):
    with open(model_config_dir, mode="r", encoding= "utf-8") as f:
        cfg_dict = json.load(f)
    return cfg_dict
        
@dataclass
class TrainConfig:
    max_context_len: int = 128
    epochs: int = 5000
    batch_size: int = 64
    seed: int = 42
    device: str = "mps"
    learning_rate: float = 1e-3
    eval_freq: int = 100
    eval_iter_per_split: int= 16