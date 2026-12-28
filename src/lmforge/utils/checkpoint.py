import torch
from pathlib import Path
from lmforge.paths import CHECKPOINTS_PATH
import json
import os

def get_model_run_abs_path(model_rel_path: str):
    model_run_dir = (
            Path(model_rel_path)
            if os.path.isabs(model_rel_path)
            else CHECKPOINTS_PATH / Path(model_rel_path)
        )
    return model_run_dir

def identify_model_files(model_run_dir):

    model_run_dir = get_model_run_abs_path(model_run_dir)

    tokenizer_path = [
        t_path for t_path in model_run_dir.glob("*tokenizer*.json") if t_path.is_file()
    ]
    if not (len(tokenizer_path)):
        raise FileNotFoundError(
            "Tokenizer config couldn't be found in model run directory. Make sure tokenizer file name match the pattern (*tokenizer*.json)"
        )
    tokenizer_path = tokenizer_path[0]
    pretrained_model_path = model_run_dir / "model.pth"
    model_config_path = model_run_dir / "model_config.json"
    return model_run_dir, tokenizer_path, model_config_path, pretrained_model_path

def load_checkpoint(model_skeleton, path, device):
    state_dict = torch.load(path, weights_only=True, map_location=device)
    model_skeleton.load_state_dict(state_dict)
    return model_skeleton


def load_model_config(model_config_dir):
    with open(model_config_dir, mode="r", encoding="utf-8") as f:
        cfg_dict = json.load(f)
    return cfg_dict