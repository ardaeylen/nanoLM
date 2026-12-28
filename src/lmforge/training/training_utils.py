from dataclasses import dataclass
from torch import save
from lmforge.paths import CHECKPOINTS_PATH
from lmforge.utils.general import get_date_time_str
from lmforge.tokenizer.tokenizer_utils import prepare_tokenizer_path
from pathlib import Path
import os
from shutil import copy2 

@dataclass
class TrainConfig:
    max_context_len: int = 128
    epochs: int = 5000
    batch_size: int = 64
    seed: int = 42
    device: str = "mps"
    learning_rate: float = 1e-3
    eval_freq: int = 100
    eval_iter_per_split: int = 16

def create_model_checkpoint_path(model_type: str, tokenizer_cfg_file: str, pre_tok_data_path: str):
    model_run_dir = Path(os.path.join(CHECKPOINTS_PATH, model_type, get_date_time_str(),))
    if not os.path.exists(model_run_dir):
        os.makedirs(model_run_dir, exist_ok=True)
    tokenizer_cfg_path = prepare_tokenizer_path(tokenizer_cfg_file)
    assert os.path.isfile(tokenizer_cfg_path)
    # Get the tokenizer to the special experiment folder in order to bring everything special for training.
    runs_tok_path = os.path.join(model_run_dir, os.path.basename(tokenizer_cfg_path))
    copy2(tokenizer_cfg_path, runs_tok_path)
    tokenizer_path = runs_tok_path
    pre_tok_data_path = prepare_tokenizer_path(pre_tok_data_path)
    return model_run_dir, tokenizer_path, pre_tok_data_path

def save_checkpoint(model, path, name):
    save(model.state_dict(), os.path.join(path, name))