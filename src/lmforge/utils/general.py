import os
from datetime import datetime
from dataclasses import asdict, is_dataclass
import json

def get_date_time_str():
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    return timestamp_str

def save_experiment_config(cfg, save_dir, config_name):
    if not isinstance(cfg, dict) and not is_dataclass(cfg):
        return
    cfg_dict = cfg if not is_dataclass(cfg) else asdict(cfg)
    cfg_save_file_path = os.path.join(save_dir, config_name)
    with open(cfg_save_file_path, mode="w", encoding="utf-8") as f:
        json.dump(cfg_dict, f, indent=2)


