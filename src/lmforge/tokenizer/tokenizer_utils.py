from pathlib import Path
import os
from lmforge.paths import TOKENIZER_DATA_PATH
from lmforge.utils.general import get_date_time_str
def prepare_tokenizer_path(tokenizer_cfg_path: str):
    tokenizer_cfg_path = (
            Path(tokenizer_cfg_path)
            if os.path.isabs(tokenizer_cfg_path)
            else TOKENIZER_DATA_PATH / Path(tokenizer_cfg_path)
        )
    
    return tokenizer_cfg_path

def define_pretok_data_name(data_path: str):
    path = Path(data_path)
    stem = path.stem
    return f"{stem}.bin"

def safe_tokenizer_path(tokenizer_cfg_path: str, overwrite: bool = False):
    cfg_path = Path(tokenizer_cfg_path)
    if Path.exists(cfg_path) and not overwrite:
        cfg_path = cfg_path.with_stem(f"{cfg_path.stem}_{get_date_time_str()}")
        print(f"Tokenizer config saved to {cfg_path}")
    return cfg_path