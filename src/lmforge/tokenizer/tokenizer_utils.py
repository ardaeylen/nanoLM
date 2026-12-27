from pathlib import Path
import os
from lmforge.paths import TOKENIZER_DATA_PATH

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