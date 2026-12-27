from pathlib import Path

BASE_PROJECT_PATH = Path(__file__).resolve().parent.parent.parent
CHECKPOINTS_PATH = BASE_PROJECT_PATH / "checkpoints"
DATA_PATH = BASE_PROJECT_PATH / "data" 
TOKENIZER_DATA_PATH = DATA_PATH / "tokenizer"