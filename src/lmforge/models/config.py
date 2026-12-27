from dataclasses import dataclass
@dataclass
class ModelConfig:
    vocab_size: int
    eot_id: int 
    model_type: str = "swatransformer"
    positional_encoding: str = "rope"
    num_heads: int = 16
    hidden_dim: int = 512
    max_context_len: int = 128
    num_blocks: int = 4
    window_size: int = 32



