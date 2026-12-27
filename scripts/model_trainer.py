import torch
from lmforge.models.model import define_model_from_config, ModelConfig
import numpy as np
import argparse
from lmforge.utils.general_utils import save_experiment_config
from lmforge.tokenizer.regex_tokenizer import RegexTokenizer
from lmforge.training.training_utils import TrainConfig, create_model_checkpoint_path
from lmforge.training.train import train

def parse_training_arguments():
    parser = argparse.ArgumentParser(
        description="Model and training configuration argument parser."
    )
    parser.add_argument(
        "--num-blocks", default=4, type=int, help="Number of attention blocks"
    )
    parser.add_argument(
        "--hidden-dim", type=int, default=512, help="Model hidden vector dimension."
    )
    parser.add_argument(
        "--num-heads", type=int, default=16, help="Number of attention heads per layer."
    )
    parser.add_argument(
        "--epochs", type=int, default=5000, help="Gradient Descent iteration number."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Randomness."
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3, help="Learning rate."
    )
    parser.add_argument(
        "--eval-freq", type=int, default=100, help="Frequency of model evaluation per --eval-freq of gradient updates."
    )
    parser.add_argument(
        "--eval-iter-per-split", type=int, default=16, help="Number of batch evaluation iterations for both sets."
    )
    parser.add_argument(
        "--max-context-len",
        type=int,
        default=128,
        help="Maximum number of tokens that can be processed in a pass.",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="causaltransformer",
        help="Type of the transformer model.",
        choices=["swatransformer", "causaltransformer"],
    )
    parser.add_argument(
        "--positional-encoding",
        type=str,
        default="rope",
        help="Type of the positional encoding that will be applied to tokens.",
        choices=["rope", "absolute"],
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.99,
        help="Ratio of the data that will be used for training (0-1).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="mps",
        help="Device type training happens on.",
        choices=["cuda", "cpu", "mps"],
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size of mini-batch gradient descent.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=32,
        help="Window size of Sliding Window Attention.",
    )
    parser.add_argument(
        "--tokenizer-config-path",
        type=str,
        default="tokenizer_8k.json",
        help="Path of tokenizer config relative to data/tokenizer/ folder or absolute path.",
    )
    parser.add_argument(
        "--pre-tok-data-name",
        default="tinystories_8k.bin",
        type=str,
        help="Name of the pre-tokenized data (.bin) that is stored as numpy array.",
    )
    args = parser.parse_args()

    return args


if __name__ == "__main__":
    args = parse_training_arguments()
    torch.manual_seed(args.seed)

    model_run_dir, tokenizer_cfg_path, pre_tok_data_path = create_model_checkpoint_path(args.model_type, args.tokenizer_config_path, args.pre_tok_data_name)
   
    
    tokenizer = RegexTokenizer.load(tokenizer_cfg_path)
    vocab_size = tokenizer.vocab_size
    tokenizer_eot_token = tokenizer.special_tokens["<|endoftext|>"]
    data = np.memmap(
       pre_tok_data_path,
        dtype=np.uint16,
        mode="r",
    )
    length_data = len(data)
    train_ratio = args.train_ratio

    train_set = data[: int(train_ratio * length_data)]
    validation_set = data[int(train_ratio * length_data) :]

    cfg = ModelConfig(
        model_type=args.model_type,
        positional_encoding=args.positional_encoding,
        num_heads=args.num_heads,
        vocab_size=vocab_size,
        eot_id=tokenizer_eot_token,
        hidden_dim=args.hidden_dim,
        max_context_len=args.max_context_len,
        num_blocks=args.num_blocks,
        window_size=args.window_size,
    )
    model = define_model_from_config(cfg).to(args.device)
    train_cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
        learning_rate=args.lr,
        eval_freq=args.eval_freq,
        max_context_len=cfg.max_context_len,
        eval_iter_per_split = args.eval_iter_per_split
    )

    # Save configurations belong to model and training environment to the corresponding experiment directory.
    save_experiment_config(cfg, model_run_dir, "model_config.json")
    save_experiment_config(train_cfg, model_run_dir, "train_config.json")

    loss = train(model, train_set, validation_set, train_cfg, model_run_dir)

    model.eval()
    for gen_tok_idx in model.generate(torch.tensor([tokenizer_eot_token]).unsqueeze(0).to(args.device), 1000):
        print(tokenizer.decode([gen_tok_idx]), end="", flush=True)
