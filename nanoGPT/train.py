import torch
from model import define_model_from_config, ModelConfig
from tqdm import tqdm
import sys
import os
import numpy as np
import argparse
from utils import save_checkpoint, get_date_time_str, TrainConfig, save_experiment_config
from shutil import copy2 
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Tokenizer")
)

from RegexTokenizer import RegexTokenizer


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
        help="Path of tokenizer config relative to project folder or absolute path.",
    )
    parser.add_argument(
        "--pre-tok-data-name",
        default="tinystories_8k.bin",
        type=str,
        help="Name of the pre-tokenized data (.bin) that is stored as numpy array.",
    )
    args = parser.parse_args()

    return args


def get_batch(split, train_set, validation_set, context_length, batch_size):
    data = train_set if split == "train" else validation_set
    starting_idxes_batch = torch.randint(len(data) - context_length, (batch_size,))
    x = torch.stack(
        [
            torch.tensor(
                data[starting_idx : starting_idx + context_length], dtype=torch.long
            )
            for starting_idx in starting_idxes_batch
        ]
    )
    y = torch.stack(
        [
            torch.tensor(
                data[starting_idx + 1 : starting_idx + context_length + 1],
                dtype=torch.long,
            )
            for starting_idx in starting_idxes_batch
        ]
    )
    return x, y


def train(model, train_set, validation_set, config, model_saving_path):
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    min_valid_loss = float("inf")
    for epoch in tqdm(range(config.epochs)):

        if epoch % config.eval_freq == 0:
            losses = evaluate_both_sets(
                model,
                train_set,
                validation_set,
                config
            )
            print(f"Train loss {losses['train']} Test loss: {losses['test']}")
            if losses["test"] < min_valid_loss:
                save_checkpoint(model, model_saving_path)
                min_valid_loss = losses["test"]
        x, y = get_batch(
            "train", train_set, validation_set, config.max_context_len, config.batch_size
        )
        x = x.to(config.device)
        y = y.to(config.device)

        _, loss, _ = model(x, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate_both_sets(
    model,
    train_set,
    validation_set,
    config
):
    out = {}
    model.eval()
    for split in ["train", "test"]:
        losses = torch.zeros(config.eval_iter_per_split)
        for iter in range(config.eval_iter_per_split):
            x, y = get_batch(
                split, train_set, validation_set, config.max_context_len, config.batch_size
            )
            x = x.to(config.device)
            y = y.to(config.device)
            _, loss, _ = model(x, y)
            losses[iter] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


if __name__ == "__main__":
    args = parse_training_arguments()
    torch.manual_seed(args.seed)


    script_path = os.path.dirname(os.path.abspath(__file__))
    project_folder_path = os.path.dirname(script_path)
    run_dir = os.path.join(project_folder_path, "checkpoints", args.model_type, get_date_time_str(),)
    if not os.path.exists(run_dir):
        os.makedirs(run_dir, exist_ok=True)
    model_saving_path = os.path.join(
        run_dir,  "model.pth"
    )

    tokenizer_path = os.path.join(project_folder_path, args.tokenizer_config_path) if not os.path.isabs(args.tokenizer_config_path) else args.tokenizer_config_path
    
    assert os.path.isfile(tokenizer_path)
    # Get the tokenizer to the special experiment folder in order to bring everything special for training.
    runs_tok_path = os.path.join(run_dir, os.path.basename(tokenizer_path))
    copy2(tokenizer_path, runs_tok_path)
    tokenizer_path = runs_tok_path
    
    tokenizer = RegexTokenizer.load(tokenizer_path)
    vocab_size = tokenizer.vocab_size
    tokenizer_eot_token = tokenizer.special_tokens["<|endoftext|>"]
    data = np.memmap(
        os.path.join(project_folder_path, "data", args.pre_tok_data_name),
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
    save_experiment_config(cfg, run_dir, "model_config.json")
    save_experiment_config(train_cfg, run_dir, "train_config.json")

    loss = train(model, train_set, validation_set, train_cfg, model_saving_path)

    model.eval()
    print(
        tokenizer.decode(
            model.generate(
                torch.tensor([tokenizer_eot_token]).unsqueeze(0).to(args.device),
                1000,
            )[0].tolist()
        )
    )
