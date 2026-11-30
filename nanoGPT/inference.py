import torch
import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Tokenizer")
)
import argparse
from pathlib import Path
from RegexTokenizer import RegexTokenizer
from utils import load_checkpoint, load_model_config
from model import define_model_from_config, ModelConfig


def parse_inference_args():
    parser = argparse.ArgumentParser(description="Inference argument parser.")
    parser.add_argument(
        "--model-run-dir",
        type=str,
        required=True,
        help="Path of the pre-trained model and tokenizer.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="mps",
        choices=["cpu", "mps", "cuda"],
        help="Device to run inference on.",
    )
    parser.add_argument(
        "--max-generation-tokens",
        type=int,
        default=1000,
        help="Number of tokens that user wants to generate.",
    )
    return parser.parse_args()


def identify_model_files(model_run_dir):
    script_path = Path(os.path.dirname(os.path.abspath(__file__)))
    project_folder_path = script_path.parent
    model_run_dir = (
        Path(model_run_dir)
        if os.path.isabs(model_run_dir)
        else project_folder_path / Path(model_run_dir)
    )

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
    return tokenizer_path, model_config_path, pretrained_model_path


if __name__ == "__main__":
    args = parse_inference_args()
    model_run_dir = args.model_run_dir
    device = args.device
    max_generation_tokens = args.max_generation_tokens

    tokenizer_path, model_config_path, pretrained_model_path = identify_model_files(
        model_run_dir
    )
    tokenizer = RegexTokenizer.load(tokenizer_path)
    tokenizer_eot_token = tokenizer.special_tokens["<|endoftext|>"]

    model_config_dict = load_model_config(model_config_path)
    model_config = ModelConfig(**model_config_dict)
    assert (
        model_config.eot_id == tokenizer_eot_token
        and model_config.vocab_size == tokenizer.vocab_size
    ), f"Model and Tokenizer mismatch on whether eot_ids or vocab sizes. eot_ids\n Model: {model_config.eot_id}, Tokenizer: {tokenizer_eot_token}\n Vocab Sizes\n Model:{model_config.vocab_size}: Tokenizer: {tokenizer.vocab_size}"

    model = define_model_from_config(model_config)
    model = model.to(device)
    model = load_checkpoint(model, pretrained_model_path, device)
    model_num_parameters = sum(p.numel() for p in model.parameters())
    print(f"Model parameter size: {model_num_parameters}")

    model.eval()

    print(
        tokenizer.decode(
            model.generate(
                torch.tensor([tokenizer_eot_token]).unsqueeze(0).to(device),
                max_generation_tokens,
            )[0].tolist()
        )
    )
