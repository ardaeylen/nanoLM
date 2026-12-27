import torch
import argparse
from pathlib import Path
from lmforge.tokenizer.regex_tokenizer import RegexTokenizer
from lmforge.utils.general_utils import load_checkpoint, load_model_config, identify_model_files
from lmforge.models.model import define_model_from_config, ModelConfig
import time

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


if __name__ == "__main__":
    args = parse_inference_args()
    torch.manual_seed(42)
    model_run_dir = args.model_run_dir
    device = args.device
    max_generation_tokens = args.max_generation_tokens

    model_abs_path, tokenizer_path, model_config_path, pretrained_model_path = identify_model_files(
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

    input_token_ids = tokenizer.encode("Tom ")
    print(input_token_ids)
    output_token_ids = []
    for gen_tok_idx in model.generate(torch.tensor(input_token_ids).unsqueeze(0).to(device), max_generation_tokens):
        print(tokenizer.decode([gen_tok_idx]), end="", flush=True)
        output_token_ids.append(gen_tok_idx)
        time.sleep(0.08)
    print(output_token_ids)
    prev_infer = {"seed": 42, "input_token_ids": input_token_ids, "output_token_ids":output_token_ids}
    import json
    with open("prev_config.json", "w") as json_file:
        json.dump(prev_infer, json_file)
