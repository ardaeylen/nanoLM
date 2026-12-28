import torch
import argparse
from pathlib import Path
from lmforge.tokenizer.regex_tokenizer import RegexTokenizer
from lmforge.utils.general import save_experiment_config
from lmforge.utils.hardware import get_hardware_config
from lmforge.utils.checkpoint import load_checkpoint, load_model_config, identify_model_files
from lmforge.models.config import ModelConfig
from lmforge.models.model import define_model_from_config
from lmforge.profiling.profiling_utils import ProfileConfig, get_profile_result_path
from lmforge.profiling.profile import profile_model
_SENTINEL = object()
def parse_inference_args():
    parser = argparse.ArgumentParser(description="Model profiler argument parser.")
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
    parser.add_argument(
        "--input-token-length",
        type=int,
        default=1,
        help="Number of tokens initially.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size to profile.",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=5,
        help="Number of warm-up steps before profiling the model.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of distinct repetitions that measurements done.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Randomness to profiling be reproducible.",
        )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_inference_args()
    prof_cfg = ProfileConfig(
        device= args.device,
        max_generation_tokens=args.max_generation_tokens,
        warmup_runs= args.warmup_runs,
        batch_size=args.batch_size,
        input_token_length= args.input_token_length,
        repeats = args.repeats,
        seed = args.seed,
        hardware_config= get_hardware_config(args.device)
    )
    torch.manual_seed(prof_cfg.seed)
    model_abs_path, tokenizer_path, model_config_path, pretrained_model_path = identify_model_files(
        args.model_run_dir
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
    model = model.to(prof_cfg.device)
    model = load_checkpoint(model, pretrained_model_path, prof_cfg.device)
    model_num_parameters = sum(p.numel() for p in model.parameters())
    print(f"Model parameter size: {model_num_parameters}")

    model.eval()
    # Warming up the model
    prof_cfg.input_token_length = min(prof_cfg.input_token_length, model.max_context_len)
    rand_in_seq_ids = torch.randint(0, tokenizer.vocab_size, (prof_cfg.batch_size, prof_cfg.input_token_length)).to(prof_cfg.device)
    profiling_result_path = get_profile_result_path(prof_cfg, model_abs_path)

    latency_result, timer_results = profile_model(prof_cfg, model, rand_in_seq_ids, profiling_result_path)

    save_experiment_config(prof_cfg, profiling_result_path, "profiling_config.json")
    save_experiment_config(latency_result, profiling_result_path, "latency_metrics.json")
    save_experiment_config(timer_results, profiling_result_path, "device_timer_results.json")
