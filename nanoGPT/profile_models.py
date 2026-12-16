import torch
import os
import sys
from dataclasses import asdict
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Tokenizer")
)
import argparse
from pathlib import Path
from RegexTokenizer import RegexTokenizer
from utils import load_checkpoint, load_model_config, identify_model_files, save_experiment_config, get_hardware_config
from model import define_model_from_config, ModelConfig
import time
from profiling_utils import sync_device, get_latency_result, ProfileConfig, get_profile_result_path, device_profiler_session, DeviceTimer
from torch.profiler import record_function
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
    tokenizer_path, model_config_path, pretrained_model_path = identify_model_files(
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
    for warmup_step in range(prof_cfg.warmup_runs):
        for gen_tok_idx in model.generate(rand_in_seq_ids, prof_cfg.max_generation_tokens):
            pass

    ttfts = []
    tpots = []
    itls_list = []
    generated_token_lengths = []
    prompt_token_lengths = []
    for it in range(prof_cfg.repeats):
        sync_device(prof_cfg.device)
        itls = []
        generated_tokens = 0
        start_time = time.perf_counter_ns()
        gen_start = start_time
        for gen_tok_idx in model.generate(rand_in_seq_ids, prof_cfg.max_generation_tokens):
            token_gen_time = time.perf_counter_ns()
            if not generated_tokens:
                ttft = (token_gen_time - start_time) * 1e-6
                ttfts.append(ttft)
            else:
                itl = (token_gen_time - start_time) * 1e-6
                itls.append(itl)
            generated_tokens +=1
            start_time = token_gen_time
        gen_end = start_time
        total_latency = (gen_end - gen_start) * 1e-6 # in ms
        B, T = rand_in_seq_ids.shape
        tpot = 0.0 if not generated_tokens else (total_latency - ttft) / max(generated_tokens - 1, 1)
        tpots.append(tpot)
        itls_list.append(itls)
        # Generated Token Length and Prompt Token Lengths are used only for calculating throughputs.
        # At every iteration (decode step) the model decodes B x 1 number of tokens so that decode
        # throughput should have calculated via B / tpot for each decode and prefill throughput
        # should have calculated as prompt_length / ttft for each 
        generated_token_lengths.append(B)
        prompt_token_lengths.append(B *T)
    
    latency_result = get_latency_result(ttfts, tpots, itls_list, generated_token_lengths, prompt_token_lengths)
    profiling_result_path = get_profile_result_path(prof_cfg, args.model_run_dir)
    save_experiment_config(prof_cfg, profiling_result_path, "profiling_config.json")
    save_experiment_config(latency_result, profiling_result_path, "latency_metrics.json")

    device_timers = {}
    # Total steps = (wait + warmup + active) * repeat
    with device_profiler_session(device_timers, model, prof_cfg.device, wait=0, warmup=0, active=prof_cfg.max_generation_tokens, trace_dir = profiling_result_path) as prof:
        DeviceTimer.synchronize()
        generated_tokens = 0
        generator = model.generate(rand_in_seq_ids, prof_cfg.max_generation_tokens)
        with record_function(f"step::prefill"):
            # First token generated.
            token = next(generator)
            DeviceTimer.synchronize()
        prof.step()
        DeviceTimer.record_all_timers(device_timers, "prefill")
        # Decode
        generated_tokens += 1
        while token is not None:
            with record_function(f"step::decode"):
                token = next(generator, None)
                DeviceTimer.synchronize()
            if token is not None:
                prof.step()
                DeviceTimer.record_all_timers(device_timers, "decode")
        
    timer_results = DeviceTimer.gather_all_timers(device_timers)
    save_experiment_config(timer_results, profiling_result_path, "device_timer_results.json")
