from collections.abc import Generator
import torch
from torch.profiler import record_function
from .profiling_utils import DeviceTimer, device_profiler_session, sync_device, get_latency_result, ProfileConfig, LatencyResult
import time

def manual_warmup(tok_generator: Generator[torch.Tensor, None, None]):
    for gen_tok_idx in tok_generator:
        pass

def profile_layers_with_timers(prof_cfg: ProfileConfig, model: torch.Tensor, rand_in_seq_ids: torch.Tensor, wait: int = 0, warmup: int = 0, active: int = 0, trace_dir: str = "./"):
    device_timers = {}
    # Total steps = (wait + warmup + active) * repeat
    with device_profiler_session(device_timers, model, prof_cfg.device, wait=wait, warmup=warmup, active=active, trace_dir = trace_dir) as prof:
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
    return DeviceTimer.gather_all_timers(device_timers)


def profile_model(prof_cfg: ProfileConfig, model: torch.nn.Module, rand_in_seq_ids: torch.Tensor, profiling_result_path: str = "./") -> tuple[LatencyResult, dict]:

    for _ in range(prof_cfg.warmup_runs):
        manual_warmup(model.generate(rand_in_seq_ids, prof_cfg.max_generation_tokens))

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
    timer_result = profile_layers_with_timers(prof_cfg, model, rand_in_seq_ids, active= prof_cfg.max_generation_tokens, trace_dir=profiling_result_path)    
    return latency_result, timer_result

