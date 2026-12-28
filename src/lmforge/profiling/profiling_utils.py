from __future__ import annotations
import torch
import time
from dataclasses import dataclass
import numpy as np
from pathlib import Path
from lmforge.utils.hardware import HardwareConfig
from lmforge.utils.general import get_date_time_str
from torch.profiler import (
    profile,
    schedule,
    record_function,
    ProfilerActivity,
    tensorboard_trace_handler,
)
import contextlib
from lmforge.models.model import MultiHeadAttention, MultiHeadAttentionRoPE, MultiHeadSWAAttentionRoPE
MS_TO_S = 1e-3
from dataclasses import asdict

def sync_device(device_type: str):
    if device_type == "cuda":
        torch.cuda.synchronize()
    elif device_type == "mps":
        torch.mps.synchronize()

@dataclass
class MetricResults:
    mean: float = None
    std: float = None
    p50: float = None
    p95: float = None
    p99: float = None
    success: int = 0
    failure: int = 0


@dataclass
class ProfileConfig:
    device: str
    max_generation_tokens: int
    warmup_runs: int
    batch_size: int
    input_token_length: int
    repeats: int
    seed :int
    hardware_config: HardwareConfig


@dataclass
class LatencyResult:
    ttft: MetricResults
    tpot: MetricResults
    itl: MetricResults
    prefill_throughput: MetricResults
    decode_throughput: MetricResults

def record_layers_on_fly(layer_name, context_store, device_timer):
    def label_op_via_pre_forward_hook(module, args):
        device_timer.start()
        context = record_function(f"{layer_name}")
        context.__enter__()
        context_store[f"{layer_name}"] = context
    def measure_op_via_post_forward_hook(module, args, output):
        context = context_store.pop(f"{layer_name}", None)
        if context is not None:
            context.__exit__(None, None, None)
        device_timer.stop()
    return label_op_via_pre_forward_hook, measure_op_via_post_forward_hook

def attach_profiling_hooks_on_layers(model: torch.nn.Module, device: torch.device, device_timer_dict: dict):
    handles = []
    for name, module in model.named_modules():
        if name == "" or not isinstance(module, (MultiHeadSWAAttentionRoPE, MultiHeadAttentionRoPE, MultiHeadAttention)):
            continue
        active_context = {}
        device_timer_dict[name] = DeviceTimer(device, name)
        pre_hook, post_hook = record_layers_on_fly(name, active_context, device_timer_dict[name])
        handles.append(module.register_forward_pre_hook(pre_hook))
        handles.append(module.register_forward_hook(post_hook, always_call=True))
    return handles

def get_profiler_activities(device: torch.device) -> list[ProfilerActivity]:
    # CPU activity is always required to capture host ranges and record_function labels
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda" and torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)
    elif device.type == "mps" and torch.backends.mps.is_available():
        # Available in PyTorch 2.3+ for Kineto MPS trace events
        if hasattr(ProfilerActivity, "MPS"):
            activities.append(ProfilerActivity.MPS)
    return activities


class DeviceTimer:
    def __init__(self, device: torch.device, timer_name: str):
        self.device = torch.device(device)
        self.use_event = self.device.type in ("cuda", "mps")
        self.recorded_steps = {}
        self.timer_name = timer_name
        if self.use_event:
            self.start_event = torch.Event(device=self.device.type, enable_timing=True)
            self.end_event = torch.Event(device=self.device.type, enable_timing=True)
    def start(self):
        if self.use_event:
            self.start_event.record()
        else:
            self._start_time = time.perf_counter_ns()

    def stop(self):
        if self.use_event:
            self.end_event.record()
        else:
            self._end_time = time.perf_counter_ns()

    def measure_elapsed_time_ms(self) -> float:
        try:
            if self.use_event:
                return self.start_event.elapsed_time(self.end_event)
            else:
                return (self._end_time - self._start_time) * 1e-6
        except RuntimeError as e:
            return np.nan

    def summarize_device_timer_results(self):
        operation_metric_result = {}
        for op_label, elapsed_times in self.recorded_steps.items():
            elapsed_times_arr = np.array(elapsed_times)
            nan_mask = ~np.isnan(elapsed_times_arr)
            failure_num = len(elapsed_times_arr) - sum(nan_mask)
            operation_metric_result[op_label] = asdict(summarize(elapsed_times_arr[nan_mask], failure_num))
        return operation_metric_result
    @staticmethod
    def gather_all_timers(device_timers: dict[str, DeviceTimer]):
        summary = {}
        for timer_name, timer_instance in device_timers.items():
            summary[timer_name] = timer_instance.summarize_device_timer_results()
        return summary
    @staticmethod
    def synchronize():
        torch.accelerator.synchronize()

    @staticmethod
    def record_all_timers(device_timers: dict[str, DeviceTimer], op_label: str):
        for _, timer_instance in device_timers.items():
            timer_instance.record_timer(op_label)
    
    def record_timer(self, step_label: str):
        k =  f"{step_label}"
        if k not in self.recorded_steps:
                self.recorded_steps[k] = []
        self.recorded_steps[k].append(self.measure_elapsed_time_ms())

    def get_recorded_steps(self) -> dict:
        return self.recorded_steps

@contextlib.contextmanager
def device_profiler_session(
    device_timers: dict,
    model: torch.nn.Module,
    device: torch.device,
    trace_dir: str,
    wait: int = 1,
    warmup: int = 1,
    active: int = 3,
    repeat: int = 1,
    record_shapes: bool = False,
    profile_memory: bool = False,
):
    device = torch.device(device)
    activities = get_profiler_activities(device)
    handles = attach_profiling_hooks_on_layers(model, device, device_timers)
    prof_schedule = schedule(wait=wait, warmup=warmup, active=active, repeat=repeat)

    def trace_ready(prof):
        # Export Chrome/Perfetto trace and print summary table
        tensorboard_trace_handler(trace_dir)(prof)
        sort_key = "cuda_time_total" if device.type == "cuda" else "cpu_time_total"
        print(prof.key_averages().table(sort_by=sort_key, row_limit=30))

    try:
        with profile(
            activities=activities,
            schedule=prof_schedule,
            on_trace_ready=trace_ready,
            record_shapes=record_shapes,
            profile_memory=profile_memory,
            with_stack=False,
        ) as prof:
            yield prof
    finally:
        # Ensure all hooks and unclosed contexts are cleaned up
        for h in handles:
            h.remove()
    
def mask_out_zero_measurements(measurement_list: np.array):
    non_zero_measurements = measurement_list != 0
    failure_num = len(measurement_list) - sum(non_zero_measurements)
    return measurement_list[non_zero_measurements], failure_num, non_zero_measurements

def get_latency_result(ttft_list: list , tpot_list: list, itls_list: list, generated_token_lengths: list, prompt_token_lengths: list) -> LatencyResult:
    # Convert them to array to mask out zero values (not measured/failure)
    ttft_list = np.array(ttft_list)
    tpot_list = np.array(tpot_list)
    generated_token_lengths = np.array(generated_token_lengths)
    prompt_token_lengths = np.array(prompt_token_lengths)
    itl_list_cumulative = np.array([itl for itl_list in itls_list for itl in itl_list])
    
    ttft_measurements, ttft_fail_num, ttft_zero_out_mask = mask_out_zero_measurements(ttft_list)
    tpot_measurements, tpot_fail_num, tpot_zero_out_mask = mask_out_zero_measurements(tpot_list)
    itl_measurements, itl_fail_num, _ = mask_out_zero_measurements(itl_list_cumulative)

    ttft_metrics = summarize(ttft_measurements, ttft_fail_num)
    tpot_metrics = summarize(tpot_measurements, tpot_fail_num)
    itl_metrics = summarize(itl_measurements, itl_fail_num)
   
    prefill_throughputs = prompt_token_lengths[ttft_zero_out_mask] / (ttft_list[ttft_zero_out_mask] * MS_TO_S)
    decode_throughputs = generated_token_lengths[tpot_zero_out_mask] / (tpot_list[tpot_zero_out_mask] * MS_TO_S)
    prefil_throughput_metrics = summarize(prefill_throughputs, ttft_fail_num)
    decode_throughput_metrics = summarize(decode_throughputs, tpot_fail_num)
    return LatencyResult(
        ttft=ttft_metrics,
        tpot=tpot_metrics,
        itl=itl_metrics,
        prefill_throughput= prefil_throughput_metrics,
        decode_throughput= decode_throughput_metrics
    )
    
def summarize(sample_arr: np.array, failure: int) -> MetricResults:
    if sample_arr.size == 0:
        return MetricResults(failure = int(failure))
    success = len(sample_arr)
    p50, p95, p99 = np.percentile(sample_arr, [50, 95, 99])
    mean, std = np.mean(sample_arr), np.std(sample_arr)
    return MetricResults(mean=float(mean), std=float(std), p50=float(p50), p95=float(p95), p99=float(p99), success= int(success), failure= int(failure))

def get_profile_result_path(profile_cfg: ProfileConfig, model_run_dir: str):
    device = profile_cfg.device
    prompt = profile_cfg.input_token_length
    generated = profile_cfg.max_generation_tokens
    batch = profile_cfg.batch_size
    warmup_runs = profile_cfg.warmup_runs
    seed = profile_cfg.seed
    repeats = profile_cfg.repeats
    experiment_identity = f"{device}_Prom{prompt}_Gen{generated}_Batch{batch}_warm{warmup_runs}_rep{repeats}_seed{seed}"
    experiment_dir = Path(model_run_dir) / "profile" / experiment_identity / get_date_time_str()
    experiment_dir.mkdir(parents=True, exist_ok=True)
    return experiment_dir