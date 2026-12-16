import torch
import os
from datetime import datetime
from dataclasses import dataclass, asdict, is_dataclass
import json
from pathlib import Path
import platform
import subprocess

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


def get_date_time_str():
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    return timestamp_str


def save_checkpoint(model, path):
    torch.save(model.state_dict(), path)


def load_checkpoint(model_skeleton, path, device):
    state_dict = torch.load(path, weights_only=True, map_location=device)
    model_skeleton.load_state_dict(state_dict)
    return model_skeleton


def save_experiment_config(cfg, save_dir, config_name):
    if not isinstance(cfg, dict) and not is_dataclass(cfg):
        return
    cfg_dict = cfg if not is_dataclass(cfg) else asdict(cfg)
    cfg_save_file_path = os.path.join(save_dir, config_name)
    with open(cfg_save_file_path, mode="w", encoding="utf-8") as f:
        json.dump(cfg_dict, f, indent=2)


def load_model_config(model_config_dir):
    with open(model_config_dir, mode="r", encoding="utf-8") as f:
        cfg_dict = json.load(f)
    return cfg_dict


@dataclass
class TrainConfig:
    max_context_len: int = 128
    epochs: int = 5000
    batch_size: int = 64
    seed: int = 42
    device: str = "mps"
    learning_rate: float = 1e-3
    eval_freq: int = 100
    eval_iter_per_split: int = 16

@dataclass
class HardwareConfig:
    torch_version: str
    os: str
    arch: str
    cuda_version: str
    backend: str
    chip_name: str
    device_name: str

def get_cpu_name() -> str:
    system = platform.system()
    if system == "Darwin":
        try:
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    elif system == "Linux":
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text(errors="ignore").splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()

def get_hardware_config(device: str | torch.device) -> HardwareConfig:
    target = torch.device(device)
    backend = target.type
    chip_name = get_cpu_name()

    if backend == "cuda":
        idx = target.index if target.index is not None else torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(idx)
    elif backend == "mps":
        device_name = f"{chip_name} (Metal / MPS)"
    else:
        device_name = f"{chip_name} (CPU)"

    return HardwareConfig(
        os = f"{platform.system()} {platform.release()}",
        arch = platform.machine(),
        torch_version = str(torch.__version__),
        cuda_version = torch.version.cuda,
        backend = backend,
        chip_name = chip_name,
        device_name = device_name,
    )