import torch
import platform
import subprocess
from pathlib import Path
from dataclasses import dataclass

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