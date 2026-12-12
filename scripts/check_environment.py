"""Report software and accelerator details without changing the environment."""

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

PACKAGES = ("torch", "vllm", "transformers", "huggingface-hub", "prometheus-client")


def command_output(command: list[str]) -> str | None:
    executable = shutil.which(command[0])
    if not executable:
        return None
    try:
        result = subprocess.run(
            [executable, *command[1:]], capture_output=True, text=True, timeout=15, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return (result.stdout or result.stderr).strip() or f"exit status {result.returncode}"


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> int:
    report: dict[str, object] = {
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "packages": {name: package_version(name) for name in PACKAGES},
        "nvidia_smi": command_output(["nvidia-smi"]),
        "nvcc": command_output(["nvcc", "--version"]),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "huggingface_hub_cache": str(Path.home() / ".cache" / "huggingface"),
    }

    try:
        import torch

        report["torch_cuda_version"] = torch.version.cuda
        report["torch_cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            report["gpus"] = [
                {
                    "name": torch.cuda.get_device_name(index),
                    "total_memory_bytes": torch.cuda.get_device_properties(index).total_memory,
                }
                for index in range(torch.cuda.device_count())
            ]
    except ImportError:
        report["torch_cuda_version"] = None
        report["torch_cuda_available"] = False

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "aarch64"}:
        print("\nGPU serving setup is intended for the target Linux NVIDIA server.")
        return 0
    if not shutil.which("nvidia-smi"):
        print("\nGPU serving setup requires an NVIDIA driver; CPU analysis and tests remain available.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
