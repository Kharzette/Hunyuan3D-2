"""Per-stage FP32 attention selection for the lowram fork."""
import os

import torch


def attention_mode(name):
    mode = os.environ.get(name, "auto").strip().lower()
    if mode not in ("auto", "0", "1"):
        raise ValueError(f"{name} must be auto, 0 or 1")
    return mode


def use_fp32_attention(mode, device):
    if mode == "0" or torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return False
    if mode == "1":
        return True
    # Maxwell and Pascal. ROCm also uses the torch.cuda namespace.
    return torch.version.hip is None and torch.cuda.get_device_capability(device)[0] in (5, 6)
