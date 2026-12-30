"""Precision selection for the fork's shape denoiser and VAE."""
import os

import torch
import torch.nn.functional as F


_MODE = os.environ.get("HY3D_FP32_ATTENTION", "auto").strip().lower()
if _MODE not in ("auto", "0", "1"):
    raise ValueError("HY3D_FP32_ATTENTION must be auto, 0 or 1")


def scaled_dot_product_attention(q, k, v):
    # The GTX 1080 Ti head test used FP32 only inside attention. Keep
    # model weights and the surrounding activations in their original dtype.
    if (q.is_cuda and q.dtype == k.dtype == v.dtype == torch.float16
            and (_MODE == "1" or (_MODE == "auto" and
                 torch.cuda.get_device_capability(q.device) == (6, 1)))):
        with torch.autocast("cuda", enabled=False):
            return F.scaled_dot_product_attention(q.float(), k.float(), v.float()).to(q.dtype)
    return F.scaled_dot_product_attention(q, k, v)
