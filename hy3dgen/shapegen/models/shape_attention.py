"""Precision selection for the fork's shape denoiser and VAE."""

import torch
import torch.nn.functional as F

from ...attention_precision import attention_mode, use_fp32_attention

_MODE = attention_mode("HY3D_FP32_ATTENTION")


def scaled_dot_product_attention(q, k, v):
    # The GTX 1080 Ti head test used FP32 only inside attention. Keep
    # model weights and the surrounding activations in their original dtype.
    if (q.is_cuda and q.dtype == k.dtype == v.dtype == torch.float16
            and use_fp32_attention(_MODE, q.device)):
        with torch.autocast("cuda", enabled=False):
            return F.scaled_dot_product_attention(q.float(), k.float(), v.float()).to(q.dtype)
    return F.scaled_dot_product_attention(q, k, v)
