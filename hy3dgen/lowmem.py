"""Load checkpoints without building a second (fp32) copy of the model in RAM.

Fork addition, see FORK_NOTES.md. The upstream loaders instantiate every module
in fp32 on the CPU, fill it from a checkpoint that is also in RAM, then convert.
Here parameters start on the meta device and each tensor goes from the
memory-mapped file straight to its final device and dtype.
"""

import torch
from accelerate import init_empty_weights


def empty_parameters():
    """Context manager: parameters are created on 'meta'; buffers stay real."""
    return init_empty_weights(include_buffers=False)


def load_state(module, state, device, dtype, strict=True):
    """Fill a module built under empty_parameters(), moving tensor by tensor."""
    placed = {
        key: value.to(device=device, dtype=dtype if value.is_floating_point() else None)
        for key, value in state.items()
    }
    module.load_state_dict(placed, strict=strict, assign=True)
    # strict=False checkpoints may omit parts (e.g. the VAE encoder, unused for
    # inference). Upstream leaves those randomly initialised; zeros do here.
    for sub in module.modules():
        for name, param in list(sub.named_parameters(recurse=False)):
            if param.is_meta:
                setattr(sub, name, torch.nn.Parameter(
                    torch.zeros(param.shape, device=device, dtype=dtype), requires_grad=param.requires_grad))
    return module.to(device=device, dtype=dtype)
