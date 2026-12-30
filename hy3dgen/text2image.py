# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.

import os
import random

import numpy as np
import torch
from diffusers import AutoPipelineForText2Image

from .attention_precision import attention_mode, use_fp32_attention


# Fork change: scope the precision override to this thread and pipeline call.
# Diffusers swaps its attention processors during PAG, so replacing a processor
# at load time would miss some blocks.
class _TextAttention(torch.overrides.TorchFunctionMode):
    def __init__(self, small=False):
        super().__init__()
        self.small = small

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.nn.functional.scaled_dot_product_attention and len(args) == 3:
            q, k, v = args
            # HunyuanDiT-v1.1 uses 88 channels per head. Leave the text
            # encoders, pooler, VAE and any masked attention alone.
            if (q.is_cuda and q.ndim == 4 and q.shape[-1] == 88
                    and q.dtype == k.dtype == v.dtype == torch.float16
                    and kwargs.get("attn_mask") is None and not kwargs.get("dropout_p")):
                with torch.autocast("cuda", enabled=False):
                    if self.small:
                        # Limit scratch space on 4 GB cards, including when
                        # PyTorch materializes the attention score matrix.
                        out = torch.empty_like(q)
                        for b in range(q.shape[0]):
                            for h in range(0, q.shape[1], 4):
                                idx = (slice(b, b + 1), slice(h, h + 4))
                                out[idx] = func(q[idx].float(), k[idx].float(), v[idx].float(), **kwargs)
                        return out
                    return func(q.float(), k.float(), v.float(), **kwargs).to(q.dtype)
        return func(*args, **kwargs)


def _text_attention(device):
    from contextlib import nullcontext
    mode = attention_mode("HY3D_TEXT_FP32_ATTENTION")
    if not use_fp32_attention(mode, device):
        return nullcontext()
    return _TextAttention(small=torch.cuda.get_device_properties(device).total_memory < 8e9)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PL_GLOBAL_SEED"] = str(seed)


class HunyuanDiTPipeline:
    def __init__(
        self,
        model_path="Tencent-Hunyuan/HunyuanDiT-v1.1-Diffusers-Distilled",
        device='cuda',
        cpu_offload=False
    ):
        self.device = device
        pipe = AutoPipelineForText2Image.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            enable_pag=True,
            pag_applied_layers=["blocks.(16|17|18|19)"]
        )
        # cpu_offload: keep weights on the CPU at load (the transformer
        # and mT5 encoder each exceed a 4 GiB card on their own); the
        # worker installs offload hooks afterwards.
        self.pipe = pipe if cpu_offload else pipe.to(device)
        # Tiled VAE decode: the single 1024px decode OOMs at the decoder
        # upsampling blocks with the transformer still resident (same
        # failure as the paint pipeline). Slicing alone is a no-op at
        # batch size 1; tiling splits the spatial extent instead.
        self.pipe.vae.enable_tiling()
        self.pipe.vae.enable_slicing()
        self.pos_txt = ",白色背景,3D风格,最佳质量"
        self.neg_txt = "文本,特写,裁剪,出框,最差质量,低质量,JPEG伪影,PGLY,重复,病态," \
                       "残缺,多余的手指,变异的手,画得不好的手,画得不好的脸,变异,畸形,模糊,脱水,糟糕的解剖学," \
                       "糟糕的比例,多余的肢体,克隆的脸,毁容,恶心的比例,畸形的肢体,缺失的手臂,缺失的腿," \
                       "额外的手臂,额外的腿,融合的手指,手指太多,长脖子"

    def _gen_device(self):
        # Under sequential CPU offload pipe.device can report 'meta';
        # generators need the real execution device.
        device = getattr(self.pipe, '_execution_device', None) or self.pipe.device
        if torch.device(device).type == 'meta':
            device = torch.device(self.device)
        return device

    def compile(self):
        # accelarate hunyuan-dit transformer,first inference will cost long time
        torch.set_float32_matmul_precision('high')
        self.pipe.transformer = torch.compile(self.pipe.transformer, fullgraph=True)
        # self.pipe.vae.decode = torch.compile(self.pipe.vae.decode, fullgraph=True)
        generator = torch.Generator(device=self._gen_device())  # infer once for hot-start
        out_img = self.pipe(
            prompt='美少女战士',
            negative_prompt='模糊',
            num_inference_steps=25,
            pag_scale=1.3,
            width=1024,
            height=1024,
            generator=generator,
            return_dict=False
        )[0][0]

    @torch.no_grad()
    def __call__(self, prompt, seed=0, steps=25):
        seed_everything(seed)
        generator = torch.Generator(device=self._gen_device())
        generator = generator.manual_seed(int(seed))
        with _text_attention(self._gen_device()):
            out_img = self.pipe(
                prompt=prompt[:60] + self.pos_txt,
                negative_prompt=self.neg_txt,
                num_inference_steps=int(steps),
                pag_scale=1.3,
                width=1024,
                height=1024,
                generator=generator,
                return_dict=False
            )[0][0]
        return out_img
