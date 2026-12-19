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
from typing import List
from diffusers import DiffusionPipeline
from diffusers import EulerAncestralDiscreteScheduler, LCMScheduler


class Multiview_Diffusion_Net():
    def __init__(self, config) -> None:
        self.device = config.device
        self.view_size = 512
        multiview_ckpt_path = config.multiview_ckpt_path

        current_file_path = os.path.abspath(__file__)
        custom_pipeline_path = os.path.join(os.path.dirname(current_file_path), '..', 'hunyuanpaint')

        # fork: load the UNet ourselves (repo class, lowmem) straight to the
        # device for both paint variants. Verified: repo class keys match
        # turbo and standard checkpoints exactly; unet configs identical.
        lean_unet = config.pipe_name in ('hunyuanpaint-turbo', 'hunyuanpaint')
        pipeline = DiffusionPipeline.from_pretrained(
            multiview_ckpt_path,
            custom_pipeline=custom_pipeline_path, torch_dtype=torch.float16,
            **({'unet': None} if lean_unet else {}))
        if lean_unet:
            from ..hunyuanpaint.unet.modules import UNet2p5DConditionModel
            pipeline.register_modules(unet=UNet2p5DConditionModel.from_pretrained(
                os.path.join(multiview_ckpt_path, 'unet'), torch_dtype=torch.float16,
                device='cpu' if getattr(config, 'cpu_offload', False) else self.device))

        if config.pipe_name in ['hunyuanpaint']:
            pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(pipeline.scheduler.config,
                                                                             timestep_spacing='trailing')
        elif config.pipe_name in ['hunyuanpaint-turbo']:
            pipeline.scheduler = LCMScheduler.from_config(pipeline.scheduler.config,
                                                        timestep_spacing='trailing')
            pipeline.set_turbo(True)
            # pipeline.prepare() 

        # Bar on: tqdm writes to stderr, which Jabartik's worker inherits
        # (the JSON protocol uses a dup'd stdout fd). Turned off upstream.
        pipeline.set_progress_bar_config(disable=False)
        if getattr(config, 'cpu_offload', False):
            self.pipeline = pipeline  # weights stay on CPU; offload hooks stage them
        else:
            self.pipeline = pipeline.to(self.device)
        # Decode latents slice-by-slice: one batched decode of every
        # camera view OOMs at the decoder upsampling blocks when the
        # models already fill VRAM (768 MiB alloc failure observed).
        if hasattr(pipeline.vae, 'enable_slicing'):
            pipeline.vae.enable_slicing()

        # The custom pipeline and the UNet's outer forward read the
        # learned_text_clip_* embeddings directly (outside the inner
        # UNet's forward), so under sequential CPU offload they stay meta
        # tensors and the run dies copying them out. Stash the real
        # weights now, while everything is materialised.
        self._learned_embeds_cpu = {}
        try:
            holder = self.pipeline.unet.unet
            for name in ('learned_text_clip_gen', 'learned_text_clip_ref'):
                param = getattr(holder, name)
                self._learned_embeds_cpu[name] = param.detach().cpu().clone()
        except AttributeError:
            pass

    def _materialise_text_clip_gen(self, device):
        # The ref embedding is read once per call (its outputs are cached
        # in condition_embed_dict), so restoring both up front suffices.
        if not self._learned_embeds_cpu:
            return
        try:
            holder = self.pipeline.unet.unet
            for name, cpu_tensor in self._learned_embeds_cpu.items():
                if getattr(holder, name).is_meta:
                    setattr(holder, name, torch.nn.Parameter(
                        cpu_tensor.to(device), requires_grad=False))
        except AttributeError:
            pass

    def seed_everything(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        os.environ["PL_GLOBAL_SEED"] = str(seed)

    def __call__(self, input_images, control_images, camera_info):

        self.seed_everything(0)

        if not isinstance(input_images, List):
            input_images = [input_images]

        input_images = [input_image.resize((self.view_size, self.view_size)) for input_image in input_images]
        for i in range(len(control_images)):
            control_images[i] = control_images[i].resize((self.view_size, self.view_size))
            if control_images[i].mode == 'L':
                control_images[i] = control_images[i].point(lambda x: 255 if x > 1 else 0, mode='1')

        # Under sequential CPU offload the pipeline reports device 'meta'
        # (weights are staged onto the GPU per call); seed the generator
        # on the real execution device instead.
        gen_device = self.pipeline.device
        if gen_device.type == 'meta':
            gen_device = torch.device(self.device)
        kwargs = dict(generator=torch.Generator(device=gen_device).manual_seed(0))

        num_view = len(control_images) // 2
        normal_image = [[control_images[i] for i in range(num_view)]]
        position_image = [[control_images[i + num_view] for i in range(num_view)]]

        camera_info_gen = [camera_info]
        # One embedding slot per reference image (table reserves 5 ref slots
        # before the generated-camera range). Upstream tagged every ref
        # with slot 0, so extra views were indistinguishable to the model
        # and backs/lefts came out untextured.
        camera_info_ref = [list(range(len(input_images)))]
        self._materialise_text_clip_gen(gen_device)

        kwargs['width'] = self.view_size
        kwargs['height'] = self.view_size
        kwargs['num_in_batch'] = num_view
        kwargs['camera_info_gen'] = camera_info_gen
        kwargs['camera_info_ref'] = camera_info_ref
        kwargs["normal_imgs"] = normal_image
        kwargs["position_imgs"] = position_image

        # Turbo denoises in 10 real steps (the pipeline swaps in a ddim
        # subset); passing 30 made its progress bar stop at 10/30.
        steps = 10 if getattr(self.pipeline, 'is_turbo', False) else 30
        mvd_image = self.pipeline(input_images, num_inference_steps=steps, **kwargs).images

        return mvd_image
