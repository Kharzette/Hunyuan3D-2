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


import logging
import sys
import numpy as np
import os
import torch
from PIL import Image
from typing import List, Union, Optional


from ..attention_precision import attention_mode, use_fp32_attention
from .differentiable_renderer.mesh_render import MeshRender
from .utils.dehighlight_utils import Light_Shadow_Remover
from .utils.multiview_utils import Multiview_Diffusion_Net
from .utils.imagesuper_utils import Image_Super_Net
from .utils.uv_warp_utils import mesh_uv_wrap

logger = logging.getLogger(__name__)

# Fork change: keep the precision override local to paint inference. In
# particular, leave masked Turbo attention and other worker stages alone.
class _PaintAttention(torch.overrides.TorchFunctionMode):
    def __init__(self, small):
        super().__init__()
        self.small = small

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.nn.functional.scaled_dot_product_attention and len(args) == 3:
            q, k, v = args
            if (q.is_cuda and q.ndim == 4 and q.shape[-1] == 64
                    and q.dtype == k.dtype == v.dtype == torch.float16
                    and k.shape == v.shape and q.shape[:2] == k.shape[:2]
                    and kwargs.get('attn_mask') is None
                    and not kwargs.get('dropout_p') and not kwargs.get('is_causal')):
                with torch.autocast("cuda", enabled=False):
                    if not self.small:
                        return func(q.float(), k.float(), v.float(), **kwargs).to(q.dtype)
                    # Six 512px views can give 24,576 keys. Split heads and
                    # queries, never keys, so every softmax sees the full view.
                    out = torch.empty_like(q)
                    for b in range(q.shape[0]):
                        for h in range(0, q.shape[1], 4):
                            idx = (slice(b, b + 1), slice(h, h + 4))
                            queries, keys, values = (t[idx].float() for t in (q, k, v))
                            rows = _paint_query_rows(queries, keys, values)
                            for start in range(0, q.shape[-2], rows):
                                part = slice(start, start + rows)
                                out[idx + (part,)] = func(queries[:, :, part], keys, values, **kwargs)
                    return out
        return func(*args, **kwargs)


def _paint_query_rows(q, k, v):
    # With a tiled kernel no full score matrix is allocated. Otherwise cap
    # each FP32 score matrix at 32 MiB, also on older versions of PyTorch.
    rows = max(1, (8 * 1024**2) // (q.shape[1] * k.shape[-2]))
    if rows < q.shape[-2]:
        cuda = torch.backends.cuda
        try:
            params = cuda.SDPAParams(q, k, v, None, 0.0, False, False)
            if cuda.can_use_efficient_attention(params):
                return q.shape[-2]
        except (AttributeError, TypeError):
            pass
    return rows


def _paint_attention():
    from contextlib import nullcontext
    mode = attention_mode("HY3D_PAINT_FP32_ATTENTION")
    if not use_fp32_attention(mode, "cuda"):
        return nullcontext()
    return _PaintAttention(small=torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory < 8e9)


def _maybe_disable_cudnn(cpu_offload):
    """cuDNN 9 (bundled with torch 2.6) ships no convolution engines for
    Maxwell (sm_52, e.g. GTX 980): every conv fails with 'GET was unable
    to find an engine'. Pascal and later are fine. On such a card, fall
    back to ATen's native conv for this process -- slower, but it runs.
    Only applied on the cpu_offload path, and the texture worker is its
    own process, so other workers keep cuDNN."""
    if not cpu_offload or not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability() >= (6, 0):
        return False
    cudnn_version = torch.backends.cudnn.version()
    if cudnn_version is not None and cudnn_version < 90000:
        return False  # cuDNN 8 still ships Maxwell engines; keep them
    torch.backends.cudnn.enabled = False
    print('[paint] pre-Pascal GPU: cuDNN 9 has no conv engines for it, '
          'using native conv fallback (slower)', file=sys.stderr, flush=True)
    return True




class Hunyuan3DTexGenConfig:

    def __init__(self, light_remover_ckpt_path, multiview_ckpt_path, subfolder_name, view_weights=None, cpu_offload=False):
        self.device = 'cuda'
        self.light_remover_ckpt_path = light_remover_ckpt_path
        self.multiview_ckpt_path = multiview_ckpt_path

        self.candidate_camera_azims = [0, 90, 180, 270, 0, 180]
        self.candidate_camera_elevs = [0, 0, 0, 0, 90, -90]
        # Bake weights per candidate view (front, left, back, right, top, bottom).
        # The upstream default downweights the sides hard, so only the front
        # view contributes real detail to the bake.
        if view_weights is not None:
            if len(view_weights) != 6:
                raise ValueError('view_weights must have 6 entries (front, left, back, right, top, bottom)')
            self.candidate_view_weights = [float(w) for w in view_weights]
        else:
            self.candidate_view_weights = [1, 0.1, 0.5, 0.1, 0.05, 0.05]

        self.render_size = 2048
        self.texture_size = 2048
        self.bake_exp = 4
        self.merge_method = 'fast'

        self.pipe_dict = {'hunyuan3d-paint-v2-0': 'hunyuanpaint', 'hunyuan3d-paint-v2-0-turbo': 'hunyuanpaint-turbo'}
        self.pipe_name = self.pipe_dict[subfolder_name]
        # cpu_offload: keep weights on CPU at load (a 4 GiB card cannot
        # hold the 3.7 GB fp16 multiview UNet even transiently) and let
        # diffusers offload hooks stage them at run time.
        self.cpu_offload = cpu_offload


class Hunyuan3DPaintPipeline:
    @classmethod
    def from_pretrained(cls, model_path, subfolder='hunyuan3d-paint-v2-0-turbo', view_weights=None, cpu_offload=False):
        original_model_path = model_path
        if not os.path.exists(model_path):
            # try local path
            base_dir = os.environ.get('HY3DGEN_MODELS', '~/.cache/hy3dgen')
            model_path = os.path.expanduser(os.path.join(base_dir, model_path))

            delight_model_path = os.path.join(model_path, 'hunyuan3d-delight-v2-0')
            multiview_model_path = os.path.join(model_path, subfolder)

            if not os.path.exists(delight_model_path) or not os.path.exists(multiview_model_path):
                try:
                    import huggingface_hub
                    # download from huggingface
                    model_path = huggingface_hub.snapshot_download(
                        repo_id=original_model_path, allow_patterns=["hunyuan3d-delight-v2-0/*"]
                    )
                    model_path = huggingface_hub.snapshot_download(
                        repo_id=original_model_path, allow_patterns=[f'{subfolder}/*']
                    )
                    delight_model_path = os.path.join(model_path, 'hunyuan3d-delight-v2-0')
                    multiview_model_path = os.path.join(model_path, subfolder)
                    return cls(Hunyuan3DTexGenConfig(delight_model_path, multiview_model_path, subfolder, view_weights=view_weights, cpu_offload=cpu_offload))
                except Exception:
                    import traceback
                    traceback.print_exc()
                    raise RuntimeError(f"Something wrong while loading {model_path}")
            else:
                return cls(Hunyuan3DTexGenConfig(delight_model_path, multiview_model_path, subfolder, view_weights=view_weights, cpu_offload=cpu_offload))
        else:
            delight_model_path = os.path.join(model_path, 'hunyuan3d-delight-v2-0')
            multiview_model_path = os.path.join(model_path, subfolder)
            return cls(Hunyuan3DTexGenConfig(delight_model_path, multiview_model_path, subfolder, view_weights=view_weights, cpu_offload=cpu_offload))
            
    def __init__(self, config):
        self.config = config
        _maybe_disable_cudnn(getattr(config, 'cpu_offload', False))
        self.models = {}
        self.render = MeshRender(
            default_resolution=self.config.render_size,
            texture_size=self.config.texture_size)

        self.load_models()

    def load_models(self):
        # empty cude cache
        torch.cuda.empty_cache()
        # Load model
        self.models['delight_model'] = Light_Shadow_Remover(self.config)
        self.models['multiview_model'] = Multiview_Diffusion_Net(self.config)
        # self.models['super_model'] = Image_Super_Net(self.config)

    def enable_model_cpu_offload(self, gpu_id: Optional[int] = None, device: Union[torch.device, str] = "cuda"):
        self.models['delight_model'].pipeline.enable_model_cpu_offload(gpu_id=gpu_id, device=device)
        if getattr(self.config, 'cpu_offload', False):
            # The multiview UNet alone (3.7 GB fp16) nearly fills a 4 GiB
            # card, so stage it layer by layer instead of module by module.
            # Keep the small components resident, though: in some
            # accelerate versions the sequential hooks fail to materialise
            # the text encoder before encode_prompt runs ('Cannot copy
            # out of meta tensor'), and text encoder + VAE cost <0.5 GB.
            mv_pipe = self.models['multiview_model'].pipeline
            mv_pipe._exclude_from_cpu_offload = ['text_encoder', 'vae']
            mv_pipe.enable_sequential_cpu_offload(gpu_id=gpu_id, device=device)
        else:
            self.models['multiview_model'].pipeline.enable_model_cpu_offload(gpu_id=gpu_id, device=device)

    def render_normal_multiview(self, camera_elevs, camera_azims, use_abs_coor=True):
        normal_maps = []
        for elev, azim in zip(camera_elevs, camera_azims):
            normal_map = self.render.render_normal(
                elev, azim, use_abs_coor=use_abs_coor, return_type='pl')
            normal_maps.append(normal_map)

        return normal_maps

    def render_position_multiview(self, camera_elevs, camera_azims):
        position_maps = []
        for elev, azim in zip(camera_elevs, camera_azims):
            position_map = self.render.render_position(
                elev, azim, return_type='pl')
            position_maps.append(position_map)

        return position_maps

    def bake_from_multiview(self, views, camera_elevs,
                            camera_azims, view_weights, method='graphcut'):
        project_textures, project_weighted_cos_maps = [], []
        project_boundary_maps = []
        for view, camera_elev, camera_azim, weight in zip(
            views, camera_elevs, camera_azims, view_weights):
            project_texture, project_cos_map, project_boundary_map = self.render.back_project(
                view, camera_elev, camera_azim)
            project_cos_map = weight * (project_cos_map ** self.config.bake_exp)
            project_textures.append(project_texture)
            project_weighted_cos_maps.append(project_cos_map)
            project_boundary_maps.append(project_boundary_map)

        if method == 'fast':
            texture, ori_trust_map = self.render.fast_bake_texture(
                project_textures, project_weighted_cos_maps)
        else:
            raise f'no method {method}'
        return texture, ori_trust_map > 1E-8

    def texture_inpaint(self, texture, mask):

        texture_np = self.render.uv_inpaint(texture, mask)
        texture = torch.tensor(texture_np / 255).float().to(texture.device)

        return texture

    def recenter_image(self, image, border_ratio=0.2):
        if image.mode == 'RGB':
            return image
        elif image.mode == 'L':
            image = image.convert('RGB')
            return image

        alpha_channel = np.array(image)[:, :, 3]
        non_zero_indices = np.argwhere(alpha_channel > 0)
        if non_zero_indices.size == 0:
            raise ValueError("Image is fully transparent")

        min_row, min_col = non_zero_indices.min(axis=0)
        max_row, max_col = non_zero_indices.max(axis=0)

        cropped_image = image.crop((min_col, min_row, max_col + 1, max_row + 1))

        width, height = cropped_image.size
        border_width = int(width * border_ratio)
        border_height = int(height * border_ratio)

        new_width = width + 2 * border_width
        new_height = height + 2 * border_height

        square_size = max(new_width, new_height)

        new_image = Image.new('RGBA', (square_size, square_size), (255, 255, 255, 0))

        paste_x = (square_size - new_width) // 2 + border_width
        paste_y = (square_size - new_height) // 2 + border_height

        new_image.paste(cropped_image, (paste_x, paste_y))
        return new_image

    @torch.no_grad()
    def __call__(self, mesh, image):

        if not isinstance(image, List):
            image = [image]

        images_prompt = []
        for i in range(len(image)):
            if isinstance(image[i], str):
                image_prompt = Image.open(image[i])
            else:
                image_prompt = image[i]
            images_prompt.append(image_prompt)
            
        images_prompt = [self.recenter_image(image_prompt) for image_prompt in images_prompt]

        print(f"[paint] delighting {len(images_prompt)} prompt image(s)...", file=sys.stderr, flush=True)
        with _paint_attention():
            images_prompt = [self.models['delight_model'](image_prompt) for image_prompt in images_prompt]
        # Debug dump (env-gated): inspect delight / generated views / bake.
        _dbg = os.environ.get("HUNYUAN_PAINT_DEBUG_DIR")
        if _dbg:
            os.makedirs(_dbg, exist_ok=True)
            for _i, _im in enumerate(images_prompt):
                _im.save(os.path.join(_dbg, f"delight_{_i}.png"))

        if getattr(getattr(mesh, 'visual', None), 'uv', None) is None:
            print("[paint] unwrapping UVs...", file=sys.stderr, flush=True)
            mesh = mesh_uv_wrap(mesh)
        # else: caller supplied a fixed unwrap (multi-pass tools composite
        # several paint runs that must share one atlas layout).

        self.render.load_mesh(mesh)

        selected_camera_elevs, selected_camera_azims, selected_view_weights = \
            self.config.candidate_camera_elevs, self.config.candidate_camera_azims, self.config.candidate_view_weights

        normal_maps = self.render_normal_multiview(
            selected_camera_elevs, selected_camera_azims, use_abs_coor=True)
        position_maps = self.render_position_multiview(
            selected_camera_elevs, selected_camera_azims)

        camera_info = [(((azim // 30) + 9) % 12) // {-20: 1, 0: 1, 20: 1, -90: 3, 90: 3}[
            elev] + {-20: 0, 0: 12, 20: 24, -90: 36, 90: 40}[elev] for azim, elev in
                       zip(selected_camera_azims, selected_camera_elevs)]
        print("[paint] multiview diffusion...", file=sys.stderr, flush=True)
        with _paint_attention():
            multiviews = self.models['multiview_model'](images_prompt, normal_maps + position_maps, camera_info)

        for i in range(len(multiviews)):
            # multiviews[i] = self.models['super_model'](multiviews[i])
            multiviews[i] = multiviews[i].resize(
                (self.config.render_size, self.config.render_size))

        if _dbg:
            for _i, (_view, _az, _el) in enumerate(zip(multiviews, selected_camera_azims, selected_camera_elevs)):
                _view.save(os.path.join(_dbg, f"genview_{_i}_az{_az}_el{_el}.png"))
        print("[paint] baking texture...", file=sys.stderr, flush=True)
        texture, mask = self.bake_from_multiview(multiviews,
                                                 selected_camera_elevs, selected_camera_azims, selected_view_weights,
                                                 method=self.config.merge_method)

        if _dbg:
            try:
                _t = texture.detach().cpu().float()
                if _t.ndim == 3 and _t.shape[0] == 3:
                    _t = _t.permute(1, 2, 0)
                Image.fromarray((_t.clamp(0, 1) * 255).byte().numpy()).save(os.path.join(_dbg, "baked_pre_inpaint.png"))
                _m = (mask.detach().cpu().float().squeeze() * 255).clamp(0, 255).byte().numpy()
                Image.fromarray(_m).save(os.path.join(_dbg, "bake_trust_mask.png"))
            except Exception as _e:
                print(f"[paint] debug save failed: {_e}", file=sys.stderr, flush=True)
        mask_np = (mask.squeeze(-1).cpu().numpy() * 255).astype(np.uint8)

        print("[paint] inpainting...", file=sys.stderr, flush=True)
        texture = self.texture_inpaint(texture, mask_np)

        self.render.set_texture(texture)
        textured_mesh = self.render.save_mesh()

        return textured_mesh
