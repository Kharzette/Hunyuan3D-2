# Fork notes — local modifications to Tencent Hunyuan3D-2

This fork is based on Tencent's Hunyuan3D-2. The upstream [LICENSE](LICENSE)
(Tencent Hunyuan 3D 2.0 Community License Agreement) applies to the
Tencent Hunyuan 3D 2.0 Works; see [NOTICE](NOTICE). Files changed
relative to upstream are listed here, per the license requirement
that modified files carry prominent change notices.

## Attention precision

New workers automatically run selected FP16 attention operations in FP32 on
NVIDIA Maxwell and Pascal GPUs (CUDA compute capability 5.x and 6.x).
The default on other devices is unchanged. Model weights stay in FP16.
Each stage has an independent environment variable. Set it before launch to
`auto` (default), `0` (original behavior), or `1` (force on CUDA).

| Stage | Variable | Scope |
| --- | --- | --- |
| Shape | `HY3D_FP32_ATTENTION` | Denoiser and VAE. Explicit SageAttention takes precedence. |
| Text to image | `HY3D_TEXT_FP32_ATTENTION` | Unmasked HunyuanDiT v1.1 attention with 88 channels per head |
| Texture | `HY3D_PAINT_FP32_ATTENTION` | Unmasked 64-channel attention during lighting removal and multiview painting |

On cards under 8 GB, text and paint split work by batch and head.
Paint also splits queries when the efficient kernel is unavailable.
Temporary buffers can increase peak VRAM. Lower `num_chunks` for shape
decoding if needed. Numerical differences can affect the final asset.
To compare timings, use the same prompt, seed, resolution and steps in
fresh output directories and inspect the stages in `batch_summary.json`.

## Changed files

- `hy3dgen/attention_precision.py`: shared GPU detection and stage overrides.
- `hy3dgen/text2image.py` and `hy3dgen/texgen/pipelines.py`: scoped FP32 attention.
- `hy3dgen/shapegen/models/shape_attention.py`: new precision helper.
- `hy3dgen/shapegen/models/denoisers/hunyuan3ddit.py` and
  `hy3dgen/shapegen/models/autoencoders/{attention_blocks,attention_processors}.py`:
  use the shared precision helper for PyTorch attention.

- `gradio_app.py`: modified. UI only; loads no models (see "Design").
- `gradio_texture_app.py`: new in this fork. Thin wrapper that opens only the
  "Texture a Mesh" tab.
- `lowram/`: new. `jobs.py` (job folders, queue, worker lifetime) and
  `worker.py` (one pipeline stage per process).
- `hy3dgen/lowmem.py`: new. Loads checkpoints without an fp32 copy in RAM.
- `hy3dgen/shapegen/pipelines.py`: `from_single_file()` uses `lowmem.py`.
- `hy3dgen/texgen/hunyuanpaint/unet/modules.py`: `from_pretrained()` uses `lowmem.py`.
- `hy3dgen/texgen/utils/multiview_utils.py`: loads the turbo paint UNet through
  the class above instead of the copy shipped with the weights.
- `hy3dgen/texgen/hunyuanpaint/pipeline.py`: device fix in `denoise()` (see below).
- `tools/measure.py`, `tools/check_app.py`: new. Memory measurement and an
  end-to-end check of a running app.
- `NOTICE`: the upstream text plus this fork's statement.

## Design

`gradio_app.py` is an orchestrator of about 0.16 GB that never imports torch.
Every stage (single-view shape, multi-view shape, texture, text-to-image) runs
in a worker subprocess, `python -m lowram.worker STAGE CONFIG`:

- One queue runs all jobs in order, and **at most one worker is alive**. It stays
  warm while the same stage is requested and is killed when another one is needed.
  Process exit is what returns the memory.
- App and worker exchange one JSON line per request and reply. A worker exits when
  its stdin closes, so it cannot outlive the app. If a worker dies or a stage
  fails, the UI shows the error and the next job starts a fresh worker.
- Stages hand off through a job folder, `gradio_cache/<uuid>/`: `input_*.png`,
  `cutout_*.png` (background removed), `white_mesh.glb`, `reduced_mesh.glb`
  (at most 40k faces, what gets textured), `textured_mesh.glb`, `manifest.json`.

Options added by this fork: `--enable_mv`, `--mv_model_path`, `--mv_subfolder`
(MultiView tab next to the single-image one), `--texgen_subfolder`,
`--texture_only`. The malloc environment variables recommended earlier are no
longer needed:

```bash
python gradio_app.py --enable_mv
```

`--low_vram_mode` offloads the texture models to the CPU: about 5.5 GB less VRAM
for about 7 GB more RAM, so leave it off if the GPU has 16 GB. It does not affect
the shape stages, where upstream's offload fails with a device mismatch.

## Loading

Upstream builds each module in fp32 on the CPU while the checkpoint is also in
RAM, then converts. That load spike, not the resident size, was the peak of every
stage. `lowmem.py` creates parameters on the meta device and moves each tensor from
the checkpoint straight to the GPU in fp16.

Do not replace `hunyuan3d-paint-v2-0-turbo/unet/*.bin` with the smaller
`.safetensors` next to it: they are different weights. The standard (non-turbo)
paint model ships its own UNet class and keeps the upstream loading path.

## Measurements

RX 9070 XT (16 GB), 31 GB RAM, torch 2.15.0+rocm10.0, default models. "Private" is
anonymous memory, which the kernel cannot drop without swap; RSS also counts
mapped files, which it can.

| peak, GB | RSS before | RSS after | private before | private after |
|---|---|---|---|---|
| single-view shape | 14.0 | 5.9 | 9.6 | 5.2 |
| multi-view shape | 17.4 | 7.4 | 11.9 | 6.7 |
| texture | 16.2 | 10.9 | 15.5 | 4.1 |
| whole session in the app | 23.3 | 10.3 | 21.8 | 6.8 |

The session is single, single, multi, shape+texture, single; generation time was
209 s before and 173 s after (one run each). Under a hard 16 GB cgroup limit without
swap the previous version was OOM-killed at the multi-view step; this one completes
the workflow at 16, 12 and 8 GB. To repeat:

```bash
systemd-run --user --scope -p MemoryMax=16000000000 -p MemorySwapMax=0 \
  python gradio_app.py --enable_mv
python tools/check_app.py --rounds 2    # in another shell
```

## Fixes

- Texturing an existing mesh now reduces it to 40k faces and removes the
  background of opaque images, like the combined path.
- The shape loaders fall back from fp16 only when that file is missing, not on any
  error such as out of memory.
- The oldest-job cleanup only deletes job folders.

## Environment notes (not code changes)

Workarounds applied to the local conda env (`HunYuan3D`, Python 3.11),
recorded here because they were required to build/run upstream code:

- The `kernels` package was uninstalled: its import (`IncompleteSnapshotError`
  from `huggingface_hub`) broke setuptools `egg_info` during the
  `custom_rasterizer` build, and upgrading `huggingface_hub` past 1.0
  broke the installed transformers (`huggingface-hub<1.0` required).
  Hunyuan does not need `kernels`.
- `hy3dgen/texgen/custom_rasterizer` and
  `hy3dgen/texgen/differentiable_renderer` were built with
  `python3 setup.py install` in that env (ROCm-flavoured torch;
  `hipcc` via `ROCM_HOME`). `import custom_rasterizer` requires
  `torch` imported first (or `torch/lib` on `LD_LIBRARY_PATH`),
  because its kernel module links `libc10.so` from the torch package.
- A Numba TBB version warning (TBB 12050 < 12060) is harmless:
  Numba falls back to another threading layer; it only affects
  CPU-side trimesh helpers, not diffusion.
- Also works without a system ROCm or conda (Python 3.12, checked with
  torch 2.15.0+rocm10.0): `pip install rocm-sdk-devel==10.0.0` from the PyTorch ROCm
  index, then build with `ROCM_HOME`, `ROCM_PATH` and `HIP_PATH` set to
  `rocm-sdk path --root`. Versions used: `transformers<5`, `huggingface_hub<1.0`,
  `diffusers<0.36`, `gradio<6`. The user must be in the `render` group.

## hunyuanpaint/pipeline.py change

In `denoise()`, the classifier-free-guidance concatenation now moves
both embeddings to the execution device first:

```python
prompt_embeds = torch.cat([negative_prompt_embeds.to(device), prompt_embeds.to(device)])
```

Previously, with CPU offload enabled, the negative embeds (created
via `zeros_like` of a CPU-resident embedding) stayed on CPU while
`encode_prompt` moved the prompt embeds to CUDA, raising a device
mismatch. Turbo mode was unaffected because it skips the
concatenation. Note: diffusers caches a copy of this custom pipeline
under `~/.cache/huggingface/modules/diffusers_modules/local/` —
delete that cached `pipeline.py` after changing this file so the
edited version is re-copied.
