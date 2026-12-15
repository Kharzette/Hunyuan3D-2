# Fork notes — local modifications to Tencent Hunyuan3D-2

This fork is based on Tencent's Hunyuan3D-2. The upstream [LICENSE](LICENSE)
(Tencent Hunyuan 3D 2.0 Community License Agreement) applies to the
Tencent Hunyuan 3D 2.0 Works; see [NOTICE](NOTICE). Files changed
relative to upstream are listed here, per the license requirement
that modified files carry prominent change notices.

## Changed files

- `gradio_app.py` — modified (see below).
- `gradio_texture_app.py` — new file (stage-2 texture app).
- `hy3dgen/texgen/hunyuanpaint/pipeline.py` — one-line device fix in
  `denoise()` (see below).

## gradio_app.py changes

1. **`--enable_mv` multi-view mode alongside single-view.**
   Upstream shows the MultiView tab only in a pure
   `--model_path tencent/Hunyuan3D-2mv` launch. This fork adds
   `--enable_mv` (+ `--mv_model_path`, `--mv_subfolder`): the
   MultiView tab and gallery appear next to the single-image/text
   tabs, and supplying any of Front/Back/Left/Right routes shape
   generation to a lazily loaded Hunyuan3D-2mv pipeline
   (`get_mv_worker()`), whose image processor consumes the
   view-tagged dict. Pure mv launches keep upstream behaviour.
   Also fixes a latent `KeyError` when the front view is omitted
   (texturing falls back to the first supplied view).
2. **Shape-pipeline swapping for low-RAM machines.**
   `get_i23d_worker()` / `get_mv_worker()` load on demand;
   `_unload_shape_worker()` unloads the inactive shape pipeline
   before the other loads, followed by `_release_memory()`
   (`gc.collect()` + CUDA cache release + glibc `malloc_trim`).
   Motivated by OOM kills at ~31 GB RSS with both pipelines resident.
3. **Lazy texture pipeline.** Texgen no longer loads eagerly at
   startup; `get_texgen_worker()` loads it on first textured
   generation, after shape pipelines are unloaded, and shape
   generation unloads texgen first. `HAS_TEXTUREGEN` is now simply
   `not args.disable_tex`.
4. **Two-process workflow.** With `--disable_tex`, the shape app
   prints a pointer to `gradio_texture_app.py` instead of the
   upstream missing-requirements warning. Recommended launch
   (allocator tunables materially reduce retained-arena RSS):

   ```bash
   MALLOC_ARENA_MAX=2 MALLOC_MMAP_THRESHOLD_=65536 MALLOC_TRIM_THRESHOLD_=65536 \
     python gradio_app.py --enable_mv --low_vram_mode --disable_tex
   ```

## gradio_texture_app.py (new)

Standalone stage-2 texture app (default port 8081). Loads only the
paint pipeline, lazily; accepts a recent `white_mesh.glb` from the
shared `gradio_cache` or an uploaded GLB, plus a required front
image and optional back/left/right prompts; writes
`gradio_cache/texture/<uuid>/textured_mesh.glb` with a 3D preview.
Run it as a separate process after stage 1 exits, so the OS reclaims
stage-1 memory entirely. Relevant flags: `--texgen_model_path`,
`--texgen_subfolder` (default `hunyuan3d-paint-v2-0-turbo`; use
`hunyuan3d-paint-v2-0` for standard quality), `--cache-path`,
`--low_vram_mode`.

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
