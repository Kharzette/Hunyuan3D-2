# Hunyuan3D-2 stage-2 texture app: separate process from gradio_app.py.
#
# Why separate: the one-process app kept the shape pipeline, the
# texture pipeline, and both of their loading transients in one
# address space and was OOM-killed while *loading* texgen. Here the
# only big resident is the paint pipeline (delight + multiview,
# CPU-offloaded under --low_vram_mode), and the OS reclaims everything
# when this process exits. Feed it a white mesh GLB from stage 1
# (recent cache entries are listed automatically) plus a front image
# (back/left/right are optional extra prompts, as in
# examples/fast_texture_gen_multiview.py).
import argparse
import datetime
import gc
import threading
import time
import uuid
from pathlib import Path

import gradio as gr
import torch
import trimesh

ARGS = None
paint_worker = None
paint_lock = threading.Lock()


def _release_memory():
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def get_paint_worker():
    """Return the paint pipeline, loading it on first textured run."""
    global paint_worker
    if paint_worker is not None:
        return paint_worker
    with paint_lock:
        if paint_worker is not None:
            return paint_worker
        from hy3dgen.texgen import Hunyuan3DPaintPipeline
        print(f"Loading texture pipeline {ARGS.texgen_model_path}/{ARGS.texgen_subfolder} "
              f"(may download weights)...")
        try:
            paint_worker = Hunyuan3DPaintPipeline.from_pretrained(
                ARGS.texgen_model_path, subfolder=ARGS.texgen_subfolder)
        except Exception as e:
            raise gr.Error(f"Failed to load texture generator: {e}")
        if ARGS.low_vram_mode:
            paint_worker.enable_model_cpu_offload()
        return paint_worker


def list_white_meshes():
    root = Path(ARGS.cache_path)
    if not root.exists():
        return []
    meshes = sorted(root.glob("*/white_mesh.glb"),
                    key=lambda p: p.stat().st_mtime, reverse=True)
    choices = []
    for p in meshes:
        when = datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime("%m-%d %H:%M")
        choices.append((f"{p.parent.name[:8]} · {when}", str(p)))
    return choices


def refresh_meshes():
    choices = list_white_meshes()
    return gr.update(choices=choices, value=choices[0][1] if choices else None)


def texture_generation(mesh_file, cache_mesh, front, back, left, right):
    src = mesh_file or cache_mesh
    if not src:
        raise gr.Error("Choose a recent white mesh or upload a GLB.")
    if front is None:
        raise gr.Error("A front image is required for texturing.")
    # Prompt order follows examples/fast_texture_gen_multiview.py.
    images = [img for img in (front, left, back, right) if img is not None]

    start = time.time()
    try:
        mesh = trimesh.load(src)
    except Exception as e:
        raise gr.Error(f"Failed to load mesh {src}: {e}")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))

    textured = get_paint_worker()(mesh, images)
    _release_memory()

    out_dir = Path(ARGS.cache_path) / "texture" / str(uuid.uuid4())
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "textured_mesh.glb"
    textured.export(str(out_path))

    stats = {
        'source_mesh': str(src),
        'num_prompt_images': len(images),
        'number_of_faces': int(textured.faces.shape[0]),
        'number_of_vertices': int(textured.vertices.shape[0]),
        'time_seconds': round(time.time() - start, 1),
    }
    return str(out_path), str(out_path), stats


def build_app():
    choices = list_white_meshes()
    with gr.Blocks(theme=gr.themes.Base(), title='Hunyuan3D-2 Texturing (Stage 2)',
                   analytics_enabled=False) as demo:
        gr.Markdown("## Hunyuan3D-2 · Stage 2: Texturing\n"
                    "Pick a white mesh produced by the shape app (recent cache entries, or upload a GLB), "
                    "add a front image (back/left/right optional extra prompts), and generate the textured mesh. "
                    "This process loads only the paint pipeline — exit it to reclaim all of its RAM.")
        with gr.Row():
            with gr.Column(scale=1):
                cache_mesh = gr.Dropdown(label="Recent white mesh (gradio_cache)",
                                         choices=choices,
                                         value=choices[0][1] if choices else None)
                refresh_btn = gr.Button(value="Refresh cache list", min_width=100)
                mesh_file = gr.File(label="...or upload a white-mesh GLB",
                                    file_types=[".glb"], type="filepath")
                with gr.Row():
                    front = gr.Image(label='Front (required)', type='pil', image_mode='RGBA', height=160)
                    back = gr.Image(label='Back (optional)', type='pil', image_mode='RGBA', height=160)
                with gr.Row():
                    left = gr.Image(label='Left (optional)', type='pil', image_mode='RGBA', height=160)
                    right = gr.Image(label='Right (optional)', type='pil', image_mode='RGBA', height=160)
                btn = gr.Button(value='Gen Textured Mesh', variant='primary', min_width=100)
                stats = gr.Json({}, label='Texture Stats')
            with gr.Column(scale=2):
                viewer = gr.Model3D(label='Textured Mesh', height=640)
                file_out = gr.File(label="Textured GLB")
        refresh_btn.click(refresh_meshes, outputs=[cache_mesh])
        btn.click(
            texture_generation,
            inputs=[mesh_file, cache_mesh, front, back, left, right],
            outputs=[viewer, file_out, stats],
        )
    return demo


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--texgen_model_path", type=str, default='tencent/Hunyuan3D-2')
    parser.add_argument("--texgen_subfolder", type=str, default='hunyuan3d-paint-v2-0-turbo')
    parser.add_argument('--cache-path', type=str, default='gradio_cache')
    parser.add_argument('--port', type=int, default=8081)
    parser.add_argument('--host', type=str, default='0.0.0.0')
    parser.add_argument('--low_vram_mode', action='store_true')
    ARGS = parser.parse_args()

    build_app().launch(server_name=ARGS.host, server_port=ARGS.port)
