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
#
# Modified in this fork, see FORK_NOTES.md: this process only serves the UI. It
# loads no models; each pipeline stage runs in a worker subprocess (lowram/).

import argparse
import datetime
import os
import random
import shutil
import time
from glob import glob
from pathlib import Path

import gradio as gr
import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from lowram.jobs import StageError, StageRunner, new_job, update_manifest

MAX_SEED = int(1e7)
CUSTOM_CSS = """
.app.svelte-wpkpf6.svelte-wpkpf6:not(.fill_width) {
    max-width: 1480px;
}
.mv-image button .wrap {
    font-size: 10px;
}

.mv-image .icon-wrap {
    width: 20px;
}

"""


def _mv_enabled():
    return MV_MODE or ENABLE_MV


def run_stages(*steps):
    try:
        return RUNNER.run(*steps)
    except StageError as e:
        raise gr.Error(str(e))


def get_example_img_list():
    print('Loading example img list ...')
    return sorted(glob('./assets/example_images/**/*.png', recursive=True))


def get_example_txt_list():
    print('Loading example txt list ...')
    txt_list = list()
    for line in open('./assets/example_prompts.txt', encoding='utf-8'):
        txt_list.append(line.strip())
    return txt_list


def get_example_mv_list():
    print('Loading example mv list ...')
    mv_list = list()
    root = './assets/example_mv_images'
    for mv_dir in os.listdir(root):
        view_list = []
        for view in ['front', 'back', 'left', 'right']:
            path = os.path.join(root, mv_dir, f'{view}.png')
            if os.path.exists(path):
                view_list.append(path)
            else:
                view_list.append(None)
        mv_list.append(view_list)
    return mv_list


def randomize_seed_fn(seed: int, randomize_seed: bool) -> int:
    if randomize_seed:
        seed = random.randint(0, MAX_SEED)
    return seed


def build_model_viewer_html(save_folder, height=660, width=790, textured=False):
    # Remove first folder from path to make relative path
    if textured:
        related_path = f"./textured_mesh.glb"
        template_name = './assets/modelviewer-textured-template.html'
        output_html_path = os.path.join(save_folder, f'textured_mesh.html')
    else:
        related_path = f"./white_mesh.glb"
        template_name = './assets/modelviewer-template.html'
        output_html_path = os.path.join(save_folder, f'white_mesh.html')
    offset = 50 if textured else 10
    with open(os.path.join(CURRENT_DIR, template_name), 'r', encoding='utf-8') as f:
        template_html = f.read()

    with open(output_html_path, 'w', encoding='utf-8') as f:
        template_html = template_html.replace('#height#', f'{height - offset}')
        template_html = template_html.replace('#width#', f'{width}')
        template_html = template_html.replace('#src#', f'{related_path}/')
        f.write(template_html)

    rel_path = os.path.relpath(output_html_path, SAVE_DIR)
    iframe_tag = f'<iframe src="/static/{rel_path}" height="{height}" width="100%" frameborder="0"></iframe>'
    print(
        f'Find html file {output_html_path}, {os.path.exists(output_html_path)}, relative HTML path is /static/{rel_path}')

    return f"""
        <div style='height: {height}; width: 100%;'>
        {iframe_tag}
        </div>
    """


def _validate_shape_inputs(caption, image, mv_image_front, mv_image_back, mv_image_left, mv_image_right):
    """Check generation inputs without side effects; return (views, from_text)."""
    views = {'front': mv_image_front, 'back': mv_image_back, 'left': mv_image_left, 'right': mv_image_right}
    views = {k: v for k, v in views.items() if v is not None}
    if views and not _mv_enabled():
        raise gr.Error("Multi-view needs --enable_mv (or launch with --model_path tencent/Hunyuan3D-2mv).")
    if MV_MODE and not views:
        raise gr.Error("Please provide at least one view image.")
    if not views and image is None and not caption:
        raise gr.Error("Please provide either a caption or an image, or use the MultiView tab.")
    from_text = not views and image is None
    if from_text and not args.enable_t23d:
        raise gr.Error("Text to 3D is disabled. Please enable it with `python gradio_app.py --enable_t23d`.")
    return views, from_text


def _prepare_shape(
    caption, image, mv_image_front, mv_image_back, mv_image_left, mv_image_right,
    steps, guidance_scale, seed, octree_resolution, check_box_rembg, num_chunks, randomize_seed,
):
    """Create a job folder holding the inputs; return it with the stage steps and stats."""
    views, from_text = _validate_shape_inputs(
        caption, image, mv_image_front, mv_image_back, mv_image_left, mv_image_right)

    stage = 'multi' if views else 'single'
    seed = int(randomize_seed_fn(seed, randomize_seed))
    params = {
        'caption': caption,
        'steps': int(steps),
        'guidance_scale': float(guidance_scale),
        'seed': seed,
        'octree_resolution': int(octree_resolution),
        'check_box_rembg': bool(check_box_rembg),
        'num_chunks': int(num_chunks),
    }
    folder = new_job(SAVE_DIR, kind=stage, params=params)
    images = {}
    for view, img in (views or {'front': image}).items():
        images[view] = os.path.join(folder, f'input_{view}.png')
        if img is not None:
            img.save(images[view])
    update_manifest(folder, inputs={view: os.path.basename(path) for view, path in images.items()})

    plan = []
    if from_text:
        plan.append(('text', 'text2image', dict(folder=folder, caption=caption)))
    plan.append((stage, 'shape', dict(
        folder=folder, images=images, force_rembg=params['check_box_rembg'] or from_text,
        steps=params['steps'], guidance_scale=params['guidance_scale'], seed=seed,
        octree_resolution=params['octree_resolution'], num_chunks=params['num_chunks'])))

    stats = {
        'model': {
            'shapegen': (f"{CONFIG['mv_model_path']}/{CONFIG['mv_subfolder']}" if views
                         else f'{args.model_path}/{args.subfolder}'),
            'texgen': f'{args.texgen_model_path}/{args.texgen_subfolder}',
        },
        'params': params,
    }
    return folder, plan, stats, seed


def _finish_stats(folder, stats, results, start_time):
    """Merge what the stages reported into the stats shown in the UI and the manifest."""
    stats['time'] = {}
    for result in results:
        for key, seconds in result['time'].items():
            stats['time'][key] = stats['time'].get(key, 0) + seconds
    stats['time']['total'] = time.time() - start_time
    update_manifest(folder, stats=stats)


def generation_all(
    caption=None,
    image=None,
    mv_image_front=None,
    mv_image_back=None,
    mv_image_left=None,
    mv_image_right=None,
    steps=50,
    guidance_scale=7.5,
    seed=1234,
    octree_resolution=256,
    check_box_rembg=False,
    num_chunks=200000,
    randomize_seed: bool = False,
):
    start_time = time.time()
    if not HAS_TEXTUREGEN:
        raise gr.Error("Texture generation is disabled (--disable_tex).")
    folder, plan, stats, seed = _prepare_shape(
        caption, image, mv_image_front, mv_image_back, mv_image_left, mv_image_right,
        steps, guidance_scale, seed, octree_resolution, check_box_rembg, num_chunks, randomize_seed)
    results = run_stages(*plan, ('texture', 'texture', dict(folder=folder, stats=stats)))
    shape, textured = results[-2:]
    stats['number_of_faces'] = shape['number_of_faces']
    stats['number_of_vertices'] = shape['number_of_vertices']
    _finish_stats(folder, stats, results, start_time)
    return (
        gr.update(value=shape['mesh']),
        gr.update(value=textured['mesh']),
        build_model_viewer_html(folder, height=HTML_HEIGHT, width=HTML_WIDTH, textured=True),
        stats,
        seed,
    )


def shape_generation(
    caption=None,
    image=None,
    mv_image_front=None,
    mv_image_back=None,
    mv_image_left=None,
    mv_image_right=None,
    steps=50,
    guidance_scale=7.5,
    seed=1234,
    octree_resolution=256,
    check_box_rembg=False,
    num_chunks=200000,
    randomize_seed: bool = False,
):
    start_time = time.time()
    folder, plan, stats, seed = _prepare_shape(
        caption, image, mv_image_front, mv_image_back, mv_image_left, mv_image_right,
        steps, guidance_scale, seed, octree_resolution, check_box_rembg, num_chunks, randomize_seed)
    results = run_stages(*plan)
    stats['number_of_faces'] = results[-1]['number_of_faces']
    stats['number_of_vertices'] = results[-1]['number_of_vertices']
    _finish_stats(folder, stats, results, start_time)
    return (
        gr.update(value=results[-1]['mesh']),
        build_model_viewer_html(folder, height=HTML_HEIGHT, width=HTML_WIDTH),
        stats,
        seed,
    )


def list_white_meshes():
    meshes = sorted(Path(SAVE_DIR).glob("*/white_mesh.glb"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [(f"{p.parent.name[:8]} · {datetime.datetime.fromtimestamp(p.stat().st_mtime):%m-%d %H:%M}", str(p))
            for p in meshes]


def refresh_meshes(mesh_file=None):
    choices = list_white_meshes()
    value = choices[0][1] if choices else None
    return gr.update(choices=choices, value=value), gr.update(value=mesh_file or value)


def _preview_mesh(mesh_file, cache_mesh):
    """Show the selected white mesh in the viewer before texturing."""
    return gr.update(value=mesh_file or cache_mesh)


def texture_generation(mesh_file, cache_mesh, front, back, left, right, text_prompt="", t2i_steps=25):
    """Texture an uploaded or previously generated mesh.

    A non-empty text prompt takes precedence over the image prompts: a
    front image is generated from it (text2image stage) and used alone.
    """
    start_time = time.time()
    src = mesh_file or cache_mesh
    if not src:
        raise gr.Error("Choose a recent white mesh or upload a GLB.")
    text_prompt = (text_prompt or "").strip()
    if text_prompt:
        if not args.enable_t23d:
            raise gr.Error("Text prompts are disabled. Please enable them with `python gradio_app.py --enable_t23d`.")
    elif front is None:
        raise gr.Error("A front image is required for texturing, or enter a text prompt.")
    reduced = Path(src).with_name('reduced_mesh.glb')
    mesh = str(reduced) if not mesh_file and reduced.exists() else src

    folder = new_job(SAVE_DIR, kind='texture', source_mesh=str(src))
    if text_prompt:
        images = {'front': str(Path(folder) / 'input_front.png')}
        plan = [('text', 'text2image', dict(folder=folder, caption=text_prompt, steps=int(t2i_steps))),
                ('texture', 'texture', dict(folder=folder, mesh=os.path.abspath(mesh), images=images))]
    else:
        images = {}
        for view, img in (('front', front), ('back', back), ('left', left), ('right', right)):
            if img is not None:
                images[view] = os.path.join(folder, f'input_{view}.png')
                img.save(images[view])
        plan = [('texture', 'texture', dict(folder=folder, mesh=os.path.abspath(mesh), images=images))]
    update_manifest(folder, inputs={view: os.path.basename(path) for view, path in images.items()})

    results = run_stages(*plan)
    result = results[-1]
    stats = {
        'source_mesh': str(src),
        'num_prompt_images': len(images),
        'number_of_faces': result['number_of_faces'],
        'number_of_vertices': result['number_of_vertices'],
    }
    _finish_stats(folder, stats, results, start_time)
    return result['mesh'], result['mesh'], stats


def _validate_textures_inputs(mesh_path, tab, caption, image, mv_image_front, mv_image_back, mv_image_left, mv_image_right):
    if not HAS_TEXTUREGEN:
        raise gr.Error("Texture generation is disabled (--disable_tex).")
    if not mesh_path:
        raise gr.Error("Generate a shape first, then texture it.")
    if tab == 'tab_txt_prompt':
        if not args.enable_t23d:
            raise gr.Error("Text prompts are disabled. Please enable them with `python gradio_app.py --enable_t23d`.")
        if not caption:
            raise gr.Error("Enter a text prompt to texture from.")
    elif tab == 'tab_mv_prompt' or (image is None and any([mv_image_front, mv_image_back, mv_image_left, mv_image_right])):
        if not _mv_enabled():
            raise gr.Error("Multi-view needs --enable_mv (or launch with --model_path tencent/Hunyuan3D-2mv).")
        if not any([mv_image_front, mv_image_back, mv_image_left, mv_image_right]):
            raise gr.Error("Provide at least one view image to texture from.")
    elif image is None:
        raise gr.Error("Provide an image to texture from.")


def textures_generation(mesh_path, tab, caption, image, mv_image_front, mv_image_back, mv_image_left, mv_image_right):
    """Texture the mesh currently displayed, prompting from the active tab.

    Prompt source follows the selected prompt tab: text (via the text2image
    stage), single image, or the supplied multi-view images. The shape is
    never regenerated here; use Gen Shape for a new mesh.
    """
    start = time.time()
    _validate_textures_inputs(mesh_path, tab, caption, image,
                              mv_image_front, mv_image_back, mv_image_left, mv_image_right)
    src = Path(mesh_path)
    reduced = src.with_name('reduced_mesh.glb')
    mesh = str(reduced) if reduced.exists() else str(src)
    folder = new_job(SAVE_DIR, kind='texture', source_mesh=str(src))
    plan = []
    if tab == 'tab_txt_prompt':
        plan.append(('text', 'text2image', dict(folder=folder, caption=caption)))
        images = {'front': str(Path(folder) / 'input_front.png')}
    elif tab == 'tab_mv_prompt' or (image is None and any([mv_image_front, mv_image_back, mv_image_left, mv_image_right])):
        images = {}
        for view, img in (('front', mv_image_front), ('back', mv_image_back),
                          ('left', mv_image_left), ('right', mv_image_right)):
            if img is not None:
                images[view] = os.path.join(folder, f'input_{view}.png')
                img.save(images[view])
    else:
        images = {'front': os.path.join(folder, 'input_front.png')}
        image.save(images['front'])
    update_manifest(folder, inputs={view: os.path.basename(path) for view, path in images.items()})
    plan.append(('texture', 'texture', dict(folder=folder, mesh=os.path.abspath(mesh), images=images)))
    results = run_stages(*plan)
    result = results[-1]
    stats = {
        'source_mesh': str(src),
        'num_prompt_images': len(images),
        'number_of_faces': result['number_of_faces'],
        'number_of_vertices': result['number_of_vertices'],
    }
    _finish_stats(folder, stats, results, start)
    return (
        gr.update(value=result['mesh']),
        build_model_viewer_html(folder, height=HTML_HEIGHT, width=HTML_WIDTH, textured=True),
        stats,
        gr.update(interactive=True),
        gr.update(interactive=True),
    )


def build_texture_app():
    choices = list_white_meshes()
    with gr.Blocks(theme=gr.themes.Base(), title='Hunyuan3D-2 Texturing', analytics_enabled=False) as demo:
        gr.Markdown("Pick a mesh generated earlier, or upload a GLB, add a front image (back/left/right are "
                    "optional extra prompts) and generate the textured mesh.")
        with gr.Row():
            with gr.Column(scale=1):
                cache_mesh = gr.Dropdown(label="Recent white mesh", choices=choices,
                                         value=choices[0][1] if choices else None)
                refresh_btn = gr.Button(value="Refresh list", min_width=100)
                mesh_file = gr.File(label="...or upload a white-mesh GLB", file_types=[".glb"], type="filepath")
                text_prompt = gr.Textbox(label="Text prompt (optional)", lines=2,
                                         placeholder="e.g. a mossy stone golem, studio photo",
                                         info="If set, an image is generated from this text and used as the front prompt instead of the images below.")
                t2i_steps = gr.Slider(minimum=10, maximum=50, value=25, step=1,
                                      label="Text-to-image steps",
                                      info="Steps for the text2image stage when a text prompt is set (25 is the HunyuanDiT default).")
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
        refresh_btn.click(refresh_meshes, inputs=[mesh_file], outputs=[cache_mesh, viewer])
        mesh_file.change(_preview_mesh, inputs=[mesh_file, cache_mesh], outputs=[viewer])
        cache_mesh.change(_preview_mesh, inputs=[mesh_file, cache_mesh], outputs=[viewer])
        btn.click(
            texture_generation,
            inputs=[mesh_file, cache_mesh, front, back, left, right, text_prompt, t2i_steps],
            outputs=[viewer, file_out, stats],
        )
    return demo


def build_app():
    title = 'Hunyuan3D-2: High Resolution Textured 3D Assets Generation'
    if MV_MODE:
        title = 'Hunyuan3D-2mv: Image to 3D Generation with 1-4 Views'
    if 'mini' in args.subfolder:
        title = 'Hunyuan3D-2mini: Strong 0.6B Image to Shape Generator'
    if TURBO_MODE:
        title = title.replace(':', '-Turbo: Fast ')

    title_html = f"""
    <div style="font-size: 2em; font-weight: bold; text-align: center; margin-bottom: 5px">

    {title}
    </div>
    <div align="center">
    Tencent Hunyuan3D Team
    </div>
    <div align="center">
      <a href="https://github.com/tencent/Hunyuan3D-2">Github</a> &ensp; 
      <a href="http://3d-models.hunyuan.tencent.com">Homepage</a> &ensp;
      <a href="https://3d.hunyuan.tencent.com">Hunyuan3D Studio</a> &ensp;
      <a href="#">Technical Report</a> &ensp;
      <a href="https://huggingface.co/Tencent/Hunyuan3D-2"> Pretrained Models</a> &ensp;
    </div>
    """
    with gr.Blocks(theme=gr.themes.Base(), title='Hunyuan-3D-2.0', analytics_enabled=False, css=CUSTOM_CSS) as demo:
        gr.HTML(title_html)

        with gr.Row():
            with gr.Column(scale=3):
                # Gradio 6 rejects a Tabs object as an event input; track
                # the selected prompt tab in a State via select events.
                prompt_tab_state = gr.State('tab_img_prompt')
                with gr.Tabs(selected='tab_img_prompt') as tabs_prompt:
                    with gr.Tab('Image Prompt', id='tab_img_prompt', visible=not MV_MODE) as tab_ip:
                        image = gr.Image(label='Image', type='pil', image_mode='RGBA', height=290)

                    with gr.Tab('Text Prompt', id='tab_txt_prompt', visible=HAS_T2I and not MV_MODE) as tab_tp:
                        caption = gr.Textbox(label='Text Prompt',
                                             placeholder='HunyuanDiT will be used to generate image.',
                                             info='Example: A 3D model of a cute cat, white background')
                    with gr.Tab('MultiView Prompt', id='tab_mv_prompt', visible=_mv_enabled()) as tab_mv:
                        # gr.Label('Please upload at least one front image.')
                        with gr.Row():
                            mv_image_front = gr.Image(label='Front', type='pil', image_mode='RGBA', height=140,
                                                      min_width=100, elem_classes='mv-image')
                            mv_image_back = gr.Image(label='Back', type='pil', image_mode='RGBA', height=140,
                                                     min_width=100, elem_classes='mv-image')
                        with gr.Row():
                            mv_image_left = gr.Image(label='Left', type='pil', image_mode='RGBA', height=140,
                                                     min_width=100, elem_classes='mv-image')
                            mv_image_right = gr.Image(label='Right', type='pil', image_mode='RGBA', height=140,
                                                      min_width=100, elem_classes='mv-image')

                tab_ip.select(lambda: 'tab_img_prompt', outputs=[prompt_tab_state])
                tab_tp.select(lambda: 'tab_txt_prompt', outputs=[prompt_tab_state])
                tab_mv.select(lambda: 'tab_mv_prompt', outputs=[prompt_tab_state])

                with gr.Row():
                    btn = gr.Button(value='Gen Shape', variant='primary', min_width=100)
                    btn_all = gr.Button(value='Gen Textures',
                                        variant='primary',
                                        visible=HAS_TEXTUREGEN,
                                        interactive=False,
                                        min_width=100)

                with gr.Group():
                    file_out = gr.File(label="File", visible=False)
                    file_out2 = gr.File(label="File", visible=False)

                with gr.Tabs(selected='tab_options' if TURBO_MODE else 'tab_export'):
                    with gr.Tab("Options", id='tab_options', visible=TURBO_MODE):
                        gen_mode = gr.Radio(label='Generation Mode',
                                            info='Recommendation: Turbo for most cases, Fast for very complex cases, Standard seldom use.',
                                            choices=['Turbo', 'Fast', 'Standard'], value='Turbo')
                        decode_mode = gr.Radio(label='Decoding Mode',
                                               info='The resolution for exporting mesh from generated vectset',
                                               choices=['Low', 'Standard', 'High'],
                                               value='Standard')
                    with gr.Tab('Advanced Options', id='tab_advanced_options'):
                        with gr.Row():
                            check_box_rembg = gr.Checkbox(value=True, label='Remove Background', min_width=100)
                            randomize_seed = gr.Checkbox(label="Randomize seed", value=True, min_width=100)
                        seed = gr.Slider(
                            label="Seed",
                            minimum=0,
                            maximum=MAX_SEED,
                            step=1,
                            value=1234,
                            min_width=100,
                        )
                        with gr.Row():
                            num_steps = gr.Slider(maximum=100,
                                                  minimum=1,
                                                  value=5 if 'turbo' in args.subfolder else 30,
                                                  step=1, label='Inference Steps')
                            octree_resolution = gr.Slider(maximum=512, minimum=16, value=256, label='Octree Resolution')
                        with gr.Row():
                            cfg_scale = gr.Number(value=5.0, label='Guidance Scale', min_width=100)
                            num_chunks = gr.Slider(maximum=5000000, minimum=1000, value=8000,
                                                   label='Number of Chunks', min_width=100)
                    with gr.Tab("Export", id='tab_export'):
                        with gr.Row():
                            file_type = gr.Dropdown(label='File Type', choices=SUPPORTED_FORMATS,
                                                    value='glb', min_width=100)
                            reduce_face = gr.Checkbox(label='Simplify Mesh', value=False, min_width=100)
                            export_texture = gr.Checkbox(label='Include Texture', value=False,
                                                         visible=False, min_width=100)
                        target_face_num = gr.Slider(maximum=1000000, minimum=100, value=10000,
                                                    label='Target Face Number')
                        with gr.Row():
                            confirm_export = gr.Button(value="Transform", min_width=100)
                            file_export = gr.DownloadButton(label="Download", variant='primary',
                                                            interactive=False, min_width=100)

            with gr.Column(scale=6):
                with gr.Tabs(selected='gen_mesh_panel') as tabs_output:
                    with gr.Tab('Generated Mesh', id='gen_mesh_panel'):
                        html_gen_mesh = gr.HTML(HTML_OUTPUT_PLACEHOLDER, label='Output')
                    with gr.Tab('Exporting Mesh', id='export_mesh_panel'):
                        html_export_mesh = gr.HTML(HTML_OUTPUT_PLACEHOLDER, label='Output')
                    with gr.Tab('Mesh Statistic', id='stats_panel'):
                        stats = gr.Json({}, label='Mesh Stats')

            with gr.Column(scale=3 if MV_MODE else 2):
                with gr.Tabs(selected='tab_img_gallery') as gallery:
                    with gr.Tab('Image to 3D Gallery', id='tab_img_gallery', visible=not MV_MODE) as tab_gi:
                        with gr.Row():
                            gr.Examples(examples=example_is, inputs=[image],
                                        label=None, examples_per_page=18)

                    with gr.Tab('Text to 3D Gallery', id='tab_txt_gallery', visible=HAS_T2I and not MV_MODE) as tab_gt:
                        with gr.Row():
                            gr.Examples(examples=example_ts, inputs=[caption],
                                        label=None, examples_per_page=18)
                    with gr.Tab('MultiView to 3D Gallery', id='tab_mv_gallery', visible=_mv_enabled()) as tab_mv:
                        with gr.Row():
                            gr.Examples(examples=example_mvs,
                                        inputs=[mv_image_front, mv_image_back, mv_image_left, mv_image_right],
                                        label=None, examples_per_page=6)

        gr.HTML(f"""
        <div align="center">
        Activated Model - Shape Generation ({args.model_path}/{args.subfolder}) ; Texture Generation ({args.texgen_model_path if HAS_TEXTUREGEN else 'Disabled'})
        </div>
        """)
        if not args.enable_t23d:
            gr.HTML("""
            <div style="margin-top: 5px;"  align="center">
                <b>Warning: </b>
                Text to 3D is disable. To activate it, please run `python gradio_app.py --enable_t23d`.
            </div>
            """)

        tab_ip.select(fn=lambda: gr.update(selected='tab_img_gallery'), outputs=gallery)
        if HAS_T2I:
            tab_tp.select(fn=lambda: gr.update(selected='tab_txt_gallery'), outputs=gallery)
        if _mv_enabled():
            tab_mv.select(fn=lambda: gr.update(selected='tab_mv_gallery'), outputs=gallery)

        # Buttons lock while a generation runs. Gradio has no finally hook:
        # if the generation itself fails they stay locked until reload.
        # The lock handler validates inputs first, so bad inputs (the common
        # failure) raise before locking and leave the buttons as they were.
        def _lock_buttons(*inputs):
            _validate_shape_inputs(*inputs[:6])
            return gr.update(interactive=False), gr.update(interactive=False)

        def _gen_shape(*inputs):
            return (*shape_generation(*inputs), gr.update(interactive=True), gr.update(interactive=True))

        def _lock_textures(mesh_path, tab, *inputs):
            _validate_textures_inputs(mesh_path, tab, *inputs)
            return gr.update(interactive=False), gr.update(interactive=False)

        btn.click(
            _lock_buttons,
            inputs=[
                caption,
                image,
                mv_image_front,
                mv_image_back,
                mv_image_left,
                mv_image_right,
                num_steps,
                cfg_scale,
                seed,
                octree_resolution,
                check_box_rembg,
                num_chunks,
                randomize_seed,
            ],
            outputs=[btn, btn_all],
        ).then(
            _gen_shape,
            inputs=[
                caption,
                image,
                mv_image_front,
                mv_image_back,
                mv_image_left,
                mv_image_right,
                num_steps,
                cfg_scale,
                seed,
                octree_resolution,
                check_box_rembg,
                num_chunks,
                randomize_seed,
            ],
            outputs=[file_out, html_gen_mesh, stats, seed, btn, btn_all],
            api_name="shape_generation",
        ).then(
            lambda: (gr.update(visible=False, value=False), gr.update(interactive=True), gr.update(interactive=True),
                     gr.update(interactive=False)),
            outputs=[export_texture, reduce_face, confirm_export, file_export],
        ).then(
            lambda: gr.update(selected='gen_mesh_panel'),
            outputs=[tabs_output],
        )

        btn_all.click(
            _lock_textures,
            inputs=[file_out, prompt_tab_state, caption, image,
                    mv_image_front, mv_image_back, mv_image_left, mv_image_right],
            outputs=[btn, btn_all],
        ).then(
            textures_generation,
            inputs=[file_out, prompt_tab_state, caption, image,
                    mv_image_front, mv_image_back, mv_image_left, mv_image_right],
            outputs=[file_out2, html_gen_mesh, stats, btn, btn_all]
        ).then(
            lambda: (gr.update(visible=True, value=True), gr.update(interactive=False), gr.update(interactive=True),
                     gr.update(interactive=False)),
            outputs=[export_texture, reduce_face, confirm_export, file_export],
        ).then(
            lambda: gr.update(selected='gen_mesh_panel'),
            outputs=[tabs_output],
        )

        def on_gen_mode_change(value):
            if value == 'Turbo':
                return gr.update(value=5)
            elif value == 'Fast':
                return gr.update(value=10)
            else:
                return gr.update(value=30)

        gen_mode.change(on_gen_mode_change, inputs=[gen_mode], outputs=[num_steps])

        def on_decode_mode_change(value):
            if value == 'Low':
                return gr.update(value=196)
            elif value == 'Standard':
                return gr.update(value=256)
            else:
                return gr.update(value=384)

        decode_mode.change(on_decode_mode_change, inputs=[decode_mode], outputs=[octree_resolution])

        def on_export_click(file_out, file_out2, file_type, reduce_face, export_texture, target_face_num):
            if file_out is None:
                raise gr.Error('Please generate a mesh first.')

            print(f'exporting {file_out}')
            print(f'reduce face to {target_face_num}')
            folder = new_job(SAVE_DIR, kind='export')
            result, = run_stages((None, 'convert', dict(
                folder=folder, mesh=file_out2 if export_texture else file_out, file_type=file_type,
                textured=bool(export_texture), target_faces=int(target_face_num) if reduce_face else None)))
            path = result['file']
            model_viewer_html = build_model_viewer_html(folder, height=HTML_HEIGHT, width=HTML_WIDTH,
                                                        textured=bool(export_texture))
            print(f'export to {path}')
            return model_viewer_html, gr.update(value=path, interactive=True)

        confirm_export.click(
            lambda: gr.update(selected='export_mesh_panel'),
            outputs=[tabs_output],
        ).then(
            on_export_click,
            inputs=[file_out, file_out2, file_type, reduce_face, export_texture, target_face_num],
            outputs=[html_export_mesh, file_export]
        )

    return demo


def main(argv=None):
    global args, SAVE_DIR, CURRENT_DIR, MV_MODE, TURBO_MODE, ENABLE_MV, HAS_TEXTUREGEN, HAS_T2I, RUNNER, CONFIG
    global HTML_HEIGHT, HTML_WIDTH, HTML_OUTPUT_PLACEHOLDER, SUPPORTED_FORMATS, example_is, example_ts, example_mvs

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default='tencent/Hunyuan3D-2mini')
    parser.add_argument("--subfolder", type=str, default='hunyuan3d-dit-v2-mini-turbo')
    parser.add_argument("--texgen_model_path", type=str, default='tencent/Hunyuan3D-2')
    parser.add_argument('--texgen_subfolder', type=str, default='hunyuan3d-paint-v2-0',
                        help='Paint model (default). Standard is slower, but its side/back views carry detail; use hunyuan3d-paint-v2-0-turbo for the fast variant.')
    parser.add_argument('--texture_only', action='store_true',
                        help='Only show the tab that textures an existing mesh.')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--host', type=str, default='0.0.0.0')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--mc_algo', type=str, default='mc')
    parser.add_argument('--cache-path', type=str, default='gradio_cache')
    # Tabs are on by default: workers load lazily, so enabling a tab costs
    # nothing until first use (which downloads its weights then). The --no-
    # forms remain for constrained installs that must not offer them.
    parser.add_argument('--enable_t23d', action=argparse.BooleanOptionalAction, default=True,
                        help='Enable the Text Prompt tab (text-to-image in a worker '
                             'subprocess, loaded lazily on first use; weights download '
                             'then). Disable with --no-enable_t23d.')
    parser.add_argument('--enable_mv', action=argparse.BooleanOptionalAction, default=True,
                        help='Enable the MultiView tab alongside single-image/text '
                             '(default). Uses a second Hunyuan3D-2mv shape pipeline, '
                             'loaded lazily on first multi-view generation (weights '
                             'download then). Disable with --no-enable_mv.')
    parser.add_argument('--mv_model_path', type=str, default='tencent/Hunyuan3D-2mv')
    parser.add_argument('--mv_subfolder', type=str, default='hunyuan3d-dit-v2-mv',
                        help='Use hunyuan3d-dit-v2-mv-turbo for the fast (5-step) variant.')
    parser.add_argument('--disable_tex', action='store_true')
    parser.add_argument('--enable_flashvdm', action='store_true')
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--low_vram_mode', action='store_true',
                        help='Offload texture models to the CPU between uses: less VRAM, more RAM.')
    parser.add_argument('--texgen_view_weights', type=str, default='1,1,1,1,0.05,0.05',
        help='Bake weights for the 6 candidate views (front,left,back,right,top,bottom), comma-separated. Default is the tested 1,1,1,1,0.05,0.05 (angle falloff does the rest); upstream used 1,0.1,0.5,0.1,0.05,0.05.')
    args = parser.parse_args(argv)

    SAVE_DIR = os.path.abspath(args.cache_path)
    os.makedirs(SAVE_DIR, exist_ok=True)

    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    MV_MODE = 'mv' in args.model_path
    TURBO_MODE = 'turbo' in args.subfolder
    ENABLE_MV = args.enable_mv

    HTML_HEIGHT = 690 if MV_MODE else 650
    HTML_WIDTH = 500
    HTML_OUTPUT_PLACEHOLDER = f"""
    <div style='height: {650}px; width: 100%; border-radius: 8px; border-color: #e5e7eb; border-style: solid; border-width: 1px; display: flex; justify-content: center; align-items: center;'>
      <div style='text-align: center; font-size: 16px; color: #6b7280;'>
        <p style="color: #8d8d8d;">Welcome to Hunyuan3D!</p>
        <p style="color: #8d8d8d;">No mesh here.</p>
      </div>
    </div>
    """

    example_is = get_example_img_list()
    example_ts = get_example_txt_list()
    example_mvs = get_example_mv_list()

    SUPPORTED_FORMATS = ['glb', 'obj', 'ply', 'stl']

    HAS_TEXTUREGEN = not args.disable_tex
    HAS_T2I = True

    # Everything a worker needs to know; see lowram/worker.py.
    CONFIG = {key: getattr(args, key) for key in (
        'model_path', 'subfolder', 'mv_model_path', 'mv_subfolder', 'texgen_model_path', 'texgen_subfolder',
        'device', 'mc_algo', 'enable_flashvdm', 'compile', 'low_vram_mode')}
    CONFIG['t2i_model_path'] = 'Tencent-Hunyuan/HunyuanDiT-v1.1-Diffusers-Distilled'
    if args.texgen_view_weights:
        CONFIG['texgen_view_weights'] = [float(w) for w in args.texgen_view_weights.split(',')]
        if len(CONFIG['texgen_view_weights']) != 6:
            parser.error('--texgen_view_weights needs 6 comma-separated numbers')
    if MV_MODE:  # a pure multi-view launch: the main model is the multi-view one
        CONFIG['mv_model_path'], CONFIG['mv_subfolder'] = args.model_path, args.subfolder
    RUNNER = StageRunner(CONFIG)

    # https://discuss.huggingface.co/t/how-to-serve-an-html-file/33921/2
    # create a FastAPI app
    app = FastAPI()
    # create a static directory to store the static files
    static_dir = Path(SAVE_DIR).absolute()
    static_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=static_dir, html=True), name="static")
    shutil.copytree('./assets/env_maps', os.path.join(static_dir, 'env_maps'), dirs_exist_ok=True)

    if args.texture_only:
        demo = build_texture_app()
    elif HAS_TEXTUREGEN:
        demo = gr.TabbedInterface([build_app(), build_texture_app()], ['Generate', 'Texture a Mesh'],
                                  title='Hunyuan-3D-2.0', analytics_enabled=False)
    else:
        demo = build_app()
    app = gr.mount_gradio_app(app, demo, path="/", allowed_paths=[SAVE_DIR])
    try:
        uvicorn.run(app, host=args.host, port=args.port, workers=1, timeout_graceful_shutdown=3)
    finally:
        RUNNER.close()


if __name__ == '__main__':
    main()
