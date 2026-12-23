#!/usr/bin/env python
"""Batch-generate textured assets from a list of text prompts.

Reads a spec file: optional `key = value` settings at the top (they apply
to the whole file), then one text prompt per line. For each prompt it
runs the same stages as the app's text flow -- text2image, shape,
texture (prompted by that same image), export -- through the lowram
worker queue, so it works with --low-vram on small GPUs.

Example spec:

    steps = 10
    text_steps = 25
    octree_resolution = 128
    target_faces = 20000

    a pine tree on a small grassy mound
    a mossy stone golem
    # a commented-out prompt

Settings (with defaults): steps=10 (shape inference steps),
text_steps=25, octree_resolution=256, target_faces=10000 (export;
0 = no reduction), seed=0 (asset i uses seed+i), guidance_scale=5.0,
num_chunks=8000.

Each asset gets a folder <out-dir>/NNN_<slug>/ with its intermediates
and final textured_mesh.<format>; finished files are also copied to
<out-dir>/NNN_<slug>.<format>. A batch_summary.json tracks every
prompt's status. Re-running skips stages whose outputs already exist,
so an interrupted batch resumes where it stopped; failures are logged
and the batch moves on.

Usage:
    python tools/batch_text_assets.py assets.txt --out-dir /srv/assets --low-vram
"""
import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lowram.jobs import StageError, StageRunner  # noqa: E402

DEFAULTS = {
    'steps': 10,
    'text_steps': 25,
    'octree_resolution': 256,
    'target_faces': 10000,
    'seed': 0,
    'guidance_scale': 5.0,
    'num_chunks': 8000,  # the UI slider default; large values OOM small cards at mesh decode
}
INT_KEYS = {'steps', 'text_steps', 'octree_resolution', 'target_faces', 'seed', 'num_chunks'}


def parse_spec(path):
    settings = dict(DEFAULTS)
    prompts = []
    seen_prompt = False
    for raw in Path(path).read_text(encoding='utf-8').splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        m = None if seen_prompt else re.match(r'^([a-z_]+)\s*[=:]\s*(.+)$', line)
        if m and m.group(1) in DEFAULTS:
            key, value = m.group(1), m.group(2).strip()
            settings[key] = int(value) if key in INT_KEYS else float(value)
        elif m and not seen_prompt:
            print(f'warning: unknown setting {m.group(1)!r}, treating line as a prompt', file=sys.stderr)
            prompts.append(line)
            seen_prompt = True
        else:
            prompts.append(line)
            seen_prompt = True
    return settings, prompts


def slugify(prompt, limit=48):
    slug = re.sub(r'[^a-z0-9]+', '_', prompt.lower()).strip('_')[:limit].strip('_')
    return slug or 'asset'


def build_config(low_vram):
    # Same defaults as gradio_app's launch.
    return {
        'model_path': 'tencent/Hunyuan3D-2mini', 'subfolder': 'hunyuan3d-dit-v2-mini-turbo',
        'mv_model_path': 'tencent/Hunyuan3D-2mv', 'mv_subfolder': 'hunyuan3d-dit-v2-mv',
        'texgen_model_path': 'tencent/Hunyuan3D-2', 'texgen_subfolder': 'hunyuan3d-paint-v2-0',
        'texgen_view_weights': [1, 1, 1, 1, 0.05, 0.05],
        't2i_model_path': 'Tencent-Hunyuan/HunyuanDiT-v1.1-Diffusers-Distilled',
        'device': 'cuda', 'mc_algo': 'mc', 'enable_flashvdm': False, 'compile': False,
        'low_vram_mode': low_vram,
    }


def run_asset(runner, folder, prompt, settings, out_format):
    """Run any stages whose outputs are missing; return (final_file, times)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'prompt.txt').write_text(prompt + '\n', encoding='utf-8')
    times = {}
    image = folder / 'input_front.png'

    if not image.exists():
        result, = runner.run(('text', 'text2image', dict(
            folder=str(folder), caption=prompt, steps=settings['text_steps'])))
        times.update(result.get('time', {}))

    if not (folder / 'reduced_mesh.glb').exists():
        result, = runner.run(('single', 'shape', dict(
            folder=str(folder), images={'front': str(image)}, force_rembg=True,
            steps=settings['steps'], guidance_scale=settings['guidance_scale'],
            seed=settings['seed'], octree_resolution=settings['octree_resolution'],
            num_chunks=settings['num_chunks'])))
        times.update(result.get('time', {}))

    textured = folder / 'textured_mesh.glb'
    if not textured.exists():
        result, = runner.run(('texture', 'texture', dict(folder=str(folder))))
        times.update(result.get('time', {}))

    result, = runner.run((None, 'convert', dict(
        folder=str(folder), mesh=str(textured), file_type=out_format,
        textured=True, target_faces=settings['target_faces'] or None)))
    return result['file'], times


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('spec', help='Text file: optional settings, then one prompt per line')
    parser.add_argument('--out-dir', default='batch_out')
    parser.add_argument('--low-vram', action='store_true', help='CPU-staged loading + offload (for small GPUs)')
    parser.add_argument('--format', default='glb', help='Export format (glb, obj, ...)')
    parser.add_argument('--limit', type=int, help='Only process the first N prompts')
    parser.add_argument('--dry-run', action='store_true', help='Print the parsed plan and exit')
    args = parser.parse_args()

    settings, prompts = parse_spec(args.spec)
    if args.limit:
        prompts = prompts[:args.limit]
    if not prompts:
        parser.error('no prompts found in spec file')
    out_dir = Path(args.out_dir)
    print(f'{len(prompts)} prompt(s); settings: {settings}')
    if args.dry_run:
        for i, prompt in enumerate(prompts):
            folder = out_dir / f'{i + 1:03d}_{slugify(prompt)}'
            print(f'  {folder}: {prompt!r} (seed {settings["seed"] + i})')
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / 'batch_summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.exists() else {}
    log_path = out_dir / 'batch.log'

    def log(msg):
        line = f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg}'
        print(line, flush=True)
        with open(log_path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')

    runner = StageRunner(build_config(args.low_vram))
    done = failed = skipped = 0
    try:
        for i, prompt in enumerate(prompts):
            name = f'{i + 1:03d}_{slugify(prompt)}'
            folder = out_dir / name
            final_top = out_dir / f'{name}.{args.format}'
            if summary.get(prompt, {}).get('status') == 'done' and final_top.exists():
                skipped += 1
                log(f'{name}: already done, skipping')
                continue
            settings_i = dict(settings, seed=settings['seed'] + i)
            start = time.time()
            try:
                final_file, times = run_asset(runner, folder, prompt, settings_i, args.format)
                shutil.copyfile(final_file, final_top)
                summary[prompt] = {'status': 'done', 'folder': name,
                                   'file': str(final_top), 'seconds': round(time.time() - start),
                                   'stages': times}
                done += 1
                log(f'{name}: done in {time.time() - start:.0f}s -> {final_top}')
            except StageError as e:
                summary[prompt] = {'status': 'failed', 'folder': name, 'error': str(e),
                                   'seconds': round(time.time() - start)}
                failed += 1
                log(f'{name}: FAILED ({e}); continuing with next prompt')
            summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    finally:
        runner.close()
    log(f'batch finished: {done} done, {failed} failed, {skipped} skipped; see {summary_path}')


if __name__ == '__main__':
    main()
