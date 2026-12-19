#!/usr/bin/env python
"""Compare turbo vs standard paint on the same mesh and prompt views.

Runs one paint configuration per subprocess (so VRAM is fully released
between models, like the app workers), with the paint debug dump enabled
per run, so the generated candidate views can be compared directly:

    <out>/turbo/genview_1_az90_el0.png     (left view, turbo)
    <out>/standard/genview_1_az90_el0.png  (left view, standard)

If the standard left/right views have real detail that turbo's lack, the
flat sides are a turbo-model problem; if both are washed, the reference
views are not steering generation. Either way, --weights controls what
the bake then does with whatever was generated.

Usage:
    python tools/compare_paint_views.py --mesh white.glb \
        --front f.png --left l.png --back b.png --right r.png \
        --out-dir /tmp/paint_compare --low-vram

Note: turbo takes ~15 min on an 11 GiB card; standard runs 30 diffusion
steps and is several times slower.
"""
import argparse
import json
import os
import subprocess
import sys

WEIGHT_PRESETS = {
    'default': None,  # upstream front-heavy: [1, 0.1, 0.5, 0.1, 0.05, 0.05]
    'equal': [1, 0.5, 0.5, 0.5, 0.05, 0.05],
}


def parse_weights(spec):
    if spec in WEIGHT_PRESETS:
        return WEIGHT_PRESETS[spec]
    weights = [float(w) for w in spec.split(',')]
    if len(weights) != 6:
        raise ValueError('weights need 6 comma-separated numbers')
    return weights


def prompt_paths(args):
    # MultiView order everywhere in this codebase: front, left, back, right.
    return [p for p in (args.front, args.left, args.back, args.right) if p]


def run_single(args, subfolder):
    # Imported here so --help and the orchestrator stay light.
    import trimesh
    from PIL import Image
    from hy3dgen.texgen import Hunyuan3DPaintPipeline

    tag = 'turbo' if 'turbo' in subfolder else 'standard'
    os.makedirs(args.out_dir, exist_ok=True)
    pipe = Hunyuan3DPaintPipeline.from_pretrained(
        args.texgen_model_path, subfolder=subfolder,
        view_weights=parse_weights(args.weights))
    if args.low_vram:
        pipe.enable_model_cpu_offload()
    mesh = trimesh.load(args.mesh)
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    prompts = [Image.open(p).convert('RGB') for p in prompt_paths(args)]
    textured = pipe(mesh, prompts)
    out = os.path.join(args.out_dir, f'{tag}_textured.glb')
    textured.export(out)
    manifest = {'subfolder': subfolder, 'weights': parse_weights(args.weights),
                'mesh': args.mesh, 'prompts': prompt_paths(args), 'output': out}
    with open(os.path.join(args.out_dir, f'{tag}_manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=1)
    print(f'DONE {tag}: {out}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mesh', required=True)
    parser.add_argument('--front', required=True)
    parser.add_argument('--left')
    parser.add_argument('--back')
    parser.add_argument('--right')
    parser.add_argument('--out-dir', default='paint_compare_out')
    parser.add_argument('--texgen-model-path', default='tencent/Hunyuan3D-2')
    parser.add_argument('--weights', default='equal',
                        help="'default', 'equal', or 6 comma-separated numbers (front,left,back,right,top,bottom)")
    parser.add_argument('--models', default='turbo,standard',
                        help='Comma-separated subset of turbo,standard')
    parser.add_argument('--low-vram', action='store_true')
    parser.add_argument('--single', help=argparse.SUPPRESS)  # internal: one model, this process
    args = parser.parse_args()

    if args.single:
        run_single(args, args.single)
        return

    subfolders = {'turbo': 'hunyuan3d-paint-v2-0-turbo', 'standard': 'hunyuan3d-paint-v2-0'}
    root = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(root)
    for name in [m.strip() for m in args.models.split(',') if m.strip()]:
        if name not in subfolders:
            parser.error(f'unknown model {name!r} (turbo|standard)')
        tag = name
        debug_dir = os.path.join(os.path.abspath(args.out_dir), tag)
        os.makedirs(debug_dir, exist_ok=True)
        env = dict(os.environ, HUNYUAN_PAINT_DEBUG_DIR=debug_dir,
                   PYTHONPATH=repo + os.pathsep + os.environ.get('PYTHONPATH', ''))
        cmd = [sys.executable, os.path.abspath(__file__), '--single', subfolders[name],
               '--mesh', args.mesh, '--front', args.front, '--out-dir', args.out_dir,
               '--texgen-model-path', args.texgen_model_path, '--weights', args.weights]
        for opt in ('left', 'back', 'right'):
            if getattr(args, opt):
                cmd += [f'--{opt}', getattr(args, opt)]
        if args.low_vram:
            cmd.append('--low-vram')
        print(f'=== painting with {name} ({subfolders[name]}), debug views in {debug_dir} ===', flush=True)
        rc = subprocess.run(cmd, env=env).returncode
        if rc != 0:
            print(f'{name} run failed (exit {rc}); stopping', flush=True)
            sys.exit(rc)
    print('Compare generated side views, e.g.:')
    print(f"  {args.out_dir}/turbo/genview_1_az90_el0.png  vs  {args.out_dir}/standard/genview_1_az90_el0.png")
    print(f"  {args.out_dir}/turbo/genview_3_az270_el0.png vs  {args.out_dir}/standard/genview_3_az270_el0.png")


if __name__ == '__main__':
    main()
