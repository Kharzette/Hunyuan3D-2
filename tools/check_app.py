"""Drive a running app through gradio_client and check every mesh it returns.

    python tools/check_app.py --url http://127.0.0.1:8080 --pid <app pid> --rounds 2

Each round runs single-view shape, multi-view shape and shape+texture, then
textures the multi-view mesh through the "Texture a Mesh" tab. The app must be
started with --enable_mv. With --pid it also prints the app's own RSS and its
worker processes after every step, and fails if more than one worker is alive.
"""
import argparse
import os
import sys
import time

import numpy as np
import trimesh
from gradio_client import Client, handle_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure import rss, tree  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--url', default='http://127.0.0.1:8080')
ap.add_argument('--pid', type=int)
ap.add_argument('--rounds', type=int, default=2)
a = ap.parse_args()

client = Client(a.url, verbose=False)
failures = []


def path_of(value):
    return value['value'] if isinstance(value, dict) else value


def workers():
    found = []
    for pid in tree(a.pid)[1:]:
        try:
            cmd = open(f'/proc/{pid}/cmdline').read().split('\0')
        except OSError:
            continue
        if 'lowram.worker' in cmd:
            found.append((pid, cmd[cmd.index('lowram.worker') + 1]))
    return found


def check(name, path, start, textured=False):
    mesh = trimesh.load(path_of(path), force='mesh')
    ok = len(mesh.faces) > 1000 and np.isfinite(mesh.vertices).all()
    note = f'{len(mesh.faces)} faces'
    if textured:
        image = getattr(getattr(mesh.visual, 'material', None), 'baseColorTexture', None)
        spread = float(np.asarray(image.convert('RGB')).std()) if image is not None else 0.0
        ok = ok and mesh.visual.uv is not None and spread > 5 and len(mesh.faces) <= 41000
        note += f', texture {image.size if image else None} std {spread:.1f}'
    line = f"{'ok  ' if ok else 'FAIL'} {name:<28} {time.time() - start:6.1f}s  {note}"
    if a.pid:
        alive = workers()
        ok = ok and len(alive) <= 1
        line += f'  | app RSS {rss([a.pid])[0] / 1e9:.2f} GB, workers {alive}'
    print(line, flush=True)
    if not ok:
        failures.append(name)


def shape(api, image=None, views=(None,) * 4, steps=5):
    return client.predict(None, image, *views, steps, 5.0, 1234, 256, True, 8000, False, api_name=api)


single = handle_file('assets/example_images/004.png')
views = [handle_file(f'assets/example_mv_images/1/{v}.png') for v in ('front', 'back', 'left')] + [None]

for r in range(1, a.rounds + 1):
    t = time.time()
    check(f'{r} single-view shape', shape('/shape_generation', single)[0], t)
    t = time.time()
    mv = shape('/shape_generation', views=views, steps=30)[0]
    check(f'{r} multi-view shape', mv, t)
    t = time.time()
    out = shape('/shape_generation', single)
    check(f'{r} shape+texture: shape', out[0], t)
    out = client.predict(path_of(out[0]), 'tab_img_prompt', None, single, None, None, None, None,
                         api_name='/textures_generation')
    check(f'{r} shape+texture: textured', out[0], t, textured=True)
    t = time.time()
    out = client.predict(handle_file(path_of(mv)), None, views[0], views[1], views[2], None, "", 25,
                         api_name='/texture_generation')
    check(f'{r} texture existing mesh', out[1], t, textured=True)

print('FAILED: ' + ', '.join(failures) if failures else 'ALL OK')
sys.exit(bool(failures))
