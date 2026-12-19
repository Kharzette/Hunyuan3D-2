"""One pipeline stage in its own process: `python -m lowram.worker STAGE CONFIG_JSON`.

Reads {"op", "params"} JSON lines on stdin and answers each with one line,
{"result"} or {"error"}. Exits when stdin closes, even in the middle of a job,
so a worker cannot outlive the app.
"""

import json
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

from .jobs import update_manifest

MAX_TEXTURE_FACES = 40000
VIEWS = ('front', 'left', 'back', 'right')  # order of examples/fast_texture_gen_multiview.py


class Worker:
    def __init__(self, stage, config):
        self.stage = stage
        self.config = config
        self._pipeline = None
        self._rembg = None

    # --- models ---

    def pipeline(self, times):
        if self._pipeline is None:
            start = time.time()
            print(f'[{self.stage}] loading pipeline ...', flush=True)
            self._pipeline = getattr(self, f'_load_{self.stage}')()
            times['load model'] = time.time() - start
        return self._pipeline

    def _load_shape(self, model_path, subfolder):
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
        c = self.config
        # Low-VRAM: stage weights on the CPU (the loader otherwise places
        # every module straight onto the GPU) and offload per module.
        kwargs = dict(subfolder=subfolder, use_safetensors=True,
                      device='cpu' if c['low_vram_mode'] else c['device'])
        try:
            pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_path, variant='fp16', **kwargs)
        except FileNotFoundError as e:
            # The loader raises exactly this type when the variant is missing.
            # Subclasses are Hugging Face network/cache errors, not a reason to retry.
            if type(e) is not FileNotFoundError:
                raise
            print(f'[{self.stage}] no fp16 variant ({e}); loading the default weights', flush=True)
            pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_path, variant=None, **kwargs)
        if c['enable_flashvdm']:
            pipe.enable_flashvdm(mc_algo='mc' if c['device'] in ('cpu', 'mps') else c['mc_algo'])
        if c['low_vram_mode']:
            pipe.enable_model_cpu_offload()
        if c['compile']:
            pipe.compile()
        return pipe

    def _load_single(self):
        return self._load_shape(self.config['model_path'], self.config['subfolder'])

    def _load_multi(self):
        return self._load_shape(self.config['mv_model_path'], self.config['mv_subfolder'])

    def _load_texture(self):
        from hy3dgen.texgen import Hunyuan3DPaintPipeline
        pipe = Hunyuan3DPaintPipeline.from_pretrained(
            self.config['texgen_model_path'], subfolder=self.config['texgen_subfolder'],
            view_weights=self.config.get('texgen_view_weights'),
            cpu_offload=bool(self.config.get('low_vram_mode')))
        if self.config['low_vram_mode']:
            pipe.enable_model_cpu_offload()
        return pipe

    def _load_text(self):
        import torch
        from hy3dgen.text2image import HunyuanDiTPipeline
        low = bool(self.config.get('low_vram_mode'))
        pipe = HunyuanDiTPipeline(self.config['t2i_model_path'], device=self.config['device'],
                                  cpu_offload=low)
        if low:
            # The transformer (5.7 GB) and mT5 encoder (6.3 GB) each fill
            # a 4 GiB card whole: small cards stream layer by layer,
            # larger ones keep the faster module-level offload.
            small = torch.cuda.is_available() and \
                torch.cuda.get_device_properties(0).total_memory < 8e9
            if small:
                pipe.pipe.enable_sequential_cpu_offload()
                # HunyuanDiTAttentionPool reads its Linear weights
                # functionally (F.multi_head_attention_forward), so the
                # sequential hooks never load them and the transformer
                # dies on a meta tensor. The pooler is ~9 MB: keep it
                # resident instead.
                try:
                    from accelerate.hooks import remove_hook_from_module
                    pooler = pipe.pipe.transformer.time_extra_emb.pooler
                    remove_hook_from_module(pooler, recurse=True)
                    pooler.to(torch.device(self.config['device']))
                except AttributeError:
                    pass
            else:
                pipe.pipe.enable_model_cpu_offload()
        return pipe

    # --- helpers ---

    def cut_out(self, folder, images, force):
        """Remove backgrounds from {view: path}; save and return the RGBA images."""
        from PIL import Image
        out = {}
        for view in sorted(images, key=VIEWS.index):
            image = Image.open(images[view])
            # The UI hands over RGBA even for opaque uploads, so look at the alpha itself.
            opaque = 'A' not in image.getbands() or image.getchannel('A').getextrema()[0] == 255
            if force or opaque:
                if self._rembg is None:
                    from hy3dgen.rembg import BackgroundRemover
                    self._rembg = BackgroundRemover()
                image = self._rembg(image.convert('RGB'))
            else:
                image = image.convert('RGBA')
            image.save(Path(folder) / f'cutout_{view}.png')
            out[view] = image
        return out

    @staticmethod
    def load_mesh(path):
        import trimesh
        mesh = trimesh.load(path, force='mesh')
        if len(getattr(mesh, 'faces', ())) == 0:
            raise ValueError(f'{Path(path).name} contains no triangles')
        return mesh

    # --- operations ---

    def text2image(self, folder, caption, steps=25):
        times = {}
        pipe = self.pipeline(times)
        start = time.time()
        path = str(Path(folder) / 'input_front.png')
        pipe(caption, steps=steps).save(path)
        times['text2image'] = time.time() - start
        return {'image': path, 'time': times}

    def shape(self, folder, images, force_rembg, steps, guidance_scale, seed, octree_resolution, num_chunks):
        import torch
        from hy3dgen.shapegen import FaceReducer
        from hy3dgen.shapegen.pipelines import export_to_trimesh
        folder, times = Path(folder), {}

        start = time.time()
        cutouts = self.cut_out(folder, images, force_rembg)
        times['remove background'] = time.time() - start

        pipe = self.pipeline(times)
        start = time.time()
        output = pipe(
            image=cutouts if self.stage == 'multi' else next(iter(cutouts.values())),
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=torch.Generator().manual_seed(seed),
            octree_resolution=octree_resolution,
            num_chunks=num_chunks,
            output_type='mesh',
        )
        times['shape generation'] = time.time() - start
        mesh = export_to_trimesh(output)[0]
        if mesh is None:
            raise ValueError('No surface was found; try other settings or another image')
        mesh.export(str(folder / 'white_mesh.glb'), include_normals=False)

        start = time.time()
        reduced = FaceReducer()(mesh, MAX_TEXTURE_FACES)
        reduced.export(str(folder / 'reduced_mesh.glb'), include_normals=False)
        times['face reduction'] = time.time() - start

        update_manifest(folder, mesh='white_mesh.glb', reduced_mesh='reduced_mesh.glb',
                        cutouts={view: f'cutout_{view}.png' for view in cutouts})
        return {'mesh': str(folder / 'white_mesh.glb'), 'time': times,
                'number_of_faces': len(mesh.faces), 'number_of_vertices': len(mesh.vertices)}

    def texture(self, folder, mesh=None, images=None, stats=None):
        """Texture a job folder written by shape(), or an explicit mesh with images."""
        from hy3dgen.shapegen import FaceReducer
        folder, times = Path(folder), {}
        if mesh is None:
            from PIL import Image
            from .jobs import read_manifest
            manifest = read_manifest(folder)
            mesh = folder / manifest['reduced_mesh']
            # All cutout views as prompts, in canonical order (as the Texture
            # tab does); upstream used only the main view.
            prompts = [Image.open(folder / manifest['cutouts'][view])
                       for view in VIEWS if view in manifest['cutouts']]
        else:
            start = time.time()
            prompts = list(self.cut_out(folder, images, force=False).values())
            times['remove background'] = time.time() - start
        mesh = self.load_mesh(mesh)
        if len(mesh.faces) > MAX_TEXTURE_FACES:
            start = time.time()
            mesh = FaceReducer()(mesh, MAX_TEXTURE_FACES)
            mesh.export(str(folder / 'reduced_mesh.glb'), include_normals=False)
            times['face reduction'] = time.time() - start

        pipe = self.pipeline(times)
        start = time.time()
        print(f"[texture] {len(mesh.faces)} faces, {len(prompts)} prompt image(s)", file=sys.stderr, flush=True)
        textured = pipe(mesh, prompts)
        times['texture generation'] = time.time() - start
        if stats:
            textured.metadata['extras'] = stats
        path = folder / 'textured_mesh.glb'
        textured.export(str(path), include_normals=True)
        update_manifest(folder, textured_mesh=path.name)
        return {'mesh': str(path), 'time': times,
                'number_of_faces': len(textured.faces), 'number_of_vertices': len(textured.vertices)}

    def convert(self, folder, mesh, file_type, textured, target_faces=None):
        """The Export tab: clean up / simplify a mesh and write it in another format."""
        from hy3dgen.shapegen import DegenerateFaceRemover, FaceReducer, FloaterRemover
        mesh = self.load_mesh(mesh)
        if not textured:
            mesh = DegenerateFaceRemover()(FloaterRemover()(mesh))
            if target_faces:
                mesh = FaceReducer()(mesh, target_faces)
        name = 'textured_mesh' if textured else 'white_mesh'
        out = Path(folder) / f'{name}.{file_type}'
        for path in {out, Path(folder) / f'{name}.glb'}:  # the glb is for the preview
            kwargs = {'include_normals': textured} if path.suffix in ('.glb', '.obj') else {}
            mesh.export(str(path), **kwargs)
        return {'file': str(out)}


def main():
    stage, config = sys.argv[1], json.loads(sys.argv[2])
    # Keep the protocol channel private; anything libraries print goes to stderr.
    replies = os.fdopen(os.dup(1), 'w', encoding='utf-8')
    os.dup2(2, 1)

    requests = queue.Queue()

    def read():
        for line in sys.stdin:
            requests.put(line)
        os._exit(0)

    threading.Thread(target=read, daemon=True).start()
    worker = Worker(stage, config)
    while True:
        request = json.loads(requests.get())
        try:
            reply = {'result': getattr(worker, request['op'])(**request['params'])}
        except Exception as e:
            traceback.print_exc()
            reply = {'error': f"{stage} stage failed: {type(e).__name__}: {str(e)[:500]}"}
        replies.write(json.dumps(reply) + '\n')
        replies.flush()


if __name__ == '__main__':
    main()
