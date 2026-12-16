"""Job folders, and the single queue that runs stages in worker subprocesses."""

import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import Future
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = 'manifest.json'


class StageError(RuntimeError):
    """A stage failed; the message is fit to show to the user."""


# --- job folders -----------------------------------------------------------

def read_manifest(folder):
    with open(Path(folder) / MANIFEST, encoding='utf-8') as f:
        return json.load(f)


def update_manifest(folder, **values):
    path = Path(folder) / MANIFEST
    data = read_manifest(folder) if path.exists() else {}
    data.update(values)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(tmp, path)
    return data


def new_job(cache_dir, max_jobs=200, **manifest):
    """Create a job folder, dropping the oldest job once there are max_jobs."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = sorted(cache_dir.glob(f'*/{MANIFEST}'), key=lambda p: p.stat().st_mtime)
    for old in jobs[:max(0, len(jobs) - max_jobs + 1)]:
        shutil.rmtree(old.parent, ignore_errors=True)
    folder = cache_dir / str(uuid.uuid4())
    folder.mkdir()
    update_manifest(folder, created=time.time(), **manifest)
    return str(folder.resolve())


# --- the queue -------------------------------------------------------------

class StageRunner:
    """Runs jobs one at a time, keeping at most one worker process alive.

    A worker stays warm while consecutive steps ask for the same stage and is
    killed when another stage is needed: process exit is what returns the
    memory. Only the queue thread starts or stops workers.
    """

    def __init__(self, config):
        self.config = config
        self.stage = None
        self.proc = None
        self._jobs = queue.Queue()
        self._closing = False
        self._thread = threading.Thread(target=self._loop, name='stage-queue', daemon=True)
        self._thread.start()

    def run(self, *steps):
        """Run (stage, op, params) steps back to back as one job; return their results.

        stage None means "any worker will do" (mesh post-processing needs no model).
        """
        if self._closing:
            raise StageError('The app is shutting down.')
        future = Future()
        self._jobs.put((steps, future))
        return future.result()

    def close(self):
        self._closing = True
        self._jobs.put(None)
        proc = self.proc
        if proc is not None:
            proc.kill()
        self._thread.join(timeout=10)

    def _loop(self):
        while True:
            item = self._jobs.get()
            if item is None or self._closing:
                self._stop()
                if item is not None:
                    item[1].set_exception(StageError('The app is shutting down.'))
                return
            steps, future = item
            try:
                future.set_result([self._step(*step) for step in steps])
            except BaseException as e:
                future.set_exception(e)

    def _start(self, stage):
        config = json.dumps(self.config)
        env = dict(os.environ)
        if stage == 'texture' and self.config['low_vram_mode']:
            # Offloading copies whole models back to RAM again and again. With glibc's
            # growing mmap threshold the freed copies stay on the heap (+2.6 GB).
            env.setdefault('MALLOC_MMAP_THRESHOLD_', str(1 << 20))
        self.proc = subprocess.Popen(
            [sys.executable, '-u', '-m', 'lowram.worker', stage, config],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf-8', cwd=ROOT, env=env)
        self.stage = stage
        print(f'[stages] started {stage} worker, pid {self.proc.pid}', flush=True)

    def _stop(self):
        proc, stage = self.proc, self.stage
        self.proc = self.stage = None
        if proc is None:
            return
        proc.kill()  # nothing to save: results are already in the job folder
        proc.wait()
        proc.stdin.close()
        proc.stdout.close()
        print(f'[stages] stopped {stage} worker, pid {proc.pid}', flush=True)

    def _step(self, stage, op, params):
        alive = self.proc is not None and self.proc.poll() is None
        if not alive or (stage is not None and stage != self.stage):
            self._stop()
            self._start(stage or 'mesh')
        reply = None
        try:
            self.proc.stdin.write(json.dumps({'op': op, 'params': params}) + '\n')
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            reply = json.loads(line) if line else None
        except (BrokenPipeError, json.JSONDecodeError):
            pass
        if reply is None:
            stage, proc = self.stage, self.proc
            proc.kill()
            code = proc.wait()
            self._stop()
            why = f'exit code {code}'
            if code < 0:
                why = signal.Signals(-code).name
                if code == -signal.SIGKILL:
                    why += ', possibly out of memory'
            raise StageError(f'The {stage} worker died ({why}). The next job will start a new one.')
        if 'error' in reply:
            self._stop()  # do not trust GPU/model state after a failure
            raise StageError(reply['error'])
        return reply['result']
