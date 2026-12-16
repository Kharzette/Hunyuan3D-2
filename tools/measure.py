"""Run a command and record peak memory of its whole process tree, per phase.

    python tools/measure.py --label sv --out results.jsonl -- python stage.py ...

The child marks phases by printing lines of the form "@@PHASE <name>".
RSS is summed over the tree (shared pages counted once per process); "anon" is
the anonymous part, i.e. what cannot be dropped under memory pressure.
VRAM and GTT are whole-GPU amdgpu sysfs counters minus their value at start.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import threading
import time

GB = 1e9


def tree(root):
    parents = {}
    for d in os.listdir('/proc'):
        if d.isdigit():
            try:
                with open(f'/proc/{d}/stat') as f:
                    parents.setdefault(int(f.read().rsplit(')', 1)[1].split()[1]), []).append(int(d))
            except (OSError, IndexError):
                pass
    todo, out = [root], []
    while todo:
        pid = todo.pop()
        out.append(pid)
        todo += parents.get(pid, [])
    return out


def rss(pids):
    total = anon = 0
    for pid in pids:
        try:
            with open(f'/proc/{pid}/status') as f:
                for line in f:
                    if line.startswith('VmRSS:'):
                        total += int(line.split()[1]) * 1024
                    elif line.startswith('RssAnon:'):
                        anon += int(line.split()[1]) * 1024
        except OSError:
            pass
    return total, anon


def gpu():
    def read(name):
        vals = [int(open(p).read()) for p in glob.glob(f'/sys/class/drm/card*/device/{name}')]
        return max(vals, default=0)
    return read('mem_info_vram_used'), read('mem_info_gtt_used')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', required=True)
    ap.add_argument('--out')
    ap.add_argument('--interval', type=float, default=0.05)
    ap.add_argument('cmd', nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ['--'] else a.cmd

    vram0, gtt0 = gpu()
    phases, order = {}, []
    state = {'phase': 'start'}

    def sample(pid):
        r, an = rss(tree(pid))
        v, g = gpu()
        name = state['phase']
        if name not in phases:
            phases[name] = dict(rss=0, anon=0, vram=0, gtt=0, t0=time.time())
            order.append(name)
        p = phases[name]
        for key, val in (('rss', r), ('anon', an), ('vram', v - vram0), ('gtt', g - gtt0)):
            p[key] = max(p[key], val)
            p['end_' + key] = val
        p['t1'] = time.time()

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')

    def pump():
        for line in proc.stdout:
            if line.startswith('@@PHASE '):
                state['phase'] = line.split(None, 1)[1].strip()
            sys.stdout.write(line)
            sys.stdout.flush()

    t = threading.Thread(target=pump, daemon=True)
    t.start()
    while proc.poll() is None:
        sample(proc.pid)
        time.sleep(a.interval)
    t.join(5)

    cols = ('rss', 'anon', 'vram', 'gtt')
    print(f"\n== {a.label} (exit {proc.returncode}); GB, peak within phase")
    print(f"{'phase':<22}{'sec':>7}" + ''.join(f'{c:>8}' for c in cols) + f"{'endrss':>8}")
    for name in order:
        p = phases[name]
        print(f"{name:<22}{p['t1'] - p['t0']:>7.1f}" + ''.join(f'{p[c] / GB:>8.2f}' for c in cols)
              + f"{p['end_rss'] / GB:>8.2f}")
    print(f"{'PEAK':<22}{'':>7}" + ''.join(f'{max(phases[n][c] for n in order) / GB:>8.2f}' for c in cols))
    if a.out:
        with open(a.out, 'a') as f:
            f.write(json.dumps(dict(label=a.label, exit=proc.returncode, order=order, phases=phases)) + '\n')
    sys.exit(proc.returncode if proc.returncode >= 0 else 128 - proc.returncode)


if __name__ == '__main__':
    main()
