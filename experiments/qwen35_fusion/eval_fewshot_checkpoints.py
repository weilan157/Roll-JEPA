#!/usr/bin/env python3
"""Evaluate existing few-shot fusion checkpoints with a chosen number of trials.

The spec JSON is a list of entries. Each entry names a run and supplies either
an explicit per-task ``checkpoints`` mapping or a ``checkpoint_template`` such
as ``checkpoints/fewshot_ablation/{name}/{short}/fusion_checkpoint.pt`` (the
``name`` placeholder can be overridden with ``config_name``). Every task is
evaluated with its own fine-tuned checkpoint, in parallel, and summarized
under ``runs/fewshot_ablation/eval10/<name>/``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY_LIBERO = ROOT / '.venv-libero/bin/python'
RUNS = ROOT / 'experiments/qwen35_fusion/runs/fewshot_ablation'
LIBERO_ROOT = Path(os.environ.get(
    'ROLL_JEPA_LIBERO_ROOT', '/home/weiqi/datasets/roll-jepa'
))
TASKS = {
    'ks10_close': 'KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet',
    'ks2_open': 'KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet',
    'ks3_stove': 'KITCHEN_SCENE3_turn_on_the_stove',
    'ks5_close': 'KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet',
    'lr6_pudding': 'LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate',
}
EVAL_ENV = dict(os.environ)
EVAL_ENV.update({
    'LIBERO_HOME': os.environ.get('LIBERO_HOME', str(LIBERO_ROOT / 'LIBERO-master')),
    'LIBERO_CONFIG_PATH': os.environ.get(
        'LIBERO_CONFIG_PATH',
        str(LIBERO_ROOT / 'libero_dataset_hdf5_224/libero_config'),
    ),
    'MUJOCO_GL': 'osmesa', 'PYOPENGL_PLATFORM': 'osmesa',
    'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
    'PYTHONPATH': ':'.join([
        str(ROOT),
        str(LIBERO_ROOT / 'LIBERO-master'),
        str(LIBERO_ROOT / 'libero_dataset_hdf5_224'),
    ]),
})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('spec')
    parser.add_argument('--trials', type=int, default=10)
    parser.add_argument('--max_steps', type=int, default=500)
    parser.add_argument('--seed', type=int, default=8)
    args = parser.parse_args()
    spec = json.load(open(args.spec))
    for item in spec:
        name = item['name']
        template = item.get('checkpoint_template')
        explicit = item.get('checkpoints', {})
        if not template and not explicit:
            raise SystemExit(f'{name}: provide checkpoint_template or checkpoints')
        out_name = item.get('output_name', name)
        t0 = time.time()
        config_name = item.get('config_name', name)
        print(f'[{out_name}] config={config_name}', flush=True)
        out_root = RUNS / 'eval10' / out_name
        out_root.mkdir(parents=True, exist_ok=True)
        procs = []
        for short, task in TASKS.items():
            out_dir = out_root / short
            out_dir.mkdir(parents=True, exist_ok=True)
            summary = out_dir / 'success_rates.json'
            if summary.exists():
                continue
            if short in explicit:
                ckpt = pathlib_path(explicit[short])
            else:
                ckpt = pathlib_path(template.format(name=config_name, short=short))
            logf = open(out_root / f'{short}_eval.log', 'w')
            cmd = [str(PY_LIBERO), 'experiments/qwen35_fusion/eval_libero90_fusion.py',
                   '--checkpoint', str(ckpt), '--task_names', task,
                   '--num_trials', str(args.trials), '--max_steps', str(args.max_steps),
                   '--seed', str(args.seed), '--output_dir', str(out_dir)]
            procs.append((short, subprocess.Popen(
                cmd, cwd=ROOT, env=EVAL_ENV, stdout=logf, stderr=subprocess.STDOUT
            ), logf))
        failures = []
        for short, proc, logf in procs:
            rc = proc.wait()
            logf.close()
            if rc != 0:
                failures.append(f'{short}:rc={rc}')
        tasks, total_s, total_e = {}, 0, 0
        for short in TASKS:
            sp = out_root / short / 'success_rates.json'
            if sp.exists():
                s = json.load(open(sp))
                tasks[short] = {
                    'successes': s['total_successes'],
                    'episodes': s['total_episodes'],
                    'task_name': TASKS[short],
                }
                total_s += s['total_successes']
                total_e += s['total_episodes']
            else:
                tasks[short] = {'error': 'missing summary'}
        result = {
            'name': out_name,
            'config_name': config_name,
            'checkpoint_template': template,
            'checkpoints': explicit,
            'trials': args.trials,
            'total_successes': total_s,
            'total_episodes': total_e,
            'success_rate': total_s / max(total_e, 1),
            'tasks': tasks,
            'failed_eval': failures,
            'elapsed_seconds': time.time() - t0,
        }
        (out_root / 'summary.json').write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + '\n'
        )
        print(f'  -> {total_s}/{total_e} = {total_s / max(total_e, 1) * 100:.1f}% '
              f'in {result["elapsed_seconds"]:.1f}s'
              + (f' failures={failures}' if failures else ''), flush=True)


def pathlib_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


if __name__ == '__main__':
    main()
