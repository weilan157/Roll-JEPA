#!/usr/bin/env python3
"""Train/evaluate a few-shot ablation matrix on five unseen LIBERO-90 tasks.

The matrix JSON is a list of config dicts. Supported fields: name, k, views,
config_template, trainable, epochs, batch_size, lr, interface_lr, num_workers,
seed, labels, interface, interface_by_task, encoder_type, extra_args, trials,
max_steps, eval_seed, suite, skip_existing, skip_existing_eval.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY_MAIN = ROOT / '.venv/bin/python'
PY_LIBERO = ROOT / '.venv-libero/bin/python'
RUNS = ROOT / 'experiments/qwen35_fusion/runs/fewshot_ablation'
BASE_CKPT = ROOT / 'checkpoints/llm_qwen35_fusion/roll_jepa_epoch_45.pt'
BASE_IFACE = ROOT / 'checkpoints/llm_qwen35_fusion/fusion_interface.pt'
LABELS_V2 = ROOT / 'experiments/qwen35_fusion/runs/libero90_qwen_labels_v2.json'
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
SHORTS = list(TASKS)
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

def run_train(cfg, short, log_file):
    k = int(cfg.get('k', 5))
    view = cfg.get('views', f'views/k{k}')
    config = RUNS / view / short / 'config.yaml'
    if cfg.get('config_template'):
        config = Path(cfg['config_template'].format(short=short, k=k))
        if not config.is_absolute():
            config = RUNS / config
    ckpt_dir = ROOT / 'checkpoints/fewshot_ablation' / cfg['name'] / short
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    output = ckpt_dir / 'fusion_checkpoint.pt'
    if output.exists() and cfg.get('skip_existing', True):
        return output
    cmd = [str(PY_MAIN), 'experiments/qwen35_fusion/train_qwen_fusion.py',
           '--mode', 'finetune', '--base_config', str(config),
           '--base_checkpoint', str(cfg.get('base_checkpoint', BASE_CKPT)),
           '--labels', str(cfg.get('labels', LABELS_V2)),
           '--trainable', cfg.get('trainable', 'interface_heads'),
           '--epochs', str(cfg.get('epochs', 3)),
           '--batch_size', str(cfg.get('batch_size', 8)),
           '--num_workers', str(cfg.get('num_workers', 2)),
           '--lr', str(cfg.get('lr', 2e-5)),
           '--seed', str(cfg.get('seed', 8)),
           '--device', 'cuda', '--output', str(output)]
    iface = cfg.get('interface_by_task', {}).get(
        short, cfg.get('interface', str(BASE_IFACE))
    )
    if iface is not None:
        cmd += ['--interface', str(iface)]
    if cfg.get('interface_lr') is not None:
        cmd += ['--interface_lr', str(cfg['interface_lr'])]
    if cfg.get('encoder_type') is not None:
        cmd += ['--encoder_type', str(cfg['encoder_type'])]
    cmd += [str(x) for x in cfg.get('extra_args', [])]
    with open(log_file, 'w') as f:
        result = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f'training failed for {cfg["name"]}/{short}; see {log_file}')
    return output

def run_eval(cfg, name, short, ckpt, log_file):
    out_dir = RUNS / 'eval' / name / short
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = out_dir / 'success_rates.json'
    if summary.exists() and cfg.get('skip_existing_eval', True):
        return
    cmd = [str(PY_LIBERO), 'experiments/qwen35_fusion/eval_libero90_fusion.py',
           '--checkpoint', str(ckpt), '--task_names', TASKS[short],
           '--num_trials', str(cfg.get('trials', 10)),
           '--max_steps', str(cfg.get('max_steps', 500)),
           '--seed', str(cfg.get('eval_seed', 8)), '--output_dir', str(out_dir)]
    if cfg.get('suite'):
        cmd += ['--suite', str(cfg['suite'])]
    with open(log_file, 'w') as f:
        result = subprocess.run(cmd, cwd=ROOT, env=EVAL_ENV, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f'eval failed for {name}/{short}; see {log_file}')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('matrix')
    ap.add_argument('--only', nargs='*', default=None)
    args = ap.parse_args()
    configs = json.load(open(args.matrix))
    if args.only:
        configs = [c for c in configs if c['name'] in args.only]
    for idx, cfg in enumerate(configs, 1):
        t0 = time.time()
        name = cfg['name']
        print(f'[{idx}/{len(configs)}] {name}', flush=True)
        log_dir = RUNS / 'logs' / name
        log_dir.mkdir(parents=True, exist_ok=True)
        results_path = RUNS / 'results' / f'{name}.json'
        ckpts = {}
        for short in SHORTS:
            ckpts[short] = run_train(cfg, short, log_dir / f'{short}_train.log')
        procs = []
        for short in SHORTS:
            logf = open(log_dir / f'{short}_eval.log', 'w')
            out_dir = RUNS / 'eval' / name / short
            out_dir.mkdir(parents=True, exist_ok=True)
            summary = out_dir / 'success_rates.json'
            if summary.exists() and cfg.get('skip_existing_eval', True):
                logf.close(); continue
            cmd = [str(PY_LIBERO), 'experiments/qwen35_fusion/eval_libero90_fusion.py',
                   '--checkpoint', str(ckpts[short]), '--task_names', TASKS[short],
                   '--num_trials', str(cfg.get('trials', 10)),
                   '--max_steps', str(cfg.get('max_steps', 500)),
                   '--seed', str(cfg.get('eval_seed', 8)), '--output_dir', str(out_dir)]
            if cfg.get('suite'):
                cmd += ['--suite', str(cfg['suite'])]
            procs.append((short, subprocess.Popen(cmd, cwd=ROOT, env=EVAL_ENV, stdout=logf, stderr=subprocess.STDOUT), logf))
        failures = []
        for short, proc, logf in procs:
            rc = proc.wait(); logf.close()
            if rc != 0:
                failures.append(f'{short}:rc={rc}')
        tasks = {}
        total_s = total_e = 0
        for short in SHORTS:
            sp = RUNS / 'eval' / name / short / 'success_rates.json'
            if sp.exists():
                s = json.load(open(sp))
                tasks[short] = {'successes': s['total_successes'], 'episodes': s['total_episodes'], 'task_name': TASKS[short]}
                total_s += s['total_successes']; total_e += s['total_episodes']
            else:
                tasks[short] = {'error': 'missing summary'}
        result = {'name': name, 'config': cfg, 'total_successes': total_s, 'total_episodes': total_e,
                  'success_rate': total_s / max(total_e, 1), 'tasks': tasks, 'failed_eval': failures,
                  'elapsed_seconds': time.time() - t0}
        results_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        print(f'  -> {total_s}/{total_e} = {total_s/max(total_e,1)*100:.1f}% '
              f'in {result["elapsed_seconds"]:.1f}s' + (f' failures={failures}' if failures else ''), flush=True)
if __name__ == '__main__':
    main()
