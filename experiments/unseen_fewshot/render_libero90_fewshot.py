"""Render a few demos of a handful of unseen ``libero_90`` tasks to 224 JPEG-HDF5.

Only the wrist camera is stored (same as the 40-task training dataset):
``<out>/libero_90_hdf5_224/<task>/demo_clean/{data/episode_00000.hdf5,
instructions/episode_00000.json}``.

Same per-frame alignment as the original 40-task rendering: frame ``t`` is
rendered from ``states[t]`` before ``actions[t]`` is executed.  We only render
the first ``--demos`` demos (each raw file has 50), which is enough for a
few-shot fine-tune.
"""
import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent
LIBERO_HOME = os.environ.get("LIBERO_HOME", "/home/weiqi/datasets/roll-jepa/LIBERO-master")
os.environ.setdefault("LIBERO_HOME", LIBERO_HOME)
PROJECT = Path(LIBERO_HOME).resolve()

JPEG_QUALITY = 95
VERSION = "pre_action_json_224_jpeg_v1"
SUITE = "libero_90"


def local_xml(text):
    import robosuite

    def replace(match):
        base = (
            Path(robosuite.__file__).parent / "models/assets"
            if "robosuite" in match[0]
            else PROJECT / "libero/libero/assets"
        )
        path = (base / match[1]).resolve(strict=True)
        return f'file="{path}"'

    return re.sub(r'file="[^"]+/assets/([^"]+)"', replace, text)


def render_episode(env, demo, output, demo_id):
    from render_support.libero_env_adapolicy import SIM_CAMERA_KEYS

    states = demo["states"][:]
    actions = demo["actions"][:]
    length = len(states)
    if output.exists():
        with h5py.File(output, "r") as old:
            if old.attrs.get("schema") != VERSION or len(old["action"]) != length:
                raise ValueError(f"Unexpected existing file {output}")
            return length, bool(old.attrs["last_state_success"])
    env.reset_from_xml_string(local_xml(demo.attrs["model_file"]))
    assert states.shape == (length, 1 + env.sim.model.nq + env.sim.model.nv)
    assert actions.shape == (length, 7) and np.isfinite(actions).all()
    assert np.array_equal(states[1:, 1:8], demo["obs/joint_states"][:-1])
    assert np.array_equal(states[1:, 8:10], demo["obs/gripper_states"][:-1])
    poses = np.empty((length, 8), dtype=np.float64)
    wrist = np.empty((length, 224, 224, 3), dtype=np.uint8)
    for t, state in enumerate(states):
        obs = env.set_init_state(state)
        if not np.array_equal(env.get_sim_state(), state):
            raise ValueError(f"Simulation state mismatch at {demo.name} frame {t}")
        fingers = obs["robot0_gripper_qpos"]
        if not np.array_equal(fingers, state[8:10]) or not np.array_equal(
            obs["robot0_joint_pos"], state[1:8]
        ):
            raise ValueError(f"Robot state mismatch at {demo.name} frame {t}")
        poses[t, :3] = obs["robot0_eef_pos"]
        poses[t, 3:7] = obs["robot0_eef_quat"]
        poses[t, 7] = abs(fingers[0] - fingers[1])
        rgb = obs[SIM_CAMERA_KEYS["robot0_eye_in_hand"]]
        assert rgb.shape == (224, 224, 3) and rgb.dtype == np.uint8
        ok, enc = cv2.imencode(
            ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
        )
        if not ok:
            raise RuntimeError(f"JPEG encoding failed: {demo.name} {t}")
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        wrist[t] = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
    assert np.isfinite(poses).all()
    assert np.allclose(np.linalg.norm(poses[:, 3:7], axis=1), 1, atol=1e-5)
    success = bool(env.check_success())
    temporary = output.with_suffix(".partial")
    with h5py.File(temporary, "w") as f:
        f.attrs.update(
            schema=VERSION,
            source_file=demo.file.filename,
            source_group=demo.name,
            demo_id=demo_id,
            last_state_success=success,
            render_resolution=224,
            jpeg_quality=JPEG_QUALITY,
            alignment="observation[t], proprio[t] from states[t] before actions[t]",
        )
        f.create_dataset("action", data=actions).attrs["gripper"] = "-1 open, +1 close"
        f.create_dataset("proprio", data=poses).attrs["columns"] = (
            "x y z qx qy qz qw abs(finger1-finger2)_m"
        )
        f.create_dataset("gripper_qpos", data=states[:, 8:10])
        f.create_dataset("states", data=states)
        ds = f.create_dataset("observation/robot0_eye_in_hand/rgb", data=wrist,
                              dtype=np.uint8)
        ds.attrs["format"] = "RGB uint8 224x224 (decoded from JPEG q95)"
    temporary.replace(output)
    return length, success


def generate(raw_path, demos, start, stop, out_root):
    from render_support.libero_env_adapolicy import create_libero_env, get_task_suite

    cv2.setNumThreads(1)
    name = raw_path.stem.removesuffix("_demo")
    benchmark = get_task_suite(SUITE)
    task = next(
        benchmark.get_task(i) for i in range(benchmark.n_tasks)
        if benchmark.get_task(i).name == name
    )
    directory = Path(out_root) / f"{SUITE}_hdf5_224" / name / "demo_clean"
    for subdir in ("data", "instructions"):
        (directory / subdir).mkdir(parents=True, exist_ok=True)
    env, instruction = create_libero_env(task, resolution=224)
    try:
        env.seed(0)
        env.reset()
        with h5py.File(raw_path, "r") as source:
            keys = sorted(source["data"], key=lambda k: int(k.split("_")[-1]))
            assert len(keys) == 50
            for index in range(start, stop):
                key = keys[index]
                stem = f"episode_{index:05d}"
                output = directory / "data" / (stem + ".hdf5")
                count, success = render_episode(env, source["data"][key], output, index)
                label = directory / "instructions" / (stem + ".json")
                label.write_text(json.dumps({"seen": [instruction]}, ensure_ascii=False,
                                            indent=2))
                print(f"done {SUITE} {name} {key} {count} last_state_success={success}",
                      flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--demos", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.raw_dir.glob("*_demo.hdf5"))
    jobs = [(p, args.demos, 0, args.demos) for p in paths]
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(generate, *j[:2], j[2], j[3], str(args.out)): j for j in jobs}
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as exc:
                print("ERROR", futures[fut][0].name, repr(exc), flush=True)
                failures.append(str(futures[fut][0]))
    print(f"rendered {len(paths)} raw files -> {args.out}, failed={len(failures)}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run rendering with assertions enabled")
    main()
