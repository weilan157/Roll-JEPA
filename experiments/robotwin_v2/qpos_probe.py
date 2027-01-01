#!/usr/bin/env python3
"""Probe real joint qpos reading + HDF5 joint_action replay in RoboTwin click_bell.

External harness; writes only to /home/weiqi/robotwin_logs and does not touch
Roll-JEPA data or code. Never calls env.get_obs() (RT rendering is blocked on WSL);
a guard records if take_action's success path attempts get_obs.
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path

import h5py
import numpy as np
import yaml


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def task_options(root, name, scene):
    config = Path(root) / "task_config"
    args = read_yaml(config / (scene + ".yml"))
    if args["embodiment"] != ["aloha-agilex"] or args["camera"]["head_camera_type"] != "D435":
        raise ValueError("Unexpected embodiment or head camera")
    robot = read_yaml(config / "_embodiment_config.yml")["aloha-agilex"]["file_path"]
    camera = read_yaml(config / "_camera_config.yml")["D435"]
    args.update(
        task_name=name, task_config=scene, ckpt_setting="roll_jepa", policy_name="test_policy",
        eval_mode=True, eval_video_log=False, render_freq=0,
        head_camera_h=camera["h"], head_camera_w=camera["w"], dual_arm_embodied=True,
    )
    for side in ("left", "right"):
        args[side + "_robot_file"] = robot
        args[side + "_embodiment_config"] = read_yaml(Path(root) / robot / "config.yml")
    return args


def _flat(x):
    return np.asarray(x, dtype=float).reshape(-1)


def gripper_info(robot, side):
    joints = robot.left_gripper if side == "left" else robot.right_gripper
    scale = robot.left_gripper_scale if side == "left" else robot.right_gripper_scale
    entity = robot.left_entity if side == "left" else robot.right_entity
    active = entity.get_active_joints()
    all_qpos = _flat(entity.get_qpos())
    base = joints[0][0]
    qpos = float(all_qpos[active.index(base)])
    drive = _flat(base.get_drive_target())[0]
    norm_qpos = float(np.clip((qpos - scale[0]) / (scale[1] - scale[0]), 0.0, 1.0))
    norm_drive = float(np.clip((drive - scale[0]) / (scale[1] - scale[0]), 0.0, 1.0))
    return {
        "joint_name": base.get_name(),
        "raw_qpos": float(qpos),
        "raw_drive_target": float(drive),
        "scale": [float(s) for s in scale],
        "normalized_from_qpos": norm_qpos,
        "normalized_from_drive": norm_drive,
        "num_gripper_joints": len(joints),
    }


def read_state(env):
    robot = env.robot
    lt = _flat(robot.get_left_arm_jointState())
    rt = _flat(robot.get_right_arm_jointState())
    lr = _flat(robot.get_left_arm_real_jointState())
    rr = _flat(robot.get_right_arm_real_jointState())
    return {
        "left_arm_target": lt[:-1].tolist(),
        "left_gripper_cmd": float(lt[-1]),
        "right_arm_target": rt[:-1].tolist(),
        "right_gripper_cmd": float(rt[-1]),
        "left_arm_real": lr[:-1].tolist(),
        "right_arm_real": rr[:-1].tolist(),
        "left_gripper_real_cmd": float(lr[-1]),
        "right_gripper_real_cmd": float(rr[-1]),
        "left_gripper": gripper_info(robot, "left"),
        "right_gripper": gripper_info(robot, "right"),
        "vector_target": lt.tolist() + rt.tolist(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="/home/weiqi/RoboTwin")
    p.add_argument("--hdf5", default="/home/weiqi/Roll-JEPA/data/robotwin_v2_subset/click_bell/demo_clean/data/episode0.hdf5")
    p.add_argument("--seed", type=int, default=100000)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--action-start", type=int, default=1)
    p.add_argument("--limit", type=int, default=350)
    p.add_argument("--out", default="/home/weiqi/robotwin_logs/qpos_probe.json")
    a = p.parse_args()
    root = Path(a.root).resolve()
    out = dict(root=str(root), hdf5=a.hdf5, seed=a.seed, steps=a.steps,
               action_start=a.action_start, limit=a.limit, timings={}, errors=[], replay=[])
    os.chdir(root)
    sys.path.insert(0, str(root))

    # ---- HDF5 inspection first (pure CPU, no env) ----
    try:
        with h5py.File(a.hdf5, "r") as f:
            keys = []
            f.visititems(lambda n, o: keys.append(n) if isinstance(o, h5py.Dataset) else None)
            act = f["joint_action/vector"][:]
            out["hdf5_info"] = {
                "datasets": sorted(keys),
                "root_attrs": {k: str(v) for k, v in f.attrs.items()},
                "joint_action_vector_shape": list(act.shape),
                "joint_action_dtype": str(act.dtype),
                "action_min": act.min(axis=0).round(6).tolist(),
                "action_max": act.max(axis=0).round(6).tolist(),
                "row0": act[0].round(6).tolist(),
                "last_row": act[-1].round(6).tolist(),
                "arm6_gripper6_sign_change_frames": int((np.diff(np.sign(act[:, 6])) != 0).sum()),
                "has_qpos_dataset": any("qpos" in k.lower() for k in keys),
                "qpos_like_datasets": [k for k in keys if "qpos" in k.lower()],
                "endpose_keys": sorted(f["endpose"].keys()) if "endpose" in f else [],
                "observation_groups": sorted(f["observation"].keys()) if "observation" in f else [],
            }
            if "joint_action" in f:
                out["hdf5_info"]["joint_action_groups"] = sorted(f["joint_action"].keys())
    except Exception:
        out["errors"].append("hdf5: " + traceback.format_exc()[-1500:])

    env = None
    try:
        import torch
        import sapien
        out["versions"] = {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "sapien": sapien.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
        try:
            out["sapien_device_summary"] = str(sapien.render.get_device_summary())
        except Exception as e:
            out["sapien_device_summary_error"] = repr(e)

        from envs.click_bell import click_bell
        opts = task_options(root, "click_bell", "demo_clean")
        env = click_bell()
        t0 = time.time()
        env.setup_demo(now_ep_num=0, seed=a.seed, is_test=True, **opts)
        out["timings"]["setup_demo_s"] = round(time.time() - t0, 2)
        env.step_lim = a.limit
        robot = env.robot
        out["robot_info"] = {
            "left_arm_joint_names": [j.get_name() for j in robot.left_arm_joints],
            "right_arm_joint_names": [j.get_name() for j in robot.right_arm_joints],
            "left_arm_joint_limits": [np.asarray(j.get_limits(), dtype=float).reshape(-1).tolist() for j in robot.left_arm_joints],
            "right_arm_joint_limits": [np.asarray(j.get_limits(), dtype=float).reshape(-1).tolist() for j in robot.right_arm_joints],
            "left_entity_qpos_dim": int(len(robot.left_entity.get_qpos())),
            "right_entity_qpos_dim": int(len(robot.right_entity.get_qpos())),
            "left_active_joint_count": int(len(robot.left_entity.get_active_joints())),
            "right_active_joint_count": int(len(robot.right_entity.get_active_joints())),
            "left_gripper_scale": [float(x) for x in robot.left_gripper_scale],
            "right_gripper_scale": [float(x) for x in robot.right_gripper_scale],
            "left_homestate": [float(x) for x in robot.left_homestate],
            "right_homestate": [float(x) for x in robot.right_homestate],
        }

        # Guard: record (and prevent RT crash) if take_action's success path calls get_obs.
        obs_calls = {"count": 0}
        class ObsCalled(RuntimeError):
            pass
        def guarded_get_obs(*args, **kwargs):
            obs_calls["count"] += 1
            raise ObsCalled("get_obs called during replay (success path or explicit request)")
        env.get_obs = guarded_get_obs

        t0 = time.time()
        init = read_state(env)
        out["timings"]["read_initial_state_s"] = round(time.time() - t0, 4)
        out["initial_state"] = init
        out["times"] = {"read_state_s": [out["timings"]["read_initial_state_s"]]}

        # Compare initial state against HDF5 row0
        with h5py.File(a.hdf5, "r") as f:
            actions = f["joint_action/vector"][:]
        out["initial_vs_hdf5_row0"] = {
            "env_target_vector": [round(float(x), 6) for x in init["vector_target"]],
            "hdf5_row0": [round(float(x), 6) for x in actions[0]],
            "max_abs_diff_target_vs_row0": float(np.max(np.abs(np.asarray(init["vector_target"]) - actions[0]))),
            "env_left_real_minus_target": [round(float(x), 6) for x in (np.asarray(init["left_arm_real"]) - np.asarray(init["left_arm_target"]))],
            "env_right_real_minus_target": [round(float(x), 6) for x in (np.asarray(init["right_arm_real"]) - np.asarray(init["right_arm_target"]))],
        }

        idxs = range(a.action_start, min(a.action_start + a.steps, len(actions)))
        wall0 = time.time()
        for i in idxs:
            cmd = np.asarray(actions[i], dtype=np.float32)
            rec = {"row": int(i), "cmd": cmd.tolist()}
            t = time.time()
            try:
                env.take_action(cmd, action_type="qpos")
                rec["obs_guard"] = None
            except ObsCalled as e:
                rec["obs_guard"] = str(e)
                out["errors"].append(f"row {i}: success path called env.get_obs (guard fired)")
                state_after = read_state(env)
                rec["state_after"] = state_after
                rec["dt_s"] = round(time.time() - t, 3)
                out["replay"].append(rec)
                break
            rec["dt_s"] = round(time.time() - t, 3)
            t2 = time.time()
            st = read_state(env)
            out["times"]["read_state_s"].append(round(time.time() - t2, 4))
            rec["take_action_cnt"] = int(env.take_action_cnt)
            rec["eval_success"] = bool(env.eval_success)
            rec["stage_success_tag"] = bool(getattr(env, "stage_success_tag", False))
            rec["target_arm_err_left"] = [round(float(x), 6) for x in (np.asarray(st["left_arm_target"]) - cmd[:6])]
            rec["target_arm_err_right"] = [round(float(x), 6) for x in (np.asarray(st["right_arm_target"]) - cmd[7:13])]
            rec["real_arm_err_left"] = [round(float(x), 6) for x in (np.asarray(st["left_arm_real"]) - cmd[:6])]
            rec["real_arm_err_right"] = [round(float(x), 6) for x in (np.asarray(st["right_arm_real"]) - cmd[7:13])]
            rec["gripper_cmd_left"] = float(cmd[6])
            rec["gripper_cmd_right"] = float(cmd[13])
            rec["gripper_real_norm_left"] = st["left_gripper"]["normalized_from_qpos"]
            rec["gripper_real_norm_right"] = st["right_gripper"]["normalized_from_qpos"]
            rec["gripper_cmd_state_left"] = st["left_gripper_cmd"]
            rec["gripper_cmd_state_right"] = st["right_gripper_cmd"]
            rec["left_arm_real"] = [round(float(x), 6) for x in st["left_arm_real"]]
            rec["right_arm_real"] = [round(float(x), 6) for x in st["right_arm_real"]]
            rec["left_arm_target"] = [round(float(x), 6) for x in st["left_arm_target"]]
            rec["right_arm_target"] = [round(float(x), 6) for x in st["right_arm_target"]]
            rec["left_gripper_raw_qpos"] = st["left_gripper"]["raw_qpos"]
            rec["right_gripper_raw_qpos"] = st["right_gripper"]["raw_qpos"]
            out["replay"].append(rec)
            if env.eval_success:
                break
        out["timings"]["replay_wall_s"] = round(time.time() - wall0, 2)
        out["obs_calls"] = obs_calls["count"]
        out["final"] = {
            "take_action_cnt": int(env.take_action_cnt),
            "eval_success": bool(env.eval_success),
            "plan_success": bool(env.plan_success),
            "stage_success_tag": bool(getattr(env, "stage_success_tag", False)),
        }
        # summary statistics
        recs = [r for r in out["replay"] if "real_arm_err_left" in r]
        if recs:
            dts = [r["dt_s"] for r in recs]
            rl = np.array([r["real_arm_err_left"] for r in recs])
            rr = np.array([r["real_arm_err_right"] for r in recs])
            tl = np.array([r["target_arm_err_left"] for r in recs])
            tr = np.array([r["target_arm_err_right"] for r in recs])
            gl = np.array([r["gripper_real_norm_left"] - r["gripper_cmd_left"] for r in recs])
            gr = np.array([r["gripper_real_norm_right"] - r["gripper_cmd_right"] for r in recs])
            out["summary"] = {
                "n_replayed": len(recs),
                "step_dt_s": {"mean": round(float(np.mean(dts)), 3), "median": round(float(np.median(dts)), 3), "max": round(float(np.max(dts)), 3), "sum": round(float(np.sum(dts)), 2)},
                "read_state_mean_ms": round(1000 * float(np.mean(out["times"]["read_state_s"][1:])), 3) if len(out["times"]["read_state_s"]) > 1 else None,
                "command_vs_drive_target_absmax_left": float(np.abs(tl).max()) if tl.size else None,
                "command_vs_drive_target_absmax_right": float(np.abs(tr).max()) if tr.size else None,
                "real_qpos_vs_command_mae_left_rad": [round(float(x), 5) for x in np.mean(np.abs(rl), axis=0)],
                "real_qpos_vs_command_max_abs_left_rad": [round(float(x), 5) for x in np.max(np.abs(rl), axis=0)],
                "real_qpos_vs_command_absmax_overall_left_rad": float(np.abs(rl).max()),
                "real_qpos_vs_command_mae_right_rad": [round(float(x), 5) for x in np.mean(np.abs(rr), axis=0)],
                "real_qpos_vs_command_absmax_overall_right_rad": float(np.abs(rr).max()),
                "real_qpos_vs_command_mae_all_joints_rad": round(float(np.mean(np.abs(np.concatenate([rl, rr], axis=1)))), 5),
                "gripper_real_norm_minus_cmd_left": {"mean": round(float(gl.mean()), 4), "absmax": round(float(np.abs(gl).max()), 4)},
                "gripper_real_norm_minus_cmd_right": {"mean": round(float(gr.mean()), 4), "absmax": round(float(np.abs(gr).max()), 4)},
            }
        out["timings"]["total_s"] = round(sum(v for k, v in out["timings"].items() if isinstance(v, (int, float))), 2)
    except Exception:
        out["fatal"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        try:
            if env is not None:
                env.close_env()
        except Exception:
            pass
        Path(a.out).write_text(json.dumps(out, indent=2, default=str))
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()