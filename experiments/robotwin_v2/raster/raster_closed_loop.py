#!/usr/bin/env python3
"""Minimal closed-loop protocol harness on the WSL RASTER (non-reference) RoboTwin copy.

Verifies: observation interface, 16-step action queue with refresh only when empty,
action execution via env.take_action(qpos), eval_success and step-limit reading,
and env reset by re-running setup_demo on the same env object.

This is NOT the reference RT renderer and NOT a benchmark result. Any eval_success
from expert HDF5 replay or policy smoke is protocol evidence only.
"""
import argparse, importlib, json, os, sys, time, traceback
from collections import deque
from collections.abc import Mapping
from pathlib import Path

import h5py
import numpy as np
import yaml

REPO = "/home/weiqi/Roll-JEPA"


def read_yaml(p):
    return yaml.safe_load(Path(p).read_text())


def task_options(root, name, scene):
    root = Path(root); config = root / "task_config"
    args = read_yaml(config / (scene + ".yml"))
    robot = read_yaml(config / "_embodiment_config.yml")["aloha-agilex"]["file_path"]
    camera = read_yaml(config / "_camera_config.yml")["D435"]
    args.update(task_name=name, task_config=scene, ckpt_setting="roll_jepa", policy_name="test_policy",
                eval_mode=True, eval_video_log=False, render_freq=0, head_camera_h=camera["h"],
                head_camera_w=camera["w"], dual_arm_embodied=True)
    for side in ("left", "right"):
        args[side + "_robot_file"] = robot
        args[side + "_embodiment_config"] = read_yaml(root / robot / "config.yml")
    return args


def build_state_30d(env, obs):
    """A2 layout: per-arm [endpose7, gripper_cmd, arm_qpos6, gripper_norm] x2 = 30D."""
    r = env.robot
    def flat(x):
        return np.asarray(x, dtype=float).reshape(-1)
    def grip(side):
        ent = getattr(r, side + "_entity"); active = ent.get_active_joints()
        base = getattr(r, side + "_gripper")[0][0]
        raw = float(flat(ent.get_qpos())[active.index(base)])
        sc = getattr(r, side + "_gripper_scale")
        return raw, float(np.clip((raw - sc[0]) / (sc[1] - sc[0]), 0.0, 1.0))
    lraw, lnorm = grip("left"); rraw, rnorm = grip("right")
    la = flat(r.get_left_arm_real_jointState())[:6]; ra = flat(r.get_right_arm_real_jointState())[:6]
    ep = obs["endpose"]
    left = np.concatenate([flat(ep["left_endpose"]), [float(flat(ep["left_gripper"])[0])], la, [lnorm]])
    right = np.concatenate([flat(ep["right_endpose"]), [float(flat(ep["right_gripper"])[0])], ra, [rnorm]])
    return np.concatenate([left, right])


def build_qpos_14d(env):
    """Measured 14D qpos matching V2Inference._qpos_vector: [left_arm6, left_grip_norm, right_arm6, right_grip_norm]."""
    r = env.robot
    def flat(x):
        return np.asarray(x, dtype=float).reshape(-1)
    def grip(side):
        ent = getattr(r, side + "_entity"); active = ent.get_active_joints()
        base = getattr(r, side + "_gripper")[0][0]
        raw = float(flat(ent.get_qpos())[active.index(base)])
        sc = getattr(r, side + "_gripper_scale")
        return float(np.clip((raw - sc[0]) / (sc[1] - sc[0]), 0.0, 1.0))
    la = flat(r.get_left_arm_real_jointState())[:6]; ra = flat(r.get_right_arm_real_jointState())[:6]
    return np.concatenate([la, [grip("left")], ra, [grip("right")]]).astype(np.float32)


def rgb_stats(rgb):
    rgb = np.asarray(rgb)
    return {
        "shape": list(rgb.shape), "dtype": str(rgb.dtype),
        "mean": [round(float(x), 2) for x in rgb.reshape(-1, 3).mean(0)],
        "std": [round(float(x), 2) for x in rgb.reshape(-1, 3).std(0)],
        "min": int(rgb.min()), "max": int(rgb.max()),
        "unique_colors": int(len(np.unique(rgb.reshape(-1, 3), axis=0))),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="/home/weiqi/RoboTwin-raster")
    p.add_argument("--repo", default=REPO)
    p.add_argument("--action-source", choices=["expert", "v2"], default="expert")
    p.add_argument("--checkpoint", default=REPO + "/checkpoints/robotwin_v2/mini_ablations/full_v2_prev_action_no_language/best.pt")
    p.add_argument("--plans", default=REPO + "/experiments/robotwin_v2/plans/robotwin_task_plans_subset.json")
    p.add_argument("--task", default="click_bell")
    p.add_argument("--scene", default="demo_clean")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limits", nargs="+", type=int, default=[40, 350])
    p.add_argument("--execution-horizon", type=int, default=16)
    p.add_argument("--episode-hdf5", default=REPO + "/data/robotwin_v2_subset/click_bell/demo_clean/data/episode0.hdf5")
    p.add_argument("--policy-device", default="cpu")
    p.add_argument("--state-mode", choices=["state30", "qpos", "none"], default="state30",
                   help="measured state attached to obs passed to V2Inference: state30 (30D) or qpos (14D); none for legacy")
    p.add_argument("--out", default="/home/weiqi/robotwin_work/raster_closed_loop_expert.json")
    p.add_argument("--save-images", action="store_true")
    p.add_argument("--no-camera-speedup", action="store_true")
    args = p.parse_args()
    root = Path(args.root).resolve(); repo = Path(args.repo).resolve()
    out = dict(
        schema="rolljepa.robotwin_raster_closed_loop.v1",
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        warning="RASTER (Mesa lavapipe, shader dir default) NON-REFERENCE rendering; NOT RT benchmark; eval_success is protocol smoke only",
        action_source=args.action_source, task=args.task, scene=args.scene, seed=args.seed,
        limits=args.limits, execution_horizon=args.execution_horizon,
        simulator_root=str(root), simulator_head=None, shader_line=None,
        env_vars={k: os.environ.get(k) for k in ("VK_ICD_FILENAMES", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES")},
        camera_speedup=(not args.no_camera_speedup), state_mode=args.state_mode,
        trials=[], timings={}, errors=[],
    )
    os.chdir(root)
    sys.path.insert(0, str(repo)); sys.path.insert(0, str(root))
    env = None
    try:
        import torch, sapien
        out["versions"] = {"python": sys.version.split()[0], "torch": torch.__version__, "sapien": sapien.__version__,
                           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
        try:
            out["sapien_device_summary"] = str(sapien.render.get_device_summary())
        except Exception as e:
            out["sapien_device_summary_error"] = repr(e)
        for line in (root / "envs/_base_task.py").read_text().splitlines():
            if "set_camera_shader_dir" in line and not line.strip().startswith("#"):
                out["shader_line"] = line.strip()
        out["simulator_head"] = __import__("subprocess").check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        print("raster root", root, "shader", out["shader_line"], "devices", out.get("sapien_device_summary", "").splitlines()[0], flush=True)

        if not args.no_camera_speedup:
            from benchmarks.robotwin.cameras import install_camera_speedup
            install_camera_speedup(["head_camera"])
            out["camera_speedup_note"] = "install_camera_speedup(['head_camera']): only head_camera rendered; other cameras skipped"

        from envs.click_bell import click_bell
        opts = task_options(root, args.task, args.scene)

        # expert action data
        actions = None
        if args.action_source == "expert":
            with h5py.File(args.episode_hdf5, "r") as f:
                actions = f["joint_action/vector"][:].astype(np.float32)
            out["expert_source"] = {"hdf5": args.episode_hdf5, "rows": int(actions.shape[0]), "chunk_size": args.execution_horizon,
                                    "first_action": actions[0].round(5).tolist(), "last_action": actions[-1].round(5).tolist()}
            print("expert actions", actions.shape, flush=True)

        model = None
        if args.action_source == "v2":
            from experiments.robotwin_v2.inference import V2Inference
            t0 = time.time()
            model = V2Inference(checkpoint_path=args.checkpoint, plans=args.plans, task_name=args.task,
                                device=args.policy_device, execution_horizon=args.execution_horizon)
            out["timings"]["policy_load_s"] = round(time.time() - t0, 2)
            se = getattr(model.policy, "state_encoder", None)
            out["policy"] = {"checkpoint": args.checkpoint, "plans": args.plans, "class": type(model).__name__,
                             "execution_horizon": int(model.execution_horizon), "chunk_size": int(model.policy.action_chunk_size),
                             "device": args.policy_device, "uses_action_history": bool(getattr(model.policy, "uses_action_history", False)),
                             "per_arm_dim": int(getattr(se, "per_arm_dim", -1)), "num_arms": int(getattr(se, "num_arms", -1)),
                             "state_mode": args.state_mode,
                             "obs_state_key": {"state30": "state30", "qpos": "qpos", "none": None}[args.state_mode],
                             "history_at_start": bool(getattr(model, "history_at_start", False)),
                             "action_representation": str(getattr(model.policy, "action_representation", "absolute")),
                             "uses_relative_arms": bool(getattr(model.policy, "uses_relative_arms", False)),
                             "uses_split_action_heads": bool(getattr(model.policy, "uses_split_action_heads", False))}
            print("v2 policy loaded", out["timings"], out["policy"], flush=True)

        env = click_bell()
        obs_counter = {"n": 0, "times": [], "internal_n": 0, "in_loop": False, "all_obs": []}
        orig_get_obs = env.get_obs

        def counted_get_obs(*a, **k):
            t = time.time()
            r = orig_get_obs(*a, **k)
            dt = time.time() - t
            obs_counter["n"] += 1
            obs_counter["times"].append(round(dt, 3))
            internal = not obs_counter["in_loop"]
            if internal:
                obs_counter["internal_n"] += 1
            try:
                rgb = r["observation"]["head_camera"]["rgb"]
                n_cams = [name for name, v in r.get("observation", {}).items() if isinstance(v, dict) and "rgb" in v]
                obs_counter["all_obs"].append({"call_index": obs_counter["n"], "internal": internal, "render_s": round(dt, 3),
                                               "rgb": rgb_stats(rgb), "rgb_cameras": n_cams})
            except Exception:
                pass
            return r

        env.get_obs = counted_get_obs

        mi_log = []
        if model is not None:
            orig_model_inputs = model._model_inputs

            def logged_model_inputs(observation, step_index):
                inputs = orig_model_inputs(observation, step_index)
                try:
                    rec = {"step_index": int(step_index), "take_action_cnt": int(env.take_action_cnt),
                           "history_at_start": bool(getattr(model, "history_at_start", False)),
                           "has_previous_action": "previous_action" in inputs,
                           "previous_action_mask": bool(inputs["previous_action_mask"].item()) if "previous_action_mask" in inputs else None,
                           "previous_action_absmax": round(float(inputs["previous_action"].abs().max().item()), 5) if "previous_action" in inputs else None,
                           "state_shape": list(inputs["state"].shape),
                           "has_current_qpos": "current_qpos" in inputs,
                           "current_qpos_shape": list(inputs["current_qpos"].shape) if "current_qpos" in inputs else None}
                    if "previous_action" in inputs and isinstance(observation, Mapping):
                        ja = observation.get("joint_action") or {}
                        vec = ja.get("vector") if isinstance(ja, Mapping) else None
                        if vec is not None and np.asarray(vec).size == 14:
                            rec["seed_vs_joint_action_vector_absmax"] = round(float(np.max(np.abs(
                                inputs["previous_action"][0].detach().cpu().numpy().reshape(-1) - np.asarray(vec, dtype=np.float32).reshape(-1)))), 6)
                    if isinstance(observation, Mapping):
                        rec["obs_keys"] = sorted(list(observation.keys()))
                        rec["obs_has_state30"] = observation.get("state30") is not None
                        rec["obs_has_joint_action"] = observation.get("joint_action") is not None
                    mi_log.append(rec)
                except Exception as e:
                    mi_log.append({"step_index": int(step_index), "log_error": repr(e)})
                return inputs

            model._model_inputs = logged_model_inputs

        for ti, limit in enumerate(args.limits):
            trial = {"trial": ti, "limit": int(limit), "steps": 0, "success": None, "obs_log": [], "actions": []}
            t_setup = time.time()
            if ti > 0:
                env.close_env()
            env.setup_demo(now_ep_num=ti, seed=args.seed, is_test=True, **opts)
            trial["setup_s"] = round(time.time() - t_setup, 3)
            trial["reset_state"] = {"take_action_cnt": int(env.take_action_cnt), "eval_success": bool(env.eval_success),
                                    "plan_success": bool(env.plan_success), "step_lim_before": getattr(env, "step_lim", None)}
            env.step_lim = int(limit)
            trial["step_lim_set"] = int(env.step_lim)
            obs_counter.update({"n": 0, "times": [], "internal_n": 0, "in_loop": False, "all_obs": []})
            if model is not None:
                model.reset()
                mi_log.clear()
            queue = deque()
            cursor = 1
            t_loop = time.time()
            while env.take_action_cnt < limit:
                refresh = (len(model.queue) == 0) if model is not None else (len(queue) == 0)
                obs = None
                obs_for_model = None
                if refresh:
                    obs_counter["in_loop"] = True
                    t_obs = time.time()
                    obs = env.get_obs()
                    render_s = time.time() - t_obs
                    obs_counter["in_loop"] = False
                    rgb = obs["observation"]["head_camera"]["rgb"]
                    entry = {
                        "take_action_cnt": int(env.take_action_cnt), "render_s": round(render_s, 3),
                        "rgb": rgb_stats(rgb),
                        "observation_groups": sorted(obs["observation"].keys()),
                        "rgb_cameras": [name for name, v in obs["observation"].items() if isinstance(v, dict) and "rgb" in v],
                        "endpose_keys": sorted(obs["endpose"].keys()),
                        "joint_action_vector_shape": list(np.asarray(obs["joint_action"]["vector"]).shape),
                        "joint_action_vector": [round(float(x), 4) for x in np.asarray(obs["joint_action"]["vector"]).reshape(-1).tolist()],
                    }
                    st30_val = None
                    qpos14_val = None
                    try:
                        st30_val = np.asarray(build_state_30d(env, obs), dtype=np.float32)
                        entry["state30"] = {"shape": list(st30_val.shape), "finite": bool(np.isfinite(st30_val).all()),
                                            "min": round(float(st30_val.min()), 5), "max": round(float(st30_val.max()), 5)}
                    except Exception as e:
                        entry["state30_error"] = repr(e)
                    try:
                        qpos14_val = build_qpos_14d(env)
                        entry["qpos14"] = {"shape": list(qpos14_val.shape), "finite": bool(np.isfinite(qpos14_val).all()),
                                           "values": [round(float(x), 4) for x in qpos14_val.tolist()]}
                    except Exception as e:
                        entry["qpos14_error"] = repr(e)
                    if model is not None and args.state_mode != "none":
                        obs_for_model = dict(obs)
                        if args.state_mode == "state30" and st30_val is not None:
                            obs_for_model["state30"] = st30_val
                            entry["obs_state_key_passed"] = "state30"
                        elif args.state_mode == "qpos" and qpos14_val is not None:
                            obs_for_model["qpos"] = qpos14_val
                            entry["obs_state_key_passed"] = "qpos"
                    else:
                        entry["obs_state_key_passed"] = None
                    if args.save_images:
                        try:
                            from PIL import Image
                            path = f"/home/weiqi/robotwin_logs/raster_cl_{args.action_source}_t{ti}_step{env.take_action_cnt:04d}.png"
                            Image.fromarray(rgb).save(path)
                            entry["image"] = path
                        except Exception:
                            pass
                    trial["obs_log"].append(entry)
                    if actions is not None:
                        queue.clear()
                        chunk = actions[cursor:cursor + args.execution_horizon]
                        cursor += args.execution_horizon
                        if len(chunk) == 0:
                            chunk = np.tile(actions[-1], (args.execution_horizon, 1))
                        for row in chunk:
                            queue.append(np.asarray(row, dtype=np.float32))
                obs_counter["in_loop"] = False
                if model is not None:
                    t_pol = time.time()
                    try:
                        action = model.step(obs_for_model)
                    except Exception:
                        trial["error"] = traceback.format_exc()
                        trial["failed_at"] = f"model.step at take_action_cnt={env.take_action_cnt}"
                        break
                    policy_s = time.time() - t_pol
                    queue_after = len(model.queue)
                else:
                    policy_s = 0.0
                    if len(queue) == 0:
                        action = actions[-1] if actions is not None else np.zeros(14, dtype=np.float32)
                    else:
                        action = queue.popleft()
                    queue_after = len(queue)
                action = np.asarray(action, dtype=np.float32)
                t_step = time.time()
                try:
                    env.take_action(action, action_type="qpos")
                except Exception:
                    trial["error"] = traceback.format_exc()
                    trial["failed_at"] = f"env.take_action at take_action_cnt={env.take_action_cnt}"
                    break
                step_s = time.time() - t_step
                trial["steps"] = int(env.take_action_cnt)
                trial["actions"].append({
                    "take_action_cnt": int(env.take_action_cnt), "finite": bool(np.isfinite(action).all()),
                    "min": round(float(action.min()), 4), "max": round(float(action.max()), 4),
                    "left_gripper": round(float(action[6]), 4), "right_gripper": round(float(action[13]), 4),
                    "queue_after": int(queue_after), "env_step_s": round(step_s, 3), "policy_s": round(policy_s, 3),
                    "eval_success_after": bool(env.eval_success),
                })
                if env.eval_success:
                    break
                if len(trial["actions"]) > limit + 5:
                    raise RuntimeError("action loop exceeded limit")
            trial["loop_s"] = round(time.time() - t_loop, 3)
            trial["success"] = bool(env.eval_success)
            trial["eval_success"] = bool(env.eval_success)
            trial["take_action_cnt"] = int(env.take_action_cnt)
            trial["steps_equal_limit"] = bool(trial["steps"] == limit)
            trial["plan_success"] = bool(env.plan_success)
            trial["stage_success_tag"] = bool(getattr(env, "stage_success_tag", False))
            try:
                trial["check_success_now"] = bool(env.check_success())
            except Exception as e:
                trial["check_success_now_error"] = repr(e)
            trial["obs_total_calls"] = obs_counter["n"]
            trial["obs_loop_calls"] = len(trial["obs_log"])
            trial["obs_internal_success_calls"] = obs_counter["internal_n"]
            trial["obs_consistency"] = bool(obs_counter["n"] == len(trial["obs_log"]) + (1 if trial["success"] else 0))
            trial["obs_render_times_s"] = obs_counter["times"]
            trial["obs_all_calls"] = obs_counter["all_obs"]
            if trial["actions"]:
                step_times = [a["env_step_s"] for a in trial["actions"]]
                pol_times = [a["policy_s"] for a in trial["actions"]]
                trial["env_step_s_mean"] = round(float(np.mean(step_times)), 4)
                trial["env_step_s_max"] = round(float(np.max(step_times)), 4)
                trial["policy_s_sum"] = round(float(np.sum(pol_times)), 3)
                trial["policy_s_mean"] = round(float(np.mean(pol_times)), 4)
            trial["total_s"] = round(trial["setup_s"] + trial["loop_s"], 2)
            trial["refresh_steps"] = [o["take_action_cnt"] for o in trial["obs_log"]]
            trial["obs_state_keys_passed"] = [o.get("obs_state_key_passed") for o in trial["obs_log"]]
            trial["state30_all_refreshes"] = all(o.get("state30", {}).get("shape") == [30] and o.get("state30", {}).get("finite") for o in trial["obs_log"]) if trial["obs_log"] else None
            trial["qpos14_all_refreshes"] = all(o.get("qpos14", {}).get("shape") == [14] and o.get("qpos14", {}).get("finite") for o in trial["obs_log"]) if trial["obs_log"] else None
            trial["state_attached_every_refresh"] = bool(trial["obs_log"]) and all(o.get("obs_state_key_passed") == args.state_mode for o in trial["obs_log"]) if args.state_mode in ("state30", "qpos") else None
            if model is not None:
                trial["model_inputs_log"] = list(mi_log)
                trial["num_predictions"] = len(mi_log)
                if mi_log:
                    first = mi_log[0]
                    trial["first_decision_history"] = {
                        "take_action_cnt": first.get("take_action_cnt"),
                        "history_at_start": first.get("history_at_start"),
                        "has_previous_action": first.get("has_previous_action"),
                        "previous_action_mask": first.get("previous_action_mask"),
                        "seed_vs_joint_action_vector_absmax": first.get("seed_vs_joint_action_vector_absmax"),
                        "previous_action_absmax": first.get("previous_action_absmax"),
                        "has_current_qpos": first.get("has_current_qpos"),
                        "current_qpos_shape": first.get("current_qpos_shape"),
                        "obs_has_state30": first.get("obs_has_state30"),
                        "obs_has_joint_action": first.get("obs_has_joint_action"),
                    }
                    trial["all_decisions_previous_action_mask_true"] = all(x.get("previous_action_mask") is True for x in mi_log)
                    trial["all_decisions_have_current_qpos"] = all(x.get("has_current_qpos") is True for x in mi_log)
                    trial["all_decisions_obs_has_state30"] = all(x.get("obs_has_state30") is True for x in mi_log)
            out["trials"].append(trial)
            print(f"[trial {ti}] limit={limit} steps={trial['steps']} success={trial['success']} setup={trial['setup_s']}s loop={trial['loop_s']}s obs_total={trial['obs_total_calls']} obs_loop={trial['obs_loop_calls']} internal={trial['obs_internal_success_calls']} env_step_mean={trial.get('env_step_s_mean')}s", flush=True)

        # summary
        out["summary"] = {
            "n_trials": len(out["trials"]),
            "trials": [{"trial": t["trial"], "limit": t["limit"], "steps": t["steps"], "success": t["success"],
                        "success_interpretation": "expert HDF5 replay protocol smoke" if args.action_source == "expert" else "policy smoke (non-reference raster; not a benchmark)",
                        "step_limit_respected": (t["steps"] == t["limit"] and not t["success"]) or (t["success"] and t["steps"] <= t["limit"]),
                        "refresh_steps": t["refresh_steps"], "obs_total_calls": t["obs_total_calls"],
                        "obs_consistency": t["obs_consistency"], "setup_s": t["setup_s"], "loop_s": t["loop_s"],
                        "env_step_s_mean": t.get("env_step_s_mean"), "obs_render_times_s": t["obs_render_times_s"]} for t in out["trials"]],
            "all_steps_le_limit": all(t["steps"] <= t["limit"] for t in out["trials"]),
            "obs_contract": {"observation_keys": "endpose, joint_action, observation, pointcloud", "head_rgb": "HWC uint8 RGB 240x320x3",
                             "endpose": "left_endpose(7), left_gripper(1), right_endpose(7), right_gripper(1)",
                             "qpos_30d": "built externally by build_state_30d(env, obs): [left endpose7, gripper_cmd, arm_qpos6, gripper_norm] x2; env.get_obs itself does not include measured qpos"},
        }
        out["timings"]["total_s"] = round(sum(t["total_s"] for t in out["trials"]), 2)
    except Exception:
        out["fatal"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        try:
            if env is not None:
                env.close_env()
        except Exception:
            pass
        try:
            out["nvidia_smi_after"] = __import__("subprocess").check_output(
                ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"], text=True).strip()
        except Exception:
            pass
        Path(args.out).write_text(json.dumps(out, indent=2, default=str))
        print("WROTE", args.out, flush=True)


if __name__ == "__main__":
    main()