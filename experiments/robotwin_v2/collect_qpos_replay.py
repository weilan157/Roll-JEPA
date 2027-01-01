#!/usr/bin/env python3
"""Collect measured joint qpos for RoboTwin clean episodes by replaying HDF5 joint_action.

Runs inside /home/weiqi/robotwin_env. Does not modify source HDF5/cache/code.
Output per episode: <out-root>/raw/<task>/<scene>/<episode_stem>.npz
Alignment convention (verified by pilot): row 0 = state after setup_demo (home);
row t (t>=1) = measured state after env.take_action(joint_action/vector[t], 'qpos').
See QPOS_COLLECTION.md / manifest.json.
"""
import argparse, importlib, json, os, re, sys, time, traceback, zipfile
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import yaml

REPO = Path("/home/weiqi/Roll-JEPA")
DEFAULT_ROOT = Path("/home/weiqi/RoboTwin")
DEFAULT_OUT = REPO / "data/robotwin_v2_qpos"
SPLIT_ORDER = ["train", "val", "blind"]
SPLITS = {
    "train": ("data/robotwin_v2_cache_train/episodes.json", "data/robotwin_v2_train"),
    "val": ("data/robotwin_v2_cache_val/episodes.json", "data/robotwin_v2_val"),
    "blind": ("data/robotwin_v2_cache_blind/episodes.json", "data/robotwin_v2_blind"),
}
PILOT_CONVENTION = (
    "row 0 = state immediately after setup_demo (env home, no action executed); "
    "row t (t>=1) = measured qpos/endpose after env.take_action(joint_action/vector[t], action_type='qpos'); "
    "endpose_env row t is compared against HDF5 endpose row t (offset 0)."
)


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


def build_episode_list(repo, splits, tasks=None, episode_stems=None):
    eps = []
    for split in splits:
        cache_rel, _ = SPLITS[split]
        d = json.loads((repo / cache_rel).read_text())
        meta = d["meta"]
        dataset_dir = Path(meta["dataset_dir"])
        for e in d["episodes"]:
            rel = e[0]
            parts = rel.split("/")
            task, scene = parts[0], parts[1]
            m = re.search(r"episode(\d+)\.hdf5$", rel)
            if not m:
                continue
            epnum = int(m.group(1))
            if tasks and task not in tasks:
                continue
            stem = f"episode{epnum}"
            if episode_stems and stem not in episode_stems:
                continue
            eps.append({
                "split": split, "task": task, "scene": scene, "episode": epnum,
                "stem": stem, "rel": rel, "hdf5": str(dataset_dir / rel),
                "dataset_dir": str(dataset_dir),
            })
    eps.sort(key=lambda x: (SPLIT_ORDER.index(x["split"]), x["task"], x["scene"], x["episode"]))
    return eps


def read_seed_map(repo, task, scene):
    zpath = repo / "data/robotwin_v2_archives" / f"{task}.zip"
    with zipfile.ZipFile(zpath) as z:
        txt = z.read(f"{task}/{scene}/seed.txt").decode().strip()
    return [int(x) for x in txt.split()]


class EnvHolder:
    def __init__(self, root):
        self.root = Path(root)
        self.env = None
        self.task = None
        self.orig_check = None
        self.grip_idx = {}
        self.scale = {}

    def get(self, task):
        if self.env is not None and self.task == task:
            return self.env
        # drop old env reference (no explicit close method in RoboTwin; gym.Env.close is a no-op)
        self.env = None
        self.task = task
        import gc
        gc.collect()
        mod = importlib.import_module("envs." + task)
        env = getattr(mod, task)()
        self.orig_check = env.check_success
        env.get_obs = lambda *a, **k: None  # guard: qpos collection never renders
        self.env = env
        return env

    def index_grippers(self, env):
        for side, ent_name, joints_name, scale_name in (
            ("left", "left_entity", "left_gripper", "left_gripper_scale"),
            ("right", "right_entity", "right_gripper", "right_gripper_scale"),
        ):
            ent = getattr(env.robot, ent_name)
            active = ent.get_active_joints()
            joints = getattr(env.robot, joints_name)
            base = joints[0][0]
            self.grip_idx[side] = active.index(base)
            self.scale[side] = [float(x) for x in getattr(env.robot, scale_name)]


def read_state(env, holder):
    r = env.robot
    la = _flat(r.get_left_arm_real_jointState())
    ra = _flat(r.get_right_arm_real_jointState())
    ent_l = r.left_entity.get_qpos()
    ent_r = r.right_entity.get_qpos()
    lg_raw = float(ent_l[holder.grip_idx["left"]])
    rg_raw = float(ent_r[holder.grip_idx["right"]])
    sl, sr = holder.scale["left"], holder.scale["right"]
    lg_norm = float(np.clip((lg_raw - sl[0]) / (sl[1] - sl[0]), 0.0, 1.0))
    rg_norm = float(np.clip((rg_raw - sr[0]) / (sr[1] - sr[0]), 0.0, 1.0))
    lt = _flat(r.get_left_arm_jointState())
    rt = _flat(r.get_right_arm_jointState())
    pl = _flat(env.get_arm_pose("left"))
    pr = _flat(env.get_arm_pose("right"))
    endpose = np.concatenate([pl, [lt[-1]], pr, [rt[-1]]]).astype(float)
    return {
        "left_arm": la[:6], "right_arm": ra[:6],
        "left_gripper_norm": lg_norm, "right_gripper_norm": rg_norm,
        "left_gripper_raw": lg_raw, "right_gripper_raw": rg_raw,
        "left_gripper_cmd": float(lt[-1]), "right_gripper_cmd": float(rt[-1]),
        "endpose_env": endpose,
        "left_arm_target": lt[:6], "right_arm_target": rt[:6],
    }


def quat_err(qa, qb):
    qa = np.asarray(qa, float); qb = np.asarray(qb, float)
    return float(1.0 - abs(float(np.dot(qa, qb))))


def pose_errors(endpose_env, ep_hdf5):
    """endpose_env: (16,) [lpos3+lquat4, lg, rpos3+rquat4, rg]; ep_hdf5 same layout."""
    res = {}
    for side, sl in (("left", slice(0, 7)), ("right", slice(8, 15))):
        e = endpose_env[sl]; h = ep_hdf5[sl]
        res[f"{side}_pos_err"] = float(np.linalg.norm(e[:3] - h[:3]))
        res[f"{side}_quat_err"] = quat_err(e[3:7], h[3:7])
    res["left_gripper_cmd_err"] = float(abs(endpose_env[7] - ep_hdf5[7]))
    res["right_gripper_cmd_err"] = float(abs(endpose_env[15] - ep_hdf5[15]))
    return res


def hdf5_endpose_row(f, t):
    ep = f["endpose"]
    return np.concatenate([
        _flat(ep["left_endpose"][t]), [_flat(ep["left_gripper"][t])[0]],
        _flat(ep["right_endpose"][t]), [_flat(ep["right_gripper"][t])[0]],
    ])

def process_episode(ep, seed, holder, root, out_root, diagnostics=False):
    import torch  # ensure torch loaded before SAPIEN renderer re-use
    rec = {
        "split": ep["split"], "task": ep["task"], "scene": ep["scene"],
        "episode": ep["episode"], "stem": ep["stem"], "seed": int(seed),
        "hdf5": ep["hdf5"], "hdf5_rel": ep["rel"], "status": "failed",
        "errors": [], "raw_rows": 0, "valid_rows": 0,
    }
    t_ep = time.time()
    env = None
    try:
        with h5py.File(ep["hdf5"], "r") as f:
            actions = f["joint_action/vector"][:].astype(np.float64)
            T = int(actions.shape[0])
            ep_hdf5 = np.stack([hdf5_endpose_row(f, i) for i in range(T)])
        rec["raw_rows"] = T
        opts = task_options(root, ep["task"], ep["scene"])
        env = holder.get(ep["task"])
        if not hasattr(env, "_qpos_opts"):
            env._qpos_opts = opts
        t0 = time.time()
        env.setup_demo(now_ep_num=ep["episode"], seed=int(seed), is_test=True, **opts)
        rec["setup_s"] = round(time.time() - t0, 3)
        env.step_lim = max(5000, T + 50)
        holder.index_grippers(env)
        rec["setup_ok"] = True

        succ = {"hit": False, "row": None, "cur_row": 0, "check_calls": 0, "check_errors": []}
        orig = holder.orig_check

        def wrapped_check():
            succ["check_calls"] += 1
            try:
                ok = bool(orig())
            except Exception as e:
                if len(succ["check_errors"]) < 5:
                    succ["check_errors"].append(repr(e))
                return False
            if ok and not succ["hit"]:
                succ["hit"] = True
                succ["row"] = int(succ["cur_row"])
            return False

        env.check_success = wrapped_check
        if getattr(env, "eval_success", False):
            env.eval_success = False

        nan = np.full((T, 6), np.nan, dtype=np.float32)
        left_arm = nan.copy(); right_arm = nan.copy()
        left_arm_target = nan.copy(); right_arm_target = nan.copy()
        gn = np.full(T, np.nan, dtype=np.float32)
        lg_norm = gn.copy(); rg_norm = gn.copy(); lg_raw = gn.copy(); rg_raw = gn.copy()
        lg_cmd = gn.copy(); rg_cmd = gn.copy()
        valid = np.zeros(T, dtype=bool)
        endpose_env = np.full((T, 16), np.nan, dtype=np.float32)
        pos_err_l = gn.copy(); pos_err_r = gn.copy()
        quat_err_l = gn.copy(); quat_err_r = gn.copy()
        grip_err_l = gn.copy(); grip_err_r = gn.copy()
        tac = np.full(T, -1, dtype=np.int32)

        def fill(t, st):
            left_arm[t] = st["left_arm"]; right_arm[t] = st["right_arm"]
            left_arm_target[t] = st["left_arm_target"]; right_arm_target[t] = st["right_arm_target"]
            lg_norm[t] = st["left_gripper_norm"]; rg_norm[t] = st["right_gripper_norm"]
            lg_raw[t] = st["left_gripper_raw"]; rg_raw[t] = st["right_gripper_raw"]
            lg_cmd[t] = st["left_gripper_cmd"]; rg_cmd[t] = st["right_gripper_cmd"]
            endpose_env[t] = st["endpose_env"]
            pe = pose_errors(st["endpose_env"], ep_hdf5[t])
            pos_err_l[t] = pe["left_pos_err"]; pos_err_r[t] = pe["right_pos_err"]
            quat_err_l[t] = pe["left_quat_err"]; quat_err_r[t] = pe["right_quat_err"]
            grip_err_l[t] = pe["left_gripper_cmd_err"]; grip_err_r[t] = pe["right_gripper_cmd_err"]
            tac[t] = int(env.take_action_cnt)
            valid[t] = True

        # row 0: state right after setup_demo (home); no action executed
        st0 = read_state(env, holder)
        fill(0, st0)
        rec["initial_target_vs_hdf5_row0_absmax"] = float(np.max(np.abs(
            np.concatenate([st0["left_arm_target"], [st0["left_gripper_cmd"]],
                            st0["right_arm_target"], [st0["right_gripper_cmd"]]]) - actions[0])))

        t_replay = time.time()
        dts = []
        for t in range(1, T):
            succ["cur_row"] = t
            cmd = actions[t].astype(np.float32)
            t1 = time.time()
            try:
                env.take_action(cmd, action_type="qpos")
            except Exception as e:
                rec["errors"].append(f"row {t}: take_action: {repr(e)}")
                dts.append(time.time() - t1)
                continue
            dts.append(time.time() - t1)
            try:
                st = read_state(env, holder)
                fill(t, st)
            except Exception as e:
                rec["errors"].append(f"row {t}: read_state: {repr(e)}")
        rec["replay_s"] = round(time.time() - t_replay, 3)
        rec["mean_step_ms"] = round(1000.0 * float(np.mean(dts)), 2) if dts else None
        rec["max_step_ms"] = round(1000.0 * float(np.max(dts)), 2) if dts else None
        rec["success_first_row"] = int(succ["row"]) if succ["hit"] else -1
        rec["success_hit"] = bool(succ["hit"])
        rec["check_calls"] = int(succ["check_calls"])
        rec["check_errors"] = succ["check_errors"]
        rec["total_s"] = round(time.time() - t_ep, 2)
        rec["valid_rows"] = int(valid.sum())
        rec["invalid_rows"] = [int(i) for i in np.where(~valid)[0]]
        rec["npz"] = f"raw/{ep['task']}/{ep['scene']}/{ep['stem']}.npz"
        npz_path = out_root / rec["npz"]
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        success_flag = valid & (np.arange(T) >= rec["success_first_row"]) if rec["success_first_row"] >= 0 else np.zeros(T, dtype=bool)
        np.savez(
            npz_path,
            left_arm=left_arm, right_arm=right_arm,
            left_gripper_norm=lg_norm, right_gripper_norm=rg_norm,
            left_gripper_raw=lg_raw, right_gripper_raw=rg_raw,
            left_gripper_cmd=lg_cmd, right_gripper_cmd=rg_cmd,
            left_arm_target=left_arm_target, right_arm_target=right_arm_target,
            valid=valid, row_index=np.arange(T, dtype=np.int32),
            endpose_env=endpose_env,
            endpose_left_pos_err=pos_err_l, endpose_right_pos_err=pos_err_r,
            endpose_left_quat_err=quat_err_l, endpose_right_quat_err=quat_err_r,
            endpose_left_gripper_cmd_err=grip_err_l, endpose_right_gripper_cmd_err=grip_err_r,
            take_action_cnt=tac,
            success_first_row=np.int32(rec["success_first_row"]),
            success_flag=success_flag.astype(np.uint8),
            seed=np.int64(seed),
        )
        rec["npz_bytes"] = int(npz_path.stat().st_size)
        # alignment summary against HDF5 endpose row t (offset 0)
        v = valid
        align = {}
        if v.any():
            align = {
                "rows_compared": int(v.sum()),
                "left_pos_mean_mm": round(1000.0 * float(np.nanmean(pos_err_l[v])), 3),
                "left_pos_max_mm": round(1000.0 * float(np.nanmax(pos_err_l[v])), 3),
                "right_pos_mean_mm": round(1000.0 * float(np.nanmean(pos_err_r[v])), 3),
                "right_pos_max_mm": round(1000.0 * float(np.nanmax(pos_err_r[v])), 3),
                "left_quat_max": round(float(np.nanmax(quat_err_l[v])), 6),
                "right_quat_max": round(float(np.nanmax(quat_err_r[v])), 6),
                "left_gripper_cmd_max_err": round(float(np.nanmax(grip_err_l[v])), 6),
                "right_gripper_cmd_max_err": round(float(np.nanmax(grip_err_r[v])), 6),
            }
        rec["alignment"] = align
        if diagnostics:
            # compare env state after row t vs HDF5 endpose rows t-1, t, t+1
            diag = {"offset_counts": {"-1": 0, "0": 0, "+1": 0},
                    "offset_pos_sum_mm": {"-1": 0.0, "0": 0.0, "+1": 0.0},
                    "offset_pos_n": {"-1": 0, "0": 0, "+1": 0},
                    "offset_pos_mean_mm": {}, "offset_pos_max_mm": {},
                    "rows": int(v.sum()),
                    "row0_vs_hdf5_row0": None}
            off_max = {"-1": 0.0, "0": 0.0, "+1": 0.0}
            per_row_best = []
            for t in range(1, T):
                if not valid[t]:
                    continue
                errs = {}
                for off in (-1, 0, 1):
                    j = t + off
                    if 0 <= j < T:
                        e = pose_errors(endpose_env[t].astype(float), ep_hdf5[j])
                        pe = max(e["left_pos_err"], e["right_pos_err"])
                        errs[off] = pe
                        _k = {-1: "-1", 0: "0", 1: "+1"}[off]
                        diag["offset_pos_sum_mm"][_k] += 1000.0 * pe
                        diag["offset_pos_n"][_k] += 1
                        off_max[_k] = max(off_max[_k], 1000.0 * pe)
                if errs:
                    best = min(errs, key=errs.get)
                    diag["offset_counts"][{-1: "-1", 0: "0", 1: "+1"}[best]] += 1
                    per_row_best.append({"row": int(t), "best_offset": int(best),
                                         "err_mm": {{-1: "-1", 0: "0", 1: "+1"}[k]: round(1000.0 * vv, 3) for k, vv in errs.items()}})
            for off in (-1, 0, 1):
                _k = {-1: "-1", 0: "0", 1: "+1"}[off]
                n = diag["offset_pos_n"][_k]
                diag["offset_pos_mean_mm"][_k] = round(diag["offset_pos_sum_mm"][_k] / n, 3) if n else None
                diag["offset_pos_max_mm"][_k] = round(off_max[_k], 3)
            if valid[0]:
                e0 = pose_errors(endpose_env[0].astype(float), ep_hdf5[0])
                diag["row0_vs_hdf5_row0"] = {
                    "left_pos_mm": round(1000.0 * e0["left_pos_err"], 3),
                    "right_pos_mm": round(1000.0 * e0["right_pos_err"], 3),
                    "left_quat_err": round(e0["left_quat_err"], 6),
                    "right_quat_err": round(e0["right_quat_err"], 6),
                    "left_gripper_cmd_err": round(e0["left_gripper_cmd_err"], 6),
                    "right_gripper_cmd_err": round(e0["right_gripper_cmd_err"], 6),
                }
            rec["alignment_diagnostics"] = diag
            rec["alignment_best_per_row"] = per_row_best[:400]
        rec["status"] = "ok" if rec["valid_rows"] > 0 else "failed"
        return rec
    except Exception:
        rec["errors"].append(traceback.format_exc()[-2000:])
        rec["total_s"] = round(time.time() - t_ep, 2)
        # force env recreation after a failed setup
        try:
            if env is not None:
                env.close_env()
        except Exception:
            pass
        holder.env = None
        holder.task = None
        return rec


def run_worker(args):
    root = Path(args.root).resolve()
    repo = Path(args.repo).resolve()
    out_root = Path(args.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "_manifests").mkdir(parents=True, exist_ok=True)
    os.chdir(root)
    sys.path.insert(0, str(root))
    import torch  # noqa: F401

    episodes = build_episode_list(repo, args.splits, tasks=args.tasks, episode_stems=args.episode_stems)
    expected = len(episodes)
    mine = [e for i, e in enumerate(episodes) if i % args.num_workers == args.worker_id]
    if args.limit is not None:
        mine = mine[: args.limit]
    holder = EnvHolder(root)
    records = []
    t_start = time.time()
    seed_cache = {}
    print(f"[worker {args.worker_id}/{args.num_workers}] total_episodes={expected} assigned={len(mine)}", flush=True)
    for k, ep in enumerate(mine):
        key = (ep["task"], ep["scene"])
        if key not in seed_cache:
            seed_cache[key] = read_seed_map(repo, ep["task"], ep["scene"])
        seeds = seed_cache[key]
        if ep["episode"] >= len(seeds):
            rec = {"split": ep["split"], "task": ep["task"], "scene": ep["scene"],
                   "episode": ep["episode"], "stem": ep["stem"], "status": "failed",
                   "errors": [f"episode index {ep['episode']} out of seed.txt range {len(seeds)}"],
                   "raw_rows": 0, "valid_rows": 0}
            records.append(rec); print("FAIL", ep["task"], ep["stem"], rec["errors"], flush=True)
            continue
        seed = seeds[ep["episode"]]
        t0 = time.time()
        rec = process_episode(ep, seed, holder, root, out_root, diagnostics=args.alignment_diagnostics)
        records.append(rec)
        print(
            f"[w{args.worker_id}] {k+1}/{len(mine)} {ep['split']} {ep['task']} {ep['stem']} seed={seed} "
            f"status={rec['status']} rows={rec.get('raw_rows')} valid={rec.get('valid_rows')} "
            f"setup={rec.get('setup_s')}s replay={rec.get('replay_s')}s success_row={rec.get('success_first_row')} "
            f"align_pos_max_mm=({rec.get('alignment',{}).get('left_pos_max_mm')},{rec.get('alignment',{}).get('right_pos_max_mm')}) "
            f"ep={round(time.time()-t0,1)}s errs={len(rec.get('errors',[]))}",
            flush=True,
        )
        # persist partial manifest after every episode (crash safety)
        name = args.manifest_name or f"worker{args.worker_id}"
        partial = {"worker_id": args.worker_id, "num_workers": args.num_workers,
                   "started_at": t_start, "updated_at": time.time(),
                   "elapsed_s": round(time.time() - t_start, 1),
                   "records": records}
        tmp = out_root / "_manifests" / (name + ".json.tmp")
        tmp.write_text(json.dumps(partial, indent=1, default=str))
        tmp.replace(out_root / "_manifests" / (name + ".json"))
    if args.alignment_diagnostics and args.pilot_out:
        Path(args.pilot_out).write_text(json.dumps({"worker_id": args.worker_id, "records": records}, indent=1, default=str))
    print(f"[worker {args.worker_id}] DONE episodes={len(mine)} ok={sum(1 for r in records if r.get('status')=='ok')} elapsed={round(time.time()-t_start,1)}s", flush=True)

def merge_manifests(args):
    repo = Path(args.repo).resolve()
    out_root = Path(args.out_root).resolve()
    expected = build_episode_list(repo, args.splits, tasks=args.tasks, episode_stems=args.episode_stems)
    exp_keys = {(e["split"], e["task"], e["scene"], e["episode"]): e for e in expected}
    recs = {}
    worker_manifests = []
    pilot_diag = {}
    for pilot_path in sorted((out_root / "_manifests").glob("pilot*.json")):
        try:
            for r in json.loads(pilot_path.read_text()).get("records", []):
                if "alignment_diagnostics" in r:
                    key = (r["split"], r["task"], r["scene"], r["episode"])
                    # keep the record with the most diagnostic detail / latest pilot
                    pilot_diag[key] = r
        except Exception:
            pass
    for p in sorted((out_root / "_manifests").glob("worker[0-9]*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        worker_manifests.append({"file": p.name, "worker_id": d.get("worker_id"),
                                 "elapsed_s": d.get("elapsed_s"), "n_records": len(d.get("records", []))})
        for r in d.get("records", []):
            key = (r["split"], r["task"], r["scene"], r["episode"])
            recs[key] = r
    for k, r in recs.items():
        if k in pilot_diag and r.get("status") == "ok":
            r["alignment_diagnostics"] = pilot_diag[k].get("alignment_diagnostics")
            r["alignment_best_per_row"] = pilot_diag[k].get("alignment_best_per_row")
    ok = {k: r for k, r in recs.items() if r.get("status") == "ok" and (out_root / r.get("npz", "")).is_file()}
    missing = [exp_keys[k] for k in exp_keys if k not in ok]
    failed = [r for r in recs.values() if r.get("status") != "ok"]
    episodes = []
    for k in sorted(exp_keys, key=lambda k: (SPLIT_ORDER.index(k[0]), k[1], k[2], k[3])):
        if k in ok:
            r = dict(ok[k])
            r["npz_abs"] = str(out_root / r["npz"])
            episodes.append(r)
        else:
            e = exp_keys[k]
            r = next((rr for rr in recs.values() if (rr["split"], rr["task"], rr["scene"], rr["episode"]) == k), None)
            if r is None:
                r = {"split": e["split"], "task": e["task"], "scene": e["scene"], "episode": e["episode"],
                     "stem": e["stem"], "status": "not_attempted", "errors": ["not collected"], "raw_rows": 0, "valid_rows": 0}
            else:
                r = dict(r)
            episodes.append(r)
    total_raw = sum(r.get("raw_rows", 0) for r in episodes)
    total_valid = sum(r.get("valid_rows", 0) for r in episodes)
    by_split = {}
    by_task = {}
    for e in expected:
        key = (e["split"], e["task"])
        d = by_split.setdefault(e["split"], {"expected_episodes": 0, "collected_episodes": 0, "failed_episodes": 0,
                                              "expected_raw_rows": 0, "collected_raw_rows": 0, "valid_rows": 0})
        d["expected_episodes"] += 1
        rec = ok.get((e["split"], e["task"], e["scene"], e["episode"]))
        if rec is not None:
            d["collected_episodes"] += 1
            d["collected_raw_rows"] += rec.get("raw_rows", 0)
            d["valid_rows"] += rec.get("valid_rows", 0)
        t = by_task.setdefault(e["task"], {"expected_episodes": 0, "collected_episodes": 0, "failed_episodes": 0,
                                            "raw_rows": 0, "valid_rows": 0, "invalid_rows": 0})
        t["expected_episodes"] += 1
        if rec is not None:
            t["collected_episodes"] += 1
            t["raw_rows"] += rec.get("raw_rows", 0)
            t["valid_rows"] += rec.get("valid_rows", 0)
            t["invalid_rows"] += rec.get("raw_rows", 0) - rec.get("valid_rows", 0)
    for r in failed:
        by_split.setdefault(r["split"], {"expected_episodes": 0, "collected_episodes": 0, "failed_episodes": 0,
                                         "expected_raw_rows": 0, "collected_raw_rows": 0, "valid_rows": 0})["failed_episodes"] += 1
        by_task.setdefault(r["task"], {"expected_episodes": 0, "collected_episodes": 0, "failed_episodes": 0,
                                       "raw_rows": 0, "valid_rows": 0, "invalid_rows": 0})["failed_episodes"] += 1
    # fill expected raw rows by reading HDF5 headers quickly (optional, small)
    try:
        for e in expected:
            with h5py.File(e["hdf5"], "r") as f:
                n = int(f["joint_action/vector"].shape[0])
            by_split[e["split"]]["expected_raw_rows"] += n
    except Exception:
        pass
    # alignment aggregate (per-episode means weighted by rows compared)
    def agg_align(recs_list):
        out = {}
        keys = ["left_pos_mean_mm", "left_pos_max_mm", "right_pos_mean_mm", "right_pos_max_mm",
                "left_quat_max", "right_quat_max", "left_gripper_cmd_max_err", "right_gripper_cmd_max_err"]
        rows = sum(r.get("alignment", {}).get("rows_compared", 0) for r in recs_list)
        for k in keys:
            vals = [(r["alignment"][k], r["alignment"].get("rows_compared", 0)) for r in recs_list if "alignment" in r and k in r["alignment"]]
            if vals:
                w = sum(v[1] for v in vals) or 1
                out["weighted_mean_" + k] = round(sum(v[0] * v[1] for v in vals) / w, 4)
                if k.endswith("_max_mm") or k.endswith("_quat_max") or k.endswith("_max_err"):
                    out["max_" + k] = round(max(v[0] for v in vals), 6)
        out["rows_compared"] = rows
        return out
    recs_ok = list(ok.values())
    # pilot diagnostics aggregate (only if present)
    pilot = {}
    diag_recs = [r for r in recs_ok if "alignment_diagnostics" in r]
    if diag_recs:
        counts = {"-1": 0, "0": 0, "+1": 0}
        sums = {"-1": 0.0, "0": 0.0, "+1": 0.0}
        ns = {"-1": 0, "0": 0, "+1": 0}
        maxs = {"-1": 0.0, "0": 0.0, "+1": 0.0}
        row0 = {"left_pos_mm": [], "right_pos_mm": [], "left_gripper_cmd_err": []}
        for r in diag_recs:
            d = r["alignment_diagnostics"]
            for k in counts:
                counts[k] += d["offset_counts"][k]
                sums[k] += d["offset_pos_sum_mm"][k]
                ns[k] += d["offset_pos_n"][k]
                maxs[k] = max(maxs[k], d["offset_pos_max_mm"][k] or 0.0)
            if d.get("row0_vs_hdf5_row0"):
                for k in row0:
                    row0[k].append(d["row0_vs_hdf5_row0"][k])
        pilot = {
            "episodes": [{"task": r["task"], "stem": r["stem"], "rows": r["alignment_diagnostics"].get("rows"),
                          "offset_counts": r["alignment_diagnostics"]["offset_counts"],
                          "offset_pos_mean_mm": r["alignment_diagnostics"]["offset_pos_mean_mm"],
                          "offset_pos_max_mm": r["alignment_diagnostics"]["offset_pos_max_mm"],
                          "row0_vs_hdf5_row0": r["alignment_diagnostics"].get("row0_vs_hdf5_row0")} for r in diag_recs],
            "offset_counts": counts,
            "offset_pos_mean_mm": {k: (round(sums[k] / ns[k], 3) if ns[k] else None) for k in counts},
            "offset_pos_max_mm": {k: round(maxs[k], 3) for k in counts},
            "row0_vs_hdf5_row0": {k: {"mean": round(float(np.mean(v)), 3), "max": round(float(np.max(v)), 3)} for k, v in row0.items() if v},
        }
    # timings
    all_setup = [r["setup_s"] for r in recs_ok if r.get("setup_s") is not None]
    all_replay = [r["replay_s"] for r in recs_ok if r.get("replay_s") is not None]
    all_total = [r["total_s"] for r in recs_ok if r.get("total_s") is not None]
    summary = {
        "schema": "rolljepa.robotwin_v2_qpos.collection_summary.v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "out_root": str(out_root),
        "alignment_convention": PILOT_CONVENTION,
        "status": "complete" if not missing else ("partial" if ok else "failed"),
        "coverage": {
            "expected_episodes": len(expected), "collected_episodes": len(ok),
            "failed_episodes": len(failed), "missing_episodes": len(missing),
            "total_raw_rows_expected": total_raw if False else sum(by_split[s]["expected_raw_rows"] for s in by_split),
            "total_raw_rows_collected": total_raw, "total_valid_rows": total_valid,
            "total_invalid_rows": total_raw - total_valid,
        },
        "by_split": by_split,
        "by_task": by_task,
        "timings": {
            "worker_elapsed_s": sum(w["elapsed_s"] for w in worker_manifests if w.get("elapsed_s")),
            "records_elapsed_s_sum": round(sum(all_total), 1),
            "setup_s_sum": round(sum(all_setup), 1), "setup_s_mean": round(float(np.mean(all_setup)), 3) if all_setup else None,
            "replay_s_sum": round(sum(all_replay), 1), "replay_s_mean": round(float(np.mean(all_replay)), 3) if all_replay else None,
            "per_episode_total_s_mean": round(float(np.mean(all_total)), 2) if all_total else None,
            "per_episode_total_s_max": round(float(np.max(all_total)), 2) if all_total else None,
            "workers": worker_manifests,
        },
        "alignment": agg_align(recs_ok),
        "pilot_alignment": pilot,
        "missing": [{"split": e["split"], "task": e["task"], "scene": e["scene"], "episode": e["episode"], "stem": e["stem"]} for e in missing],
        "failures": [{"split": r["split"], "task": r["task"], "scene": r["scene"], "episode": r["episode"],
                      "errors": r.get("errors", [])} for r in failed],
        "notes": [
            "qpos is measured via entity.get_qpos() (arm joints) and gripper prismatic joint qpos mapped by gripper_scale; gripper cmd fields are normalized commands from get_*_arm_jointState()/HDF5",
            "eval_success/success_first_row only from replaying expert HDF5 actions; not a policy closed-loop result",
            "episode N maps to seed.txt entry N (archive <task>.zip : <task>/<scene>/seed.txt)",
            "source HDF5 rows are raw HDF5 rows (not retained-frame cache rows); align to retained frames using frames.i32",
        ],
    }
    array_schema = {
        "left_arm": "[T,6] float32 rad, measured revolute joint qpos (fl_joint1..6)",
        "right_arm": "[T,6] float32 rad (fr_joint1..6)",
        "left_gripper_norm": "[T] float32 [0,1], measured from raw gripper qpos via scale",
        "right_gripper_norm": "[T] float32 [0,1]",
        "left_gripper_raw": "[T] float32 m, measured prismatic gripper qpos (fl_joint7)",
        "right_gripper_raw": "[T] float32 m (fr_joint7)",
        "left_gripper_cmd": "[T] float32 normalized command (env get_left_gripper_val / HDF5 left_gripper)",
        "right_gripper_cmd": "[T] float32",
        "left_arm_target": "[T,6] float32 drive target after row t (from get_left_arm_jointState)",
        "right_arm_target": "[T,6] float32",
        "valid": "[T] bool: row measured (false => NaN in float arrays)",
        "row_index": "[T] int32 0..T-1 (HDF5 raw row)",
        "endpose_env": "[T,16] float32 env.get_arm_pose after row t: left_pose7,left_gripper_cmd,right_pose7,right_gripper_cmd",
        "endpose_*_err": "[T] float32 comparison vs HDF5 endpose row t (pos m, quat 1-|dot|, gripper cmd)",
        "take_action_cnt": "[T] int32 env.take_action_cnt after row t (-1 invalid)",
        "success_first_row": "scalar int32 first row where check_success returned True during replay (-1 none)",
        "success_flag": "[T] uint8 row >= success_first_row (within valid)",
        "seed": "scalar int64 seed from archive seed.txt",
    }
    manifest = {
        "schema": "rolljepa.robotwin_v2_qpos.manifest.v1",
        "created_at": summary["created_at"],
        "out_root": str(out_root),
        "alignment_convention": PILOT_CONVENTION,
        "array_schema": array_schema,
        "seed_mapping": "episode file number N -> N-th entry of archive <task>.zip:<task>/<scene>/seed.txt",
        "counts": summary["coverage"],
        "episodes": episodes,
        "missing": summary["missing"],
        "failures": summary["failures"],
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    (out_root / "collection_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    if pilot:
        (out_root / "alignment_diagnostics.json").write_text(json.dumps(pilot, indent=1, default=str))
    print(json.dumps(summary["coverage"], indent=1))
    print("WROTE", out_root / "manifest.json", out_root / "collection_summary.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--repo", default=str(REPO))
    p.add_argument("--out-root", default=str(DEFAULT_OUT))
    p.add_argument("--splits", nargs="+", default=SPLIT_ORDER, choices=SPLIT_ORDER)
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--episode-stems", nargs="+")
    p.add_argument("--worker-id", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--limit", type=int)
    p.add_argument("--alignment-diagnostics", action="store_true")
    p.add_argument("--pilot-out")
    p.add_argument("--manifest-name")
    p.add_argument("--merge", action="store_true")
    args = p.parse_args()
    if args.merge:
        merge_manifests(args)
    else:
        run_worker(args)


if __name__ == "__main__":
    main()