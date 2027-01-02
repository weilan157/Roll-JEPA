#!/usr/bin/env python3
"""Probe RoboTwin-raster observation interface (all cameras, one get_obs)."""
import argparse, json, os, sys, time, traceback
from pathlib import Path
import numpy as np, yaml

def read_yaml(p): return yaml.safe_load(Path(p).read_text())

def task_options(root, name, scene):
    config = Path(root)/"task_config"; args = read_yaml(config/(scene+".yml"))
    robot = read_yaml(config/"_embodiment_config.yml")["aloha-agilex"]["file_path"]
    camera = read_yaml(config/"_camera_config.yml")["D435"]
    args.update(task_name=name, task_config=scene, ckpt_setting="roll_jepa", policy_name="test_policy",
                eval_mode=True, eval_video_log=False, render_freq=0, head_camera_h=camera["h"],
                head_camera_w=camera["w"], dual_arm_embodied=True)
    for side in ("left","right"):
        args[side+"_robot_file"]=robot; args[side+"_embodiment_config"]=read_yaml(Path(root)/robot/"config.yml")
    return args

def build_state_30d(env, obs):
    r = env.robot
    def flat(x): return np.asarray(x, dtype=float).reshape(-1)
    def grip(side):
        ent = getattr(r, side+"_entity"); active = ent.get_active_joints()
        base = getattr(r, side+"_gripper")[0][0]
        raw = float(flat(ent.get_qpos())[active.index(base)])
        sc = getattr(r, side+"_gripper_scale")
        return raw, float(np.clip((raw-sc[0])/(sc[1]-sc[0]), 0, 1))
    lraw, lnorm = grip("left"); rraw, rnorm = grip("right")
    la = flat(r.get_left_arm_real_jointState())[:6]; ra = flat(r.get_right_arm_real_jointState())[:6]
    ep = obs["endpose"]
    left = np.concatenate([flat(ep["left_endpose"]), [float(flat(ep["left_gripper"])[0])], la, [lnorm]])
    right = np.concatenate([flat(ep["right_endpose"]), [float(flat(ep["right_gripper"])[0])], ra, [rnorm]])
    return np.concatenate([left, right]), dict(left_gripper_raw=lraw, right_gripper_raw=rraw, left_gripper_norm=lnorm, right_gripper_norm=rnorm)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root", default="/home/weiqi/RoboTwin-raster")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="/home/weiqi/robotwin_logs/raster_obs_probe.json")
    a=p.parse_args()
    root=Path(a.root).resolve()
    res=dict(root=str(root), seed=a.seed, env_vars={k: os.environ.get(k) for k in ("VK_ICD_FILENAMES","LD_LIBRARY_PATH","CUDA_VISIBLE_DEVICES")}, timings={}, errors=[])
    os.chdir(root); sys.path.insert(0, str(root))
    env=None
    try:
        import torch, sapien
        res["versions"]={"python": sys.version.split()[0], "torch": torch.__version__, "sapien": sapien.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
        try: res["sapien_device_summary"]=str(sapien.render.get_device_summary())
        except Exception as e: res["sapien_device_summary_error"]=repr(e)
        shader=[l.strip() for l in (root/"envs/_base_task.py").read_text().splitlines() if "set_camera_shader_dir" in l and not l.strip().startswith("#")]
        res["shader_line"]=shader
        from script.test_render import Sapien_TEST
        t0=time.time()
        try:
            Sapien_TEST(); res["sapien_test"]="passed"
        except SystemExit:
            res["sapien_test"]="failed(SystemExit)"
        res["timings"]["sapien_test_s"]=round(time.time()-t0,2)
        from envs.click_bell import click_bell
        opts=task_options(root, "click_bell", "demo_clean")
        env=click_bell()
        t0=time.time(); env.setup_demo(now_ep_num=0, seed=a.seed, is_test=True, **opts); res["timings"]["setup_demo_s"]=round(time.time()-t0,2)
        env.step_lim=350
        t0=time.time(); obs=env.get_obs(); res["timings"]["get_obs_first_full_cameras_s"]=round(time.time()-t0,2)
        res["obs_keys"]=sorted(obs.keys()); res["observation_groups"]=sorted(obs["observation"].keys())
        res["endpose_keys"]=sorted(obs["endpose"].keys())
        res["joint_action_keys"]=sorted(obs["joint_action"].keys())
        res["joint_action_vector_shape"]=list(np.asarray(obs["joint_action"]["vector"]).shape)
        res["pointcloud_shape"]=list(np.asarray(obs["pointcloud"]).shape)
        cams={}
        for cam, data in obs["observation"].items():
            rgb=data.get("rgb")
            if rgb is None: cams[cam]={"has_rgb":False, "keys":sorted(data.keys())}; continue
            rgb=np.asarray(rgb)
            cams[cam]={"rgb_shape":list(rgb.shape), "dtype":str(rgb.dtype), "mean":[round(float(x),2) for x in rgb.reshape(-1,3).mean(0)], "std":[round(float(x),2) for x in rgb.reshape(-1,3).std(0)], "min":int(rgb.min()), "max":int(rgb.max()), "unique_colors":int(len(np.unique(rgb.reshape(-1,3), axis=0))), "keys":sorted(data.keys()), "intrinsic_shape":list(np.asarray(data.get("intrinsic_cv")).shape) if data.get("intrinsic_cv") is not None else None}
            try:
                from PIL import Image
                Image.fromarray(rgb).save(f"/home/weiqi/robotwin_logs/raster_obs_{cam}.png")
            except Exception: pass
        res["cameras"]=cams
        state30, extra = build_state_30d(env, obs)
        res["state_30d"]={"shape":list(state30.shape), "dtype":str(state30.dtype), "finite":bool(np.isfinite(state30).all()), "min":round(float(state30.min()),5), "max":round(float(state30.max()),5), "layout":"[left endpose7, left gripper_cmd, left arm qpos6, left gripper norm, right endpose7, right gripper_cmd, right arm qpos6, right gripper norm]", "values_extra":{k:round(float(v),5) for k,v in extra.items()}}
        res["endpose_values"]={k:(list(np.round(np.asarray(v,dtype=float).reshape(-1),4)) if np.asarray(v).size>1 else round(float(np.asarray(v).reshape(-1)[0]),4)) for k,v in obs["endpose"].items()}
        # second full-camera obs to estimate steady-state render time
        t0=time.time(); obs2=env.get_obs(); res["timings"]["get_obs_second_full_cameras_s"]=round(time.time()-t0,2)
        rgb2=np.asarray(obs2["observation"]["head_camera"]["rgb"]); rgb1=np.asarray(obs["observation"]["head_camera"]["rgb"])
        res["obs1_vs_obs2_head_mae"]=float(np.abs(rgb1.astype(float)-rgb2.astype(float)).mean())
        res["timings"]["total_s"]=round(sum(v for v in res["timings"].values() if isinstance(v,(int,float))),2)
    except Exception:
        res["fatal"]=traceback.format_exc(); traceback.print_exc()
    finally:
        try:
            if env is not None: env.close_env()
        except Exception: pass
        Path(a.out).write_text(json.dumps(res, indent=2, default=str))
        print("WROTE", a.out, flush=True)
        print(json.dumps({k:v for k,v in res.items() if k not in ("fatal","errors")}, indent=1, default=str)[:5000])

if __name__=="__main__":
    main()