import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from utils.robotwin_inputs import rgb_chw
from benchmarks.robotwin.prepare import REFERENCE_VECTORS, inventory


def read_images(path, offsets, cameras, frames, size):
    images = []

    # Match LiLa-WAM: compressed RoboTwin frames already decode in RGB order.
    def decode(buf):
        return rgb_chw(cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR), size)

    if all(offsets):
        with path.open("rb", buffering=0) as f:
            for offset, stride in offsets:
                pair = []
                for t in frames:
                    f.seek(offset + stride * t)
                    pair.append(decode(f.read(stride)))
                images.append(pair)
    else:
        with h5py.File(path, "r") as f:
            for camera in cameras:
                dataset = f["observation"][camera]["rgb"]
                images.append([decode(dataset[t]) for t in frames])
    return torch.from_numpy(np.stack(images, axis=1))  # [time,cameras,3,H,W]


class RoboTwinDataset(Dataset):
    def __init__(self, config):
        cfg = config.dataset
        self.chunk = config.common.action_chunk_size
        self.action_shift = int(cfg.get("action_shift", 0))
        if self.action_shift not in (0, 1):
            raise ValueError("dataset.action_shift must be 0 (legacy) or 1 (causal next action)")
        self.use_proprio = config.model.use_proprio
        self.cameras = list(cfg.camera_names)
        self.size = tuple(cfg.image_size)
        self.root = Path(cfg.dataset_dir)
        index = json.loads(Path(cfg.index_path).read_text())
        meta = index["meta"]
        if cfg.get("verify_reference", True) and meta.get("vector_sha256") != REFERENCE_VECTORS:
            raise ValueError("This cache does not match the reference action and state vectors")
        self.task_names, paths = inventory(cfg)
        self.episodes = index["episodes"]
        stats = json.loads(Path(cfg.norm_stats_path).read_text())["robotwin2"]
        if (
            meta != stats["meta"]
            or meta["task_names"] != self.task_names
            or meta["camera_names"] != self.cameras
            or meta["data_mode"] != cfg.data_mode
            or meta["dataset_dir"] != str(self.root.resolve())
            or len(paths) != len(self.episodes)
        ):
            raise RuntimeError("Dataset changed. Run python -m benchmarks.robotwin.prepare again.")
        for path, (rel, task_id, _, size, mtime, _) in zip(paths, self.episodes):
            stat = path.stat()
            if (
                path != self.root / rel
                or (size, mtime) != (stat.st_size, stat.st_mtime_ns)
                or self.task_names[task_id] != Path(rel).parts[0]
            ):
                raise RuntimeError(
                    f"Stale HDF5 index for {path}. Rebuild with python -m benchmarks.robotwin.prepare"
                )
        self.ends = np.cumsum([e[2] for e in self.episodes], dtype=np.int64)
        self.vectors = np.memmap(cfg.vectors_path, dtype=np.float32, mode="r").reshape(-1, 30)
        if len(self.vectors) != len(self) or len(self) != meta["total_frames"]:
            raise ValueError("Incomplete action/state cache")
        self.frames = np.memmap(Path(cfg.index_path).with_name("frames.i32"), dtype=np.int32, mode="r")
        if len(self.frames) != len(self):
            raise ValueError("Incomplete source frame index")
        self.qpos_vectors = None
        qpos_path = cfg.get("qpos_vectors_path", None)
        if qpos_path:
            self.qpos_vectors = np.memmap(
                qpos_path, dtype=np.float32, mode="r"
            ).reshape(-1, 14)
            if len(self.qpos_vectors) != len(self):
                raise ValueError("Incomplete qpos state cache")
        self.steps = np.arange(2 * self.chunk)

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, idx):
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        ep = int(self.ends.searchsorted(idx, side="right"))
        rel, task_id, length, _, _, offsets = self.episodes[ep]
        start = int(self.ends[ep]) - length
        t = int(idx) - start
        h = self.chunk
        offset = getattr(self, "action_shift", 0)
        future = min(t + h, length - 1)
        future_valid = t + h < length
        frames = (int(self.frames[idx]), int(self.frames[start + future]))
        pixels = read_images(self.root / rel, offsets, self.cameras, frames, self.size)
        current_indices = t + offset + np.arange(h)
        next_indices = t + h + offset + np.arange(h)
        current_mask = torch.from_numpy(current_indices < length)
        next_mask = torch.from_numpy(next_indices < length)
        # Clamp at the last real action as in LiLa-WAM. Invalid targets are masked.
        current_actions = torch.from_numpy(
            self.vectors[start + np.minimum(current_indices, length - 1), :14]
        )
        next_actions = torch.from_numpy(
            self.vectors[start + np.minimum(next_indices, length - 1), :14]
        )
        # History: with action_shift=0 this is the legacy a_{t-1} (masked at
        # t=0); with action_shift=1 the last executed/active command at
        # observation row t is a_t (target starts at a_{t+1}).  At t=0 of the
        # causal protocol the current drive target is a_0 (home target, both
        # grippers open=1), so the history is valid at t=0 as well.  The next
        # branch likewise uses a_{t+h} (the command active at the future
        # observation row t+h) and its target starts at a_{t+h+1}.
        previous_index = start + min(max(t + offset - 1, 0), length - 1)
        next_previous_index = start + min(t + h + offset - 1, length - 1)
        previous_valid = (t + offset - 1) >= 0
        next_previous_valid = future_valid
        previous_action = (
            torch.from_numpy(np.array(self.vectors[previous_index, :14], dtype=np.float32))
            if previous_valid
            else torch.zeros(14, dtype=torch.float32)
        )
        next_previous_action = (
            torch.from_numpy(np.array(self.vectors[next_previous_index, :14], dtype=np.float32))
            if next_previous_valid
            else torch.zeros(14, dtype=torch.float32)
        )
        sample = dict(
            pixel_values=pixels[0],
            future_pixel_values=pixels[1],
            action_sequence=current_actions,
            action_mask=current_mask,
            next_action_sequence=next_actions,
            next_action_mask=next_mask,
            future_observation_mask=future_valid,
            previous_action=previous_action,
            previous_action_mask=torch.tensor(previous_valid, dtype=torch.bool),
            next_previous_action=next_previous_action,
            next_previous_action_mask=torch.tensor(next_previous_valid, dtype=torch.bool),
            task_id=task_id,
        )
        if self.use_proprio:
            poses = torch.from_numpy(self.vectors[[idx, start + future], 14:])
            qpos_vectors = getattr(self, "qpos_vectors", None)
            if qpos_vectors is None:
                sample.update(state=poses[:1], future_state=poses[1:])
            else:
                # A2: per-arm state becomes [endpose(7), gripper(1), measured qpos(6), measured gripper(1)].
                qpos = torch.from_numpy(
                    np.array(qpos_vectors[[idx, start + future]], dtype=np.float32)
                )
                state = torch.cat(
                    [poses[0, :8], qpos[0, :7], poses[0, 8:], qpos[0, 7:]], dim=0
                ).unsqueeze(0)
                future_state = torch.cat(
                    [poses[1, :8], qpos[1, :7], poses[1, 8:], qpos[1, 7:]], dim=0
                ).unsqueeze(0)
                sample.update(
                    state=state,
                    future_state=future_state,
                    current_qpos=qpos[0],
                    future_qpos=qpos[1],
                )
        return sample


def create_jepa_dataset(config):
    cv2.setNumThreads(1)
    return RoboTwinDataset(config)
