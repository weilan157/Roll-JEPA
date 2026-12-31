"""Datasets for the complex-task architecture experiments.

``ArchDataset`` indexes LIBERO episodes in the same way as
``dataloader.libero_dataset.LiberoJointJEPAProprioDataset`` (sorted task
directories, ``demo_<data_mode>/data/*.hdf5``, episodes of length >= 2) and
adds the pieces needed by the architecture study:

* multi-camera observations (wrist and/or converted agentview),
* a short observation history ending at the anchor (and at the future anchor),
* reward / success / progress targets derived from the raw LIBERO rewards and
  dones stored in the converted HDF5 files.

It accepts both rendered wrist-only suites (no ``rewards``/``dones`` -- pass
``require_rewards=False``) and converted multi-view suites produced by
``build_multiview_data.py``.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

from utils.image_preprocess_roll_jepa import decode_rgb_png, prepare_libero_rgb_uint8

_MISSING = object()

__all__ = ["ArchDataset", "create_arch_dataset", "collate_fn"]


def _cfg_get(node: Any, key: str, default: Any = _MISSING) -> Any:
    """Read a config field from OmegaConf nodes or plain mappings/objects."""
    if hasattr(node, "get"):
        try:
            value = node.get(key, _MISSING)
        except (TypeError, ValueError):
            value = _MISSING
        if value is not _MISSING:
            return value
    if isinstance(node, Mapping) and key in node:
        return node[key]
    if hasattr(node, key):
        return getattr(node, key)
    if default is not _MISSING:
        return default
    raise KeyError(key)


def _normalize_dataset_dirs(
    dataset_dirs: Any, task_suites: tuple[str, ...]
) -> dict[str, str]:
    if isinstance(dataset_dirs, (str, Path)):
        if len(task_suites) != 1:
            raise ValueError(
                "dataset_dirs is a single path but task_suites has "
                f"{len(task_suites)} entries; pass a mapping instead"
            )
        return {task_suites[0]: str(dataset_dirs)}
    if hasattr(dataset_dirs, "items"):
        items = list(dataset_dirs.items())
    else:
        items = list(dict(dataset_dirs).items())
    return {str(key): str(value) for key, value in items}


class ArchDataset(Dataset):
    """Episode-indexed dataset for the complex-task architecture experiments.

    Parameters mirror the existing LIBERO dataset where possible.  For every
    frame index the sample provides the current anchor ``t`` (with its clipped
    history window), the future anchor ``min(t + action_chunk_size, length - 1)``
    (with its own clipped history window), padded action chunks, proprio
    states, and reward-derived targets:

    ``return_to_go``
        ``sum_{k>=0} gamma**k * rewards[t + k]`` over the episode.
    ``success_to_go``
        1.0 if ``dones[t:]`` contains a success or ``rewards[t:].sum() > 0``,
        else 0.0.
    ``progress``
        ``t / max(length - 1, 1)``.

    ``rewards``/``dones`` are read from the episode HDF5 when present.  When
    they are absent, ``require_rewards=True`` raises a clear error and
    ``require_rewards=False`` treats the missing signals as zeros.
    """

    def __init__(
        self,
        dataset_dirs: Any,
        task_suites: Any,
        camera_names: Any = ("robot0_eye_in_hand",),
        image_size: Any = (224, 224),
        action_chunk_size: int = 16,
        data_mode: str = "clean",
        history: int = 1,
        use_proprio: bool = True,
        require_rewards: bool = True,
        hdf5_cache_size: int = 8,
        gamma: float = 0.9,
    ):
        self.file_cache: OrderedDict[Path, h5py.File] = OrderedDict()

        if isinstance(task_suites, str):
            task_suites = (task_suites,)
        self.task_suites = tuple(str(suite) for suite in task_suites)
        if not self.task_suites:
            raise ValueError("task_suites must not be empty")
        self.dataset_dirs = _normalize_dataset_dirs(dataset_dirs, self.task_suites)

        if isinstance(camera_names, str):
            camera_names = (camera_names,)
        self.camera_names = tuple(str(name) for name in camera_names)
        if not self.camera_names:
            raise ValueError("camera_names must not be empty")

        self.image_size = tuple(int(v) for v in image_size)
        if len(self.image_size) != 2:
            raise ValueError(f"image_size must have two entries, got {image_size}")
        if len(set(self.camera_names)) != len(self.camera_names):
            raise ValueError(f"duplicate camera names: {self.camera_names}")

        self.action_chunk_size = int(action_chunk_size)
        if self.action_chunk_size < 1:
            raise ValueError(
                f"action_chunk_size must be >= 1, got {action_chunk_size}"
            )
        self.history = int(history)
        if self.history < 1:
            raise ValueError(f"history must be >= 1, got {history}")
        self.data_mode = str(data_mode)
        self.use_proprio = bool(use_proprio)
        self.require_rewards = bool(require_rewards)
        self.hdf5_cache_size = int(hdf5_cache_size)
        if self.hdf5_cache_size < 0:
            raise ValueError(
                f"hdf5_cache_size must be >= 0 (0 disables caching), got {hdf5_cache_size}"
            )
        self.gamma = float(gamma)

        self.task_names: list[str] = []
        self.task_to_id: dict[str, int] = {}
        self.episodes: list[tuple[Path, int, int]] = []
        self._episode_has_rewards: list[bool] = []
        self._episode_has_dones: list[bool] = []

        split_name = f"demo_{self.data_mode}"
        for suite in self.task_suites:
            if suite not in self.dataset_dirs:
                raise KeyError(
                    f"dataset_dirs is missing an entry for task suite {suite!r}"
                )
            suite_dir = Path(self.dataset_dirs[suite])
            if not suite_dir.is_dir():
                raise FileNotFoundError(
                    f"dataset directory for task suite {suite!r} not found: {suite_dir}"
                )
            suite_episodes = 0
            task_dirs = sorted(
                (path for path in suite_dir.iterdir() if path.is_dir()),
                key=lambda path: path.name,
            )
            for task_dir in task_dirs:
                files = sorted(
                    (task_dir / split_name / "data").glob("*.hdf5"),
                    key=lambda path: path.name,
                )
                if not files:
                    continue
                task_name = task_dir.name
                if task_name in self.task_to_id:
                    raise ValueError(f"Duplicate task name across suites: {task_name}")
                task_id = len(self.task_names)
                self.task_names.append(task_name)
                self.task_to_id[task_name] = task_id
                for path in files:
                    info = self._inspect_episode(path)
                    if info is None:
                        continue
                    length, has_rewards, has_dones = info
                    self.episodes.append((path, task_id, length))
                    self._episode_has_rewards.append(has_rewards)
                    self._episode_has_dones.append(has_dones)
                    suite_episodes += 1
            if suite_episodes == 0:
                raise ValueError(f"No episodes found under {suite_dir}")

        if not self.episodes:
            raise ValueError(
                f"No episodes found for task_suites={self.task_suites} "
                f"under dataset_dirs={self.dataset_dirs}"
            )
        self.episode_lengths = np.array(
            [episode[2] for episode in self.episodes], dtype=np.int64
        )
        self.episode_ends = np.cumsum(self.episode_lengths)
        self.episode_starts = self.episode_ends - self.episode_lengths
        self._gamma_powers = self.gamma ** np.arange(
            int(self.episode_lengths.max()), dtype=np.float64
        )

    # ------------------------------------------------------------------
    # Validation / indexing helpers
    # ------------------------------------------------------------------

    def _inspect_episode(self, path: Path) -> tuple[int, bool, bool] | None:
        """Validate one episode file and return (length, has_rewards, has_dones).

        Returns ``None`` for episodes shorter than two frames (which the
        episode indexing skips, matching the existing LIBERO dataset).
        """
        with h5py.File(path, "r") as file:
            if "action" not in file:
                raise ValueError(f"{path}: missing 'action' dataset")
            action = file["action"]
            if action.ndim < 1:
                raise ValueError(f"{path}: action must be at least 1-D, got {action.shape}")
            if int(action.shape[0]) < 2:
                return None
            length = int(action.shape[0])

            if "observation" not in file or not isinstance(
                file["observation"], h5py.Group
            ):
                raise ValueError(f"{path}: missing 'observation' group")
            observations = file["observation"]
            available = sorted(observations.keys())
            for camera in self.camera_names:
                camera_group = observations.get(camera)
                if not isinstance(camera_group, h5py.Group) or "rgb" not in camera_group:
                    raise ValueError(
                        f"{path}: missing camera 'observation/{camera}/rgb' "
                        f"(available cameras: {available}); use a converted multi-view "
                        "dataset or adjust camera_names"
                    )
                rgb = camera_group["rgb"]
                if rgb.ndim < 1 or int(rgb.shape[0]) != length:
                    raise ValueError(
                        f"{path}: camera {camera!r} has shape {rgb.shape} but action "
                        f"has length {length}"
                    )

            if self.use_proprio:
                if "proprio" not in file:
                    raise ValueError(
                        f"{path}: missing 'proprio' dataset (set use_proprio=False "
                        "to skip proprioception)"
                    )
                proprio = file["proprio"]
                if (
                    proprio.ndim != 2
                    or int(proprio.shape[0]) != length
                    or int(proprio.shape[1]) < 7
                ):
                    raise ValueError(
                        f"{path}: expected proprio shape ({length}, >=7), got "
                        f"{proprio.shape}"
                    )

            has_rewards = "rewards" in file
            has_dones = "dones" in file
            for key, present in (("rewards", has_rewards), ("dones", has_dones)):
                if not present:
                    continue
                dataset = file[key]
                if dataset.ndim != 1 or int(dataset.shape[0]) != length:
                    raise ValueError(
                        f"{path}: expected {key!r} shape ({length},), got "
                        f"{dataset.shape}"
                    )
            if self.require_rewards and not has_rewards:
                raise ValueError(
                    f"{path}: missing 'rewards' dataset but require_rewards=True; "
                    "convert the suite with build_multiview_data.py or construct "
                    "ArchDataset(require_rewards=False)"
                )
            return length, has_rewards, has_dones

    def __len__(self) -> int:
        return int(self.episode_ends[-1])

    def _locate(self, index: int) -> tuple[int, int]:
        total = len(self)
        if index < 0:
            index += total
        if index < 0 or index >= total:
            raise IndexError(
                f"index {index} out of range for dataset of length {total}"
            )
        episode_index = int(np.searchsorted(self.episode_ends, index, side="right"))
        anchor = int(index - int(self.episode_starts[episode_index]))
        return episode_index, anchor

    @staticmethod
    def _read_indices(dataset: Any, indices: np.ndarray) -> np.ndarray:
        unique, inverse = np.unique(np.asarray(indices, dtype=np.int64), return_inverse=True)
        return np.asarray(dataset[unique])[inverse]

    def _action_indices(self, anchor: int, length: int) -> tuple[np.ndarray, np.ndarray]:
        indices = np.arange(anchor, anchor + self.action_chunk_size, dtype=np.int64)
        mask = indices < length
        return np.clip(indices, 0, length - 1), mask

    def _history_indices(self, anchor: int, length: int) -> np.ndarray:
        indices = np.arange(
            anchor - self.history + 1, anchor + 1, dtype=np.int64
        )
        return np.clip(indices, 0, length - 1)

    # ------------------------------------------------------------------
    # HDF5 file cache
    # ------------------------------------------------------------------

    @staticmethod
    def _is_open(file: h5py.File) -> bool:
        try:
            return bool(file.id.valid)
        except Exception:  # noqa: BLE001 - a closed/invalid handle is simply reopened
            return False

    def _get_file(self, path: Path) -> h5py.File:
        if self.hdf5_cache_size <= 0:
            return h5py.File(path, "r")
        cached = self.file_cache.get(path)
        if cached is not None:
            if self._is_open(cached):
                self.file_cache.move_to_end(path)
                return cached
            self.file_cache.pop(path, None)
        file = h5py.File(path, "r")
        self.file_cache[path] = file
        while len(self.file_cache) > self.hdf5_cache_size:
            _, oldest = self.file_cache.popitem(last=False)
            try:
                oldest.close()
            except Exception:  # noqa: BLE001 - best effort eviction
                pass
        return file

    def close(self) -> None:
        """Close all cached HDF5 handles.  Safe to call repeatedly."""
        for file in list(self.file_cache.values()):
            try:
                file.close()
            except Exception:  # noqa: BLE001 - best effort shutdown
                pass
        self.file_cache.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001 - interpreter shutdown
            pass

    # ------------------------------------------------------------------
    # Image loading
    # ------------------------------------------------------------------

    def _prepare_rgb(self, rgb: np.ndarray, camera: str) -> np.ndarray:
        if (
            not isinstance(rgb, np.ndarray)
            or rgb.ndim != 3
            or int(rgb.shape[2]) != 3
            or rgb.dtype != np.uint8
        ):
            shape = getattr(rgb, "shape", None)
            dtype = getattr(rgb, "dtype", None)
            raise ValueError(
                f"Expected HWC uint8 RGB image for camera {camera!r}, got "
                f"{shape} {dtype}"
            )
        return prepare_libero_rgb_uint8(rgb, camera, self.image_size)

    def _read_history(
        self, file: h5py.File, camera: str, indices: np.ndarray
    ) -> np.ndarray:
        """Return a (history, 3, H, W) uint8 CHW stack for one camera."""
        dataset = file["observation"][camera]["rgb"]
        if dataset.ndim == 4:
            unique, inverse = np.unique(indices, return_inverse=True)
            frames = np.asarray(dataset[unique])[inverse]
            if (
                frames.ndim != 4
                or int(frames.shape[3]) != 3
                or frames.dtype != np.uint8
            ):
                raise ValueError(
                    f"Expected HWC uint8 RGB frames for camera {camera!r}, got "
                    f"{frames.shape} {frames.dtype}"
                )
            return np.stack(
                [self._prepare_rgb(frame, camera) for frame in frames], axis=0
            )

        # Encoded frames (e.g. JPEG/PNG bytes stored per timestep).
        frames = []
        for index in indices:
            index = int(index)
            buffer = dataset[index]
            if isinstance(buffer, np.ndarray) and buffer.ndim == 3:
                rgb = buffer
            else:
                try:
                    rgb = decode_rgb_png(buffer)
                except Exception as exc:  # noqa: BLE001 - add frame context
                    raise ValueError(
                        f"Failed to decode camera {camera!r} frame {index}: {exc}"
                    ) from exc
            frames.append(self._prepare_rgb(rgb, camera))
        return np.stack(frames, axis=0)

    def _read_pixels(self, file: h5py.File, indices: np.ndarray) -> np.ndarray:
        """Return (history, C, 3, H, W) uint8 pixels for all cameras."""
        frames = [
            self._read_history(file, camera, indices) for camera in self.camera_names
        ]
        # Each entry is (history, 3, H, W); stack along the camera axis.
        pixels = np.stack(frames, axis=1)
        return np.ascontiguousarray(pixels)

    # ------------------------------------------------------------------
    # Sample construction
    # ------------------------------------------------------------------

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        episode_index, anchor = self._locate(index)
        path, task_id, length = self.episodes[episode_index]
        has_rewards = self._episode_has_rewards[episode_index]
        has_dones = self._episode_has_dones[episode_index]
        chunk = self.action_chunk_size

        action_indices, action_mask = self._action_indices(anchor, length)
        next_indices, next_mask = self._action_indices(anchor + chunk, length)
        future_anchor = min(anchor + chunk, length - 1)
        future_observation_mask = bool(anchor + chunk < length)

        history_indices = self._history_indices(anchor, length)
        future_history_indices = self._history_indices(future_anchor, length)

        file = self._get_file(path)
        close_after = self.hdf5_cache_size <= 0
        try:
            actions = np.asarray(
                self._read_indices(file["action"], action_indices), dtype=np.float32
            )
            next_actions = np.asarray(
                self._read_indices(file["action"], next_indices), dtype=np.float32
            )
            actions = actions * action_mask[:, None].astype(np.float32)
            next_actions = next_actions * next_mask[:, None].astype(np.float32)

            poses: dict[str, torch.Tensor] = {}
            if self.use_proprio:
                proprio = file["proprio"]
                state = np.asarray(proprio[anchor, :7], dtype=np.float32).reshape(1, 7)
                future_state = np.asarray(
                    proprio[future_anchor, :7], dtype=np.float32
                ).reshape(1, 7)
                poses = {
                    "state": torch.from_numpy(np.ascontiguousarray(state)),
                    "future_state": torch.from_numpy(np.ascontiguousarray(future_state)),
                }

            pixel_values = self._read_pixels(file, history_indices)
            future_pixel_values = self._read_pixels(file, future_history_indices)

            remaining = length - anchor
            if has_rewards:
                rewards = np.asarray(
                    file["rewards"][anchor:], dtype=np.float64
                ).reshape(-1)
            else:
                rewards = np.zeros(remaining, dtype=np.float64)
            if int(rewards.shape[0]) != remaining:
                raise ValueError(
                    f"{path}: rewards tail length {rewards.shape[0]} does not match "
                    f"remaining episode length {remaining}"
                )
            if has_dones:
                dones = np.asarray(file["dones"][anchor:]).reshape(-1)
                if int(dones.shape[0]) != remaining:
                    raise ValueError(
                        f"{path}: dones tail length {dones.shape[0]} does not match "
                        f"remaining episode length {remaining}"
                    )
                success = bool(np.any(dones)) or float(rewards.sum()) > 0.0
            else:
                success = float(rewards.sum()) > 0.0
        finally:
            if close_after:
                try:
                    file.close()
                except Exception:  # noqa: BLE001 - best effort
                    pass

        return_to_go = float(
            np.dot(self._gamma_powers[: rewards.shape[0]], rewards)
        )
        return {
            "pixel_values": torch.from_numpy(pixel_values),
            "future_pixel_values": torch.from_numpy(future_pixel_values),
            "future_observation_mask": torch.tensor(
                future_observation_mask, dtype=torch.bool
            ),
            **poses,
            "action_sequence": torch.from_numpy(actions),
            "action_mask": torch.from_numpy(action_mask),
            "next_action_sequence": torch.from_numpy(next_actions),
            "next_action_mask": torch.from_numpy(next_mask),
            "task_id": torch.tensor(task_id, dtype=torch.long),
            "return_to_go": torch.tensor(return_to_go, dtype=torch.float32),
            "success_to_go": torch.tensor(float(success), dtype=torch.float32),
            "progress": torch.tensor(
                float(anchor) / float(max(length - 1, 1)), dtype=torch.float32
            ),
            "anchor": torch.tensor(anchor, dtype=torch.long),
            "episode_length": torch.tensor(length, dtype=torch.long),
        }


def create_arch_dataset(
    config: Any,
    history: int = 1,
    require_rewards: bool = True,
    camera_names: Any = None,
    gamma: float | None = None,
) -> ArchDataset:
    """Build an :class:`ArchDataset` from an experiment config (OmegaConf).

    Reads ``dataset.dataset_dirs``, ``dataset.task_suites``,
    ``dataset.camera_names``, ``dataset.image_size``, ``dataset.data_mode``,
    ``common.action_chunk_size``, ``model.use_proprio`` and
    ``system.hdf5_cache_size``.  ``camera_names`` overrides the config value
    when given; ``gamma`` defaults to ``dataset.gamma`` if present, else 0.9.
    """
    dataset_cfg = _cfg_get(config, "dataset")
    dataset_dirs = _cfg_get(dataset_cfg, "dataset_dirs")
    task_suites = list(_cfg_get(dataset_cfg, "task_suites"))
    if camera_names is None:
        camera_names = _cfg_get(dataset_cfg, "camera_names", ("robot0_eye_in_hand",))
    if isinstance(camera_names, str):
        camera_names = (camera_names,)
    image_size = tuple(_cfg_get(dataset_cfg, "image_size", (224, 224)))
    data_mode = _cfg_get(dataset_cfg, "data_mode", "clean")
    action_chunk_size = _cfg_get(_cfg_get(config, "common"), "action_chunk_size")
    use_proprio = _cfg_get(_cfg_get(config, "model"), "use_proprio")
    system_cfg = _cfg_get(config, "system", {})
    hdf5_cache_size = _cfg_get(system_cfg, "hdf5_cache_size", 8)
    if gamma is None:
        gamma = _cfg_get(dataset_cfg, "gamma", 0.9)
    return ArchDataset(
        dataset_dirs=dataset_dirs,
        task_suites=task_suites,
        camera_names=tuple(camera_names),
        image_size=image_size,
        action_chunk_size=action_chunk_size,
        data_mode=data_mode,
        history=history,
        use_proprio=use_proprio,
        require_rewards=require_rewards,
        hdf5_cache_size=hdf5_cache_size,
        gamma=gamma,
    )


collate_fn = default_collate
