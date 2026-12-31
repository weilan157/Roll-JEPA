"""Build multi-view LIBERO HDF5 episodes from rendered wrist-only datasets.

The rendered datasets (``<rendered-dir>/<task>/demo_clean/data/*.hdf5``) contain
the wrist camera, actions, proprio, gripper_qpos and states.  The raw LIBERO
HDF5 file referenced by ``attrs['source_file']`` / ``attrs['source_group']``
contains the agentview camera and the reward / done signals.

For every rendered episode this script writes
``<out-dir>/<task>/demo_clean/data/<same filename>`` with:

* the rendered arrays copied verbatim (``action``, ``proprio``,
  ``gripper_qpos``, ``states`` and ``observation/robot0_eye_in_hand/rgb``),
* ``observation/agentview/rgb`` rendered from the raw 128x128 agentview RGB
  with the same 180 degree rotation used at evaluation time and resized to
  224x224,
* ``rewards`` and ``dones`` copied from the raw episode,
* metadata attributes (``schema``, ``source_file``, ``source_group``,
  ``last_state_success``).

Outputs are written to a temporary file in the destination directory and
atomically renamed into place, so interrupted conversions never leave a
half-written HDF5 file under the final name.

Usage::

    python experiments/qwen35_fusion/arch/build_multiview_data.py \
        --rendered-dir /path/to/libero_goal_hdf5_224 \
        --out-dir /path/to/libero_goal_multiview_224 \
        --workers 4 --skip-existing
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.image_preprocess_roll_jepa import (  # noqa: E402
    decode_rgb_png,
    prepare_libero_rgb_uint8,
    resize_rgb,
)

LOGGER = logging.getLogger(__name__)

SCHEMA = "multiview_224_v1"
IMAGE_SIZE = (224, 224)
DEFAULT_DATA_MODE = "clean"
WRIST_CAMERA = "robot0_eye_in_hand"
AGENTVIEW_CAMERA = "agentview"
RENDERED_ARRAYS = ("action", "proprio", "gripper_qpos", "states")

__all__ = [
    "SCHEMA",
    "IMAGE_SIZE",
    "ConversionError",
    "MissingRawSourceError",
    "convert_episode",
    "convert_suite",
    "main",
]


class ConversionError(RuntimeError):
    """Raised when a rendered/raw episode cannot be converted."""


class MissingRawSourceError(ConversionError):
    """Raised when the raw source of a rendered episode is missing or unknown."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _as_str(value: Any) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    return str(value)


def _attr_str(attrs: dict[str, Any], key: str) -> str | None:
    if key not in attrs or attrs[key] is None:
        return None
    value = _as_str(attrs[key]).strip()
    return value or None


def _attr_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode("utf-8")
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    return default


def _read_rendered_wrist(
    dataset: Any,
    rendered_path: Path,
    length: int,
    image_size: tuple[int, int],
) -> np.ndarray:
    """Return the rendered wrist camera as (T, H, W, 3) uint8 HWC frames."""
    if dataset.ndim == 4:
        if int(dataset.shape[0]) != length:
            raise ConversionError(
                f"{rendered_path}: rendered wrist has {dataset.shape[0]} frames "
                f"but action has {length}"
            )
        if dataset.dtype != np.uint8 or int(dataset.shape[3]) != 3:
            raise ConversionError(
                f"{rendered_path}: rendered wrist must be HWC uint8 RGB, got "
                f"{dataset.shape} {dataset.dtype}"
            )
        frames = np.asarray(dataset[()])
        if frames.ndim != 4 or frames.dtype != np.uint8 or frames.shape[3] != 3:
            raise ConversionError(
                f"{rendered_path}: unexpected rendered wrist data {frames.shape} {frames.dtype}"
            )
        if (int(frames.shape[2]), int(frames.shape[1])) == tuple(image_size):
            return np.ascontiguousarray(frames)
        resized = [resize_rgb(frame, image_size) for frame in frames]
        return np.ascontiguousarray(np.stack(resized, axis=0))

    # Encoded frames (e.g. JPEG/PNG bytes stored per timestep).
    if dataset.ndim < 1 or int(dataset.shape[0]) != length:
        raise ConversionError(
            f"{rendered_path}: rendered wrist has unexpected shape {dataset.shape} "
            f"for an episode of length {length}"
        )
    frames = []
    for index in range(length):
        buffer = dataset[index]
        if isinstance(buffer, np.ndarray) and buffer.ndim == 3:
            rgb = buffer
        else:
            try:
                rgb = decode_rgb_png(buffer)
            except Exception as exc:  # noqa: BLE001 - add episode context
                raise ConversionError(
                    f"{rendered_path}: failed to decode wrist frame {index}: {exc}"
                ) from exc
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ConversionError(
                f"{rendered_path}: wrist frame {index} must be HWC uint8 RGB, "
                f"got {rgb.shape} {rgb.dtype}"
            )
        if (int(rgb.shape[1]), int(rgb.shape[0])) != tuple(image_size):
            rgb = resize_rgb(rgb, image_size)
        frames.append(np.ascontiguousarray(rgb))
    return np.ascontiguousarray(np.stack(frames, axis=0))


def _load_raw_multiview(
    raw_path: Path,
    raw_group: str,
    rendered_path: Path,
    length: int,
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read raw agentview / rewards / dones and build the 224x224 agentview."""
    raw_path = Path(raw_path)
    if not raw_path.is_file():
        raise MissingRawSourceError(
            f"{rendered_path}: raw source file not found: {raw_path} "
            f"(from attrs['source_file'])"
        )
    try:
        raw = h5py.File(raw_path, "r")
    except OSError as exc:
        raise MissingRawSourceError(
            f"{rendered_path}: cannot open raw source file {raw_path}: {exc}"
        ) from exc

    with raw:
        group = None
        for candidate in (_as_str(raw_group), "/" + _as_str(raw_group).lstrip("/")):
            if candidate in raw and isinstance(raw[candidate], h5py.Group):
                group = raw[candidate]
                break
        if group is None:
            raise MissingRawSourceError(
                f"{rendered_path}: raw source group {raw_group!r} not found in {raw_path}"
            )

        required = ("obs/agentview_rgb", "rewards", "dones")
        missing = [key for key in required if key not in group]
        if missing:
            raise ConversionError(
                f"{rendered_path}: raw group {raw_group!r} in {raw_path} is missing "
                f"{missing}"
            )
        agentview = np.asarray(group["obs/agentview_rgb"][()])
        rewards = np.asarray(group["rewards"][()])
        dones = np.asarray(group["dones"][()])

    if agentview.ndim != 4 or int(agentview.shape[3]) != 3 or agentview.dtype != np.uint8:
        raise ConversionError(
            f"{rendered_path}: raw obs/agentview_rgb must be (T, H, W, 3) uint8, "
            f"got {agentview.shape} {agentview.dtype}"
        )
    if int(agentview.shape[0]) != length:
        raise ConversionError(
            f"{rendered_path}: length mismatch: rendered length {length} vs raw "
            f"agentview length {agentview.shape[0]} in {raw_path} ({raw_group})"
        )
    for name, array in (("rewards", rewards), ("dones", dones)):
        if array.ndim != 1:
            raise ConversionError(
                f"{rendered_path}: raw {name} must be 1-D, got shape {array.shape} "
                f"in {raw_path} ({raw_group})"
            )
        if int(array.shape[0]) != length:
            raise ConversionError(
                f"{rendered_path}: length mismatch: rendered length {length} vs raw "
                f"{name} length {array.shape[0]} in {raw_path} ({raw_group})"
            )

    frames = []
    for index in range(length):
        frame = prepare_libero_rgb_uint8(
            agentview[index], AGENTVIEW_CAMERA, tuple(image_size), rotate=True
        )
        # prepare_libero_rgb_uint8 returns CHW; store HWC.
        frames.append(np.ascontiguousarray(frame.transpose(1, 2, 0)))
    agentview_out = np.ascontiguousarray(np.stack(frames, axis=0))
    return agentview_out, rewards, dones


def _write_output(
    out_path: Path,
    arrays: dict[str, np.ndarray],
    wrist: np.ndarray,
    agentview: np.ndarray,
    rewards: np.ndarray,
    dones: np.ndarray,
    *,
    source_file: str,
    source_group: str,
    last_state_success: bool,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(
        f".{out_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    )
    try:
        with h5py.File(tmp_path, "w") as out:
            for key in RENDERED_ARRAYS:
                out.create_dataset(key, data=arrays[key])
            observation = out.create_group("observation")
            observation.create_group(WRIST_CAMERA).create_dataset("rgb", data=wrist)
            observation.create_group(AGENTVIEW_CAMERA).create_dataset("rgb", data=agentview)
            out.create_dataset("rewards", data=rewards)
            out.create_dataset("dones", data=dones)
            out.attrs["schema"] = SCHEMA
            out.attrs["source_file"] = str(source_file)
            out.attrs["source_group"] = str(source_group)
            out.attrs["last_state_success"] = bool(last_state_success)
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# Public conversion API
# ---------------------------------------------------------------------------


def convert_episode(
    rendered_path: str | Path,
    out_path: str | Path,
    *,
    image_size: Sequence[int] = IMAGE_SIZE,
) -> dict[str, Any]:
    """Convert one rendered wrist-only episode into a multi-view episode.

    Returns a small record ``{"rendered", "output", "task", "length"}``.
    Raises :class:`MissingRawSourceError` when ``attrs['source_file']`` /
    ``attrs['source_group']`` is absent or the raw file/group does not exist,
    and :class:`ConversionError` for malformed or misaligned data.
    """
    rendered_path = Path(rendered_path)
    out_path = Path(out_path)
    image_size = tuple(int(v) for v in image_size)
    if len(image_size) != 2:
        raise ValueError(f"image_size must have two entries, got {image_size}")
    if not rendered_path.is_file():
        raise ConversionError(f"rendered episode not found: {rendered_path}")

    try:
        src = h5py.File(rendered_path, "r")
    except OSError as exc:
        raise ConversionError(f"cannot open rendered episode {rendered_path}: {exc}") from exc
    with src:
        missing = [key for key in RENDERED_ARRAYS if key not in src]
        if missing:
            raise ConversionError(
                f"{rendered_path}: rendered episode is missing dataset(s) {missing}"
            )
        arrays = {key: np.asarray(src[key][()]) for key in RENDERED_ARRAYS}
        if arrays["action"].ndim < 1 or int(arrays["action"].shape[0]) < 1:
            raise ConversionError(
                f"{rendered_path}: action must have shape (T, D) with T >= 1, "
                f"got {arrays['action'].shape}"
            )
        length = int(arrays["action"].shape[0])
        for key in RENDERED_ARRAYS[1:]:
            if arrays[key].ndim < 1 or int(arrays[key].shape[0]) != length:
                raise ConversionError(
                    f"{rendered_path}: rendered {key!r} has shape "
                    f"{arrays[key].shape} but action has length {length}"
                )
        wrist_key = f"observation/{WRIST_CAMERA}/rgb"
        if wrist_key not in src:
            raise ConversionError(
                f"{rendered_path}: rendered episode is missing {wrist_key!r}"
            )
        wrist = _read_rendered_wrist(src[wrist_key], rendered_path, length, image_size)
        attrs = {str(key): value for key, value in src.attrs.items()}

    source_file = _attr_str(attrs, "source_file")
    source_group = _attr_str(attrs, "source_group")
    if not source_file:
        raise MissingRawSourceError(
            f"{rendered_path}: missing attrs['source_file']; cannot locate the raw "
            "agentview/rewards"
        )
    if not source_group:
        raise MissingRawSourceError(
            f"{rendered_path}: missing attrs['source_group']; cannot locate the raw "
            "demo group"
        )

    agentview, rewards, dones = _load_raw_multiview(
        Path(source_file), source_group, rendered_path, length, image_size
    )
    last_state_success = _attr_bool(attrs.get("last_state_success"), default=False)
    _write_output(
        out_path,
        arrays,
        wrist,
        agentview,
        rewards,
        dones,
        source_file=source_file,
        source_group=source_group,
        last_state_success=last_state_success,
    )
    return {
        "rendered": str(rendered_path),
        "output": str(out_path),
        "task": rendered_path.parents[2].name,
        "length": length,
    }


def _convert_one(job: tuple[str, str, tuple[int, int]]) -> dict[str, Any]:
    """Worker entry point; never raises, returns a status dict."""
    rendered, out, image_size = job
    try:
        record = convert_episode(Path(rendered), Path(out), image_size=image_size)
        return {"status": "converted", **record}
    except MissingRawSourceError as exc:
        return {
            "status": "missing_raw",
            "rendered": rendered,
            "output": out,
            "error": str(exc),
        }
    except Exception as exc:  # noqa: BLE001 - report per-episode failures
        return {
            "status": "failed",
            "rendered": rendered,
            "output": out,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _discover_episodes(rendered_dir: Path, data_mode: str) -> list[tuple[str, Path]]:
    if not rendered_dir.is_dir():
        raise FileNotFoundError(f"rendered suite directory not found: {rendered_dir}")
    split_dir = f"demo_{data_mode}"
    discovered: list[tuple[str, Path]] = []
    task_dirs = sorted(
        (path for path in rendered_dir.iterdir() if path.is_dir()),
        key=lambda path: path.name,
    )
    for task_dir in task_dirs:
        data_dir = task_dir / split_dir / "data"
        if not data_dir.is_dir():
            continue
        for path in sorted(data_dir.glob("*.hdf5"), key=lambda item: item.name):
            if path.is_file():
                discovered.append((task_dir.name, path))
    return discovered


def convert_suite(
    rendered_dir: str | Path,
    out_dir: str | Path,
    workers: int = 1,
    skip_existing: bool = False,
    *,
    strict: bool = False,
    image_size: Sequence[int] = IMAGE_SIZE,
    data_mode: str = DEFAULT_DATA_MODE,
) -> dict[str, Any]:
    """Convert every episode of a rendered suite directory into a multi-view suite.

    ``rendered_dir`` is a suite directory whose immediate children are task
    directories (e.g. ``.../libero_goal_hdf5_224``); ``out_dir`` receives the
    same ``<task>/demo_<mode>/data/*.hdf5`` layout.

    Episodes whose raw source is missing are skipped with a warning and counted
    in ``summary["skipped_missing_raw"]``; malformed episodes are skipped and
    counted in ``summary["failed"]``.  With ``strict=True`` any skipped episode
    raises :class:`ConversionError` after the remaining episodes were processed.

    Returns a JSON-serialisable summary dictionary with counts and per-episode
    results.
    """
    rendered_root = Path(rendered_dir)
    out_root = Path(out_dir)
    image_size = tuple(int(v) for v in image_size)
    if len(image_size) != 2:
        raise ValueError(f"image_size must have two entries, got {image_size}")

    discovered = _discover_episodes(rendered_root, data_mode)
    if not discovered:
        raise ConversionError(
            f"No rendered episodes found under {rendered_root} "
            f"(expected <task>/demo_{data_mode}/data/*.hdf5)"
        )

    summary: dict[str, Any] = {
        "schema": SCHEMA,
        "rendered_dir": str(rendered_root.resolve()),
        "out_dir": str(out_root.resolve()),
        "task_count": len({task for task, _ in discovered}),
        "total": len(discovered),
        "found": len(discovered),
        "converted": 0,
        "skipped_existing": 0,
        "skipped_missing_raw": 0,
        "failed": 0,
        "errors": [],
        "episodes": [],
    }

    pending: list[tuple[str, str, tuple[int, int]]] = []
    for task_name, rendered_path in discovered:
        out_path = out_root / task_name / f"demo_{data_mode}" / "data" / rendered_path.name
        if skip_existing and out_path.exists():
            summary["skipped_existing"] += 1
            continue
        pending.append((str(rendered_path), str(out_path), image_size))

    worker_count = max(1, int(workers or 1))
    if worker_count == 1:
        results = [_convert_one(job) for job in pending]
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            results = list(executor.map(_convert_one, pending))

    for result in results:
        status = result["status"]
        if status == "converted":
            summary["converted"] += 1
            summary["episodes"].append(
                {
                    "task": result.get("task"),
                    "rendered": result["rendered"],
                    "output": result["output"],
                    "length": result.get("length"),
                }
            )
            continue
        if status == "missing_raw":
            summary["skipped_missing_raw"] += 1
        else:
            summary["failed"] += 1
        summary["errors"].append(
            {
                "status": status,
                "rendered": result["rendered"],
                "output": result.get("output"),
                "error": result["error"],
            }
        )
        LOGGER.warning("skipping %s episode %s: %s", status, result["rendered"], result["error"])

    if strict and summary["errors"]:
        first = summary["errors"][0]
        raise ConversionError(
            f"{len(summary['errors'])} of {len(discovered)} episode(s) failed to "
            f"convert; first: {first['rendered']}: {first['error']}"
        )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert rendered wrist-only LIBERO suites into multi-view suites with "
            "agentview, rewards and dones."
        )
    )
    parser.add_argument(
        "--rendered-dir",
        required=True,
        type=Path,
        help="Suite directory whose immediate children are rendered task directories.",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help="Destination suite directory (same <task>/demo_clean/data layout).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes (1 runs sequentially in-process).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip episodes whose output HDF5 already exists.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail (non-zero exit) if any episode is skipped or fails.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    try:
        summary = convert_suite(
            args.rendered_dir,
            args.out_dir,
            workers=args.workers,
            skip_existing=args.skip_existing,
            strict=args.strict,
        )
    except (ConversionError, FileNotFoundError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 1
    print(
        "[build_multiview_data] "
        f"tasks={summary['task_count']} found={summary['found']} "
        f"converted={summary['converted']} skipped_existing={summary['skipped_existing']} "
        f"skipped_missing_raw={summary['skipped_missing_raw']} failed={summary['failed']} "
        f"-> {summary['out_dir']}"
    )
    if summary["errors"]:
        for error in summary["errors"]:
            print(f"  {error['status']}: {error['rendered']}: {error['error']}")
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
