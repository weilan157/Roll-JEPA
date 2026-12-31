"""Build offline token assets for the token-level cross-attention encoder.

Uses the frozen Qwen3.5-2B tokenizer and input embedding matrix. For every
structured condition in the 40 training labels and the 90 LIBERO-90 v2 labels,
the source/target phrases and discrete field values are tokenized with the Qwen
tokenizer. We store:

* ``token_assets.pt``: the subset of Qwen input embeddings needed by all labels
  (so training/evaluation do not need the 2B model loaded);
* ``condition_tokens.json``: per-task token sequences with field-type and step
  indexes for the cross-attention encoder.

The embeddings are static, pretrained semantic representations; only a small
projection into the 384-d policy space is trained.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.qwen35_fusion.arch.tasks import (  # noqa: E402
    LABELS_LIBERO90_V2,
    LABELS_TRAIN,
    RUNS_ROOT,
)
from experiments.qwen35_fusion.labels import load_condition_labels  # noqa: E402

# Field type ids used by the token encoder.
FIELD_TYPES = {
    "skill": 0,
    "source": 1,
    "target": 2,
    "relation": 3,
    "direction": 4,
    "gripper": 5,
}


def field_entries(condition) -> list[tuple[str, int, str]]:
    """Return (field_type, step_index, text) entries for one condition."""
    entries: list[tuple[str, int, str]] = []
    for step_index, step in enumerate(condition.steps):
        for field, value in (
            ("skill", step.skill),
            ("source", step.source),
            ("target", step.target),
            ("relation", step.relation),
            ("direction", step.direction),
            ("gripper", step.gripper),
        ):
            if field in ("source", "target", "relation", "direction", "gripper"):
                if value in (None, "none", ""):
                    continue
            text = str(value).replace("_", " ").strip().lower()
            if text:
                entries.append((field, step_index, text))
    return entries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="/home/weiqi/models/Qwen3.5-2B")
    parser.add_argument("--out-dir", type=Path, default=RUNS_ROOT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    labels = {
        **load_condition_labels(LABELS_TRAIN),
        **load_condition_labels(LABELS_LIBERO90_V2),
    }
    print(f"conditions: {len(labels)}", flush=True)

    processor = AutoProcessor.from_pretrained(args.model_id, local_files_only=True)
    tokenizer = getattr(processor, "tokenizer", None) or processor
    dtype = getattr(torch, args.dtype)

    # Tokenize first so the model only needs to provide embedding rows.
    unique_texts: dict[str, list[int]] = {}
    for condition in labels.values():
        for _, _, text in field_entries(condition):
            if text in unique_texts:
                continue
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            if not isinstance(ids, list):
                ids = list(ids)
            if not ids:
                ids = tokenizer("<unk>", add_special_tokens=False)["input_ids"]
            unique_texts[text] = [int(value) for value in ids]
    all_ids = sorted({token_id for ids in unique_texts.values() for token_id in ids})
    print(f"unique texts: {len(unique_texts)}, unique token ids: {len(all_ids)}", flush=True)

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model_id,
        dtype=dtype,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model.eval()
    embedding = model.get_input_embeddings()
    if embedding is None:
        raise RuntimeError("Qwen model has no input embedding layer")
    embedding = embedding.to("cpu")
    with torch.no_grad():
        rows = embedding(torch.tensor(all_ids, dtype=torch.long)).float().cpu()
    print(f"embedding rows: {tuple(rows.shape)}", flush=True)

    # Build per-task sequences.
    token_index = {token_id: index for index, token_id in enumerate(all_ids)}
    token_records = {}
    max_len = 0
    for name, condition in labels.items():
        token_ids: list[int] = []
        types: list[int] = []
        steps: list[int] = []
        for field, step_index, text in field_entries(condition):
            for qwen_id in unique_texts[text]:
                token_ids.append(token_index[qwen_id])
                types.append(FIELD_TYPES[field])
                steps.append(step_index)
        max_len = max(max_len, len(token_ids))
        token_records[name] = {
            "token_ids": token_ids,
            "token_types": types,
            "token_steps": steps,
        }

    unk_ids = tokenizer("<unk>", add_special_tokens=False)["input_ids"]
    if not isinstance(unk_ids, list):
        unk_ids = list(unk_ids)
    unk_indices = [token_index.get(int(value), 0) for value in unk_ids] or [0]
    text_to_indices = {
        text: [token_index[int(value)] for value in ids]
        for text, ids in unique_texts.items()
    }
    torch.save(
        {
            "embedding": rows,
            "max_len": max_len,
            "field_types": FIELD_TYPES,
            "text_to_indices": text_to_indices,
            "unk_indices": unk_indices,
            "source": args.model_id,
        },
        args.out_dir / "token_assets.pt",
    )
    (args.out_dir / "condition_tokens.json").write_text(
        json.dumps(token_records, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"max sequence length: {max_len}; wrote {args.out_dir/'token_assets.pt'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
