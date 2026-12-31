"""Fast CPU tests for the token-level cross-attention conditioning stack.

These tests use a synthetic token asset table only; they never touch the real
Qwen token assets or the full 384-d base checkpoint.
"""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.qwen35_fusion.arch.build_token_assets import (  # noqa: E402
    FIELD_TYPES,
    field_entries,
)
from experiments.qwen35_fusion.arch.token_policy import (  # noqa: E402
    ConditionTokenTable,
    TCA_CHECKPOINT_FORMAT,
    TCA_CHECKPOINT_VERSION,
    TCAPolicy,
    TokenCrossAttentionConditioner,
    load_tca_checkpoint,
    save_tca_checkpoint,
)
from experiments.qwen35_fusion.schema import StructuredCondition  # noqa: E402
from models.policy import CNNBPTTPolicy  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic token assets
# ---------------------------------------------------------------------------

QWEN_DIM = 8
UNK_INDICES = [0, 1]
TEXT_TO_INDICES = {
    "pick": [2],
    "place": [3],
    "red bowl": [4, 5, 6],
    "blue plate": [7, 8],
    "red mug": [9, 10],
    "tray": [11],
    "bowl": [12],
    "on": [13],
    "next to": [14, 15],
    "close": [16],
    "open": [17],
    "push": [18],
}
VOCAB_SIZE = 19
MAX_LEN = 24


def _embedding() -> torch.Tensor:
    generator = torch.Generator().manual_seed(2026)
    return torch.randn(VOCAB_SIZE, QWEN_DIM, generator=generator)


def _make_assets() -> dict:
    return {
        "embedding": _embedding(),
        "max_len": MAX_LEN,
        "field_types": dict(FIELD_TYPES),
        "text_to_indices": copy.deepcopy(TEXT_TO_INDICES),
        "unk_indices": list(UNK_INDICES),
        "source": "synthetic-test-assets",
    }


def _make_table(**overrides) -> ConditionTokenTable:
    assets = _make_assets()
    kwargs = {
        "embedding": assets["embedding"],
        "text_to_indices": assets["text_to_indices"],
        "unk_indices": assets["unk_indices"],
        "field_types": assets["field_types"],
        "max_steps": 4,
        "max_len": MAX_LEN,
    }
    kwargs.update(overrides)
    return ConditionTokenTable(**kwargs)


def _conditions():
    pick = StructuredCondition.from_dict({
        "steps": [{
            "skill": "pick", "source": "red bowl", "target": "none",
            "relation": "none", "direction": "none", "gripper": "close",
            "speed": 0.5,
        }]
    })
    place = StructuredCondition.from_dict({
        "steps": [
            {
                "skill": "pick", "source": "red mug", "target": "none",
                "relation": "none", "direction": "none", "gripper": "close",
                "speed": None,
            },
            {
                "skill": "place", "source": "red mug", "target": "tray",
                "relation": "on", "direction": "none", "gripper": "open",
                "speed": 0.25,
            },
        ]
    })
    oov = StructuredCondition.from_dict({
        "steps": [{
            "skill": "pick", "source": "blue mug",
            "target": "blue bowl on tray", "gripper": "open",
        }]
    })
    directional = StructuredCondition.from_dict({
        "steps": [{
            "skill": "push", "source": "blue plate",
            "relation": "next_to", "direction": "right",
        }]
    })
    return pick, place, oov, directional


def _lookup(text: str) -> list[int]:
    if text in TEXT_TO_INDICES:
        return list(TEXT_TO_INDICES[text])
    indices: list[int] = []
    for word in text.split():
        indices.extend(TEXT_TO_INDICES.get(word, UNK_INDICES))
    return indices


def _expected_sequence(condition) -> tuple[list[int], list[int], list[int]]:
    ids: list[int] = []
    types: list[int] = []
    steps: list[int] = []
    for field, step_index, text in field_entries(condition):
        row = _lookup(text)
        ids.extend(row)
        types.extend([FIELD_TYPES[field]] * len(row))
        steps.extend([step_index] * len(row))
    return ids, types, steps


@pytest.fixture()
def table() -> ConditionTokenTable:
    return _make_table()


# ---------------------------------------------------------------------------
# ConditionTokenTable
# ---------------------------------------------------------------------------


def test_vectorize_matches_canonical_field_entries(table):
    conditions = list(_conditions())
    batch = table.vectorize(conditions)
    assert set(batch) == {"token_ids", "token_types", "token_steps", "token_mask"}
    for key in ("token_ids", "token_types", "token_steps"):
        assert batch[key].dtype == torch.long
        assert batch[key].shape == (len(conditions), MAX_LEN)
    assert batch["token_mask"].dtype == torch.bool
    assert batch["token_mask"].shape == (len(conditions), MAX_LEN)
    assert batch["token_steps"].min().item() >= 0
    assert batch["token_steps"].max().item() <= 3

    for row_index, condition in enumerate(conditions):
        ids, types, steps = _expected_sequence(condition)
        length = len(ids)
        assert int(batch["token_mask"][row_index].sum()) == length
        assert batch["token_ids"][row_index, :length].tolist() == ids
        assert batch["token_types"][row_index, :length].tolist() == types
        assert batch["token_steps"][row_index, :length].tolist() == steps
        assert not bool(batch["token_mask"][row_index, length:].any())
        assert not bool(batch["token_ids"][row_index, length:].ne(UNK_INDICES[0]).any())
        assert not bool(batch["token_types"][row_index, length:].ne(0).any())
        assert not bool(batch["token_steps"][row_index, length:].ne(0).any())


def test_vectorize_full_text_precedence_and_oov_fallback(table):
    pick, place, oov, directional = _conditions()
    batch = table.vectorize([pick, place, oov, directional])
    ids = batch["token_ids"]

    # "red bowl" is a known multi-token phrase and must be used as a whole.
    assert ids[0, :5].tolist() == [2, 4, 5, 6, 16]
    # "red mug" is also a known phrase; speed values are ignored.
    assert ids[1, :10].tolist() == [2, 9, 10, 16, 3, 9, 10, 11, 13, 17]
    assert batch["token_types"][1, :10].tolist() == [0, 1, 1, 5, 0, 1, 1, 2, 3, 5]
    assert batch["token_steps"][1, :10].tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    # "blue mug" is OOV: blue(unk) + mug(unk). "blue bowl on tray" falls back
    # per word: blue(unk) + bowl + on + tray.
    assert ids[2, :11].tolist() == [2, 0, 1, 0, 1, 0, 1, 12, 13, 11, 17]
    # "next_to" normalizes to the known phrase "next to"; "right" is OOV.
    assert ids[3, :7].tolist() == [18, 7, 8, 14, 15, 0, 1]


def test_vectorize_empty_condition_uses_unk_skill_step_zero(table):
    empty = SimpleNamespace(steps=[])
    batch = table.vectorize([empty])
    count = len(UNK_INDICES)
    assert batch["token_ids"][0, :count].tolist() == UNK_INDICES
    assert batch["token_types"][0, :count].tolist() == [FIELD_TYPES["skill"]] * count
    assert batch["token_steps"][0, :count].tolist() == [0] * count
    assert int(batch["token_mask"][0].sum()) == count

    # A single mapping-style condition is accepted too.
    single = table.vectorize({
        "steps": [{"skill": "pick", "source": "red bowl", "gripper": "close"}]
    })
    assert single["token_ids"].shape == (1, MAX_LEN)
    assert single["token_ids"][0, :5].tolist() == [2, 4, 5, 6, 16]
    assert single["token_mask"][0, :5].all()
    assert not single["token_mask"][0, 5:].any()


def test_vectorize_truncates_to_max_len():
    table = _make_table(max_len=8)
    pick, place, _, _ = _conditions()
    batch = table.vectorize([pick, place])
    ids, types, steps = _expected_sequence(place)
    assert batch["token_ids"].shape == (2, 8)
    assert int(batch["token_mask"][0].sum()) == 5
    assert int(batch["token_mask"][1].sum()) == 8
    assert batch["token_ids"][1].tolist() == ids[:8]
    assert batch["token_types"][1].tolist() == types[:8]
    assert batch["token_steps"][1].tolist() == steps[:8]


def test_vectorize_rejects_too_many_steps_and_bad_indices():
    with pytest.raises(ValueError, match="steps"):
        _make_table(max_steps=1).vectorize([_conditions()[1]])
    with pytest.raises(ValueError, match="outside the embedding range"):
        _make_table(text_to_indices={"x": [VOCAB_SIZE]})
    with pytest.raises(ValueError, match="unk_indices"):
        _make_table(unk_indices=[])
    with pytest.raises(ValueError, match="unk_indices"):
        _make_table(unk_indices=[VOCAB_SIZE])


def test_embedding_is_registered_as_frozen_float32(table):
    assert table.embedding.dtype == torch.float32
    assert table.embedding.requires_grad is False
    state = table.state_dict()
    assert "embedding" in state
    assert state["embedding"].dtype == torch.float32
    assert tuple(state["embedding"].shape) == (VOCAB_SIZE, QWEN_DIM)
    assert table.vocab_size == VOCAB_SIZE
    assert table.qwen_dim == QWEN_DIM
    assert table.device == torch.device("cpu")

    double_embedding = _embedding().double()
    casted = _make_table(embedding=double_embedding)
    assert casted.embedding.dtype == torch.float32
    assert double_embedding.dtype == torch.float64
    torch.testing.assert_close(casted.embedding, double_embedding.float())


def test_from_file_roundtrip(tmp_path):
    assets = _make_assets()
    path = tmp_path / "token_assets.pt"
    torch.save(assets, path)
    table = ConditionTokenTable.from_file(path)
    assert table.max_len == MAX_LEN
    assert table.max_steps == 4
    assert table.vocab_size == VOCAB_SIZE
    assert table.qwen_dim == QWEN_DIM
    assert table.source == "synthetic-test-assets"
    assert table.embedding.dtype == torch.float32
    assert not table.embedding.requires_grad

    conditions = list(_conditions())
    loaded = table.vectorize(conditions)
    reference = _make_table().vectorize(conditions)
    for key in reference:
        assert torch.equal(loaded[key], reference[key])

    truncated = ConditionTokenTable.from_file(path, max_len=8)
    assert truncated.max_len == 8
    assert truncated.vectorize([conditions[1]])["token_ids"].shape == (1, 8)

    assets["embedding"] = assets["embedding"].double()
    path64 = tmp_path / "token_assets64.pt"
    torch.save(assets, path64)
    table64 = ConditionTokenTable.from_file(path64)
    assert table64.embedding.dtype == torch.float32


# ---------------------------------------------------------------------------
# TokenCrossAttentionConditioner
# ---------------------------------------------------------------------------


@pytest.fixture()
def conditioner(table) -> TokenCrossAttentionConditioner:
    torch.manual_seed(0)
    return TokenCrossAttentionConditioner(
        embed_dim=16,
        vocab_size=table.vocab_size,
        qwen_dim=table.qwen_dim,
        text_to_indices=table.text_to_indices,
        unk_indices=table.unk_indices,
        field_types=table.field_types,
        max_steps=table.max_steps,
        num_queries=4,
        num_heads=4,
        depth=2,
        dropout=0.1,
        visual_token_dim=16,
        embedding=table.embedding,
        max_len=table.max_len,
    ).eval()


def test_conditioner_config_dict_rebuilds_module(table, conditioner):
    assert conditioner.embed_dim == 16
    assert conditioner.vocab_size == VOCAB_SIZE
    assert conditioner.qwen_dim == QWEN_DIM
    assert conditioner.visual_norm is None
    assert conditioner.visual_proj is None
    assert conditioner.device == torch.device("cpu")

    config = conditioner.config_dict()
    assert "embedding" not in config
    expected_keys = {
        "embed_dim", "vocab_size", "qwen_dim", "text_to_indices",
        "unk_indices", "field_types", "max_steps", "num_queries",
        "num_heads", "depth", "dropout", "visual_token_dim", "max_len",
    }
    assert expected_keys <= set(config)
    assert config["max_len"] == MAX_LEN

    rebuilt = TokenCrossAttentionConditioner(
        embedding=torch.zeros(config["vocab_size"], config["qwen_dim"]),
        **config,
    ).eval()
    missing, unexpected = rebuilt.load_state_dict(
        conditioner.state_dict(), strict=True
    )
    assert not missing and not unexpected

    tokens = table.vectorize(_conditions()[:2])
    visual = torch.randn(2, 4, 16, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        reference = conditioner(visual, **tokens)
        restored = rebuilt(visual, **tokens)
    assert reference.shape == (2, 16)
    assert torch.isfinite(reference).all()
    torch.testing.assert_close(restored, reference, atol=1e-6, rtol=1e-5)


def test_conditioner_forward_shapes_and_padding_invariance(table, conditioner):
    pick, place, oov, directional = _conditions()
    tokens = table.vectorize([pick, place, oov])
    visual = torch.randn(3, 5, 16, generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        reference = conditioner(visual, **tokens)
    assert reference.shape == (3, 16)
    assert torch.isfinite(reference).all()

    altered = {key: value.clone() for key, value in tokens.items()}
    padded = ~altered["token_mask"]
    assert bool(padded.any())
    altered["token_ids"][padded] = 12
    altered["token_types"][padded] = 5
    altered["token_steps"][padded] = 3
    with torch.no_grad():
        changed_padding = conditioner(visual, **altered)
    torch.testing.assert_close(changed_padding, reference, atol=1e-6, rtol=1e-5)

    # Changing the real token content must change the pooled embedding.
    different = table.vectorize([directional, pick, place])
    with torch.no_grad():
        changed_condition = conditioner(visual, **different)
    assert not torch.allclose(changed_condition, reference, atol=1e-5)

    semantic = conditioner.encode_condition_tokens(**tokens)
    assert semantic.shape == (3, MAX_LEN, 16)
    assert not bool(semantic[~tokens["token_mask"]].abs().any())

    with pytest.raises(ValueError, match="batch"):
        conditioner(torch.randn(2, 5, 16), **tokens)


def test_conditioner_freezes_token_embedding_and_trains_adapters(conditioner, table):
    tokens = table.vectorize(_conditions()[:2])
    visual = torch.randn(2, 3, 16, generator=torch.Generator().manual_seed(9))
    output = conditioner(visual, **tokens)
    output.sum().backward()

    assert "token_embedding" in conditioner.state_dict()
    assert conditioner.token_embedding.dtype == torch.float32
    assert tuple(conditioner.token_embedding.shape) == (VOCAB_SIZE, QWEN_DIM)
    assert not conditioner.token_embedding.requires_grad
    assert conditioner.token_embedding.grad is None

    grads = {name: parameter.grad for name, parameter in conditioner.named_parameters()}
    assert all(grad is not None for grad in grads.values())
    assert all(torch.isfinite(grad).all() for grad in grads.values())
    for name in (
        "queries", "qwen_proj.weight", "qwen_norm.weight",
        "token_type_embedding.weight", "step_embedding.weight",
        "output_norm.weight", "output_proj.weight",
    ):
        assert grads[name].abs().sum() > 0, f"expected a nonzero gradient for {name}"


def test_conditioner_projects_visual_tokens_when_dims_differ(table):
    conditioner = TokenCrossAttentionConditioner(
        embed_dim=16,
        vocab_size=table.vocab_size,
        qwen_dim=table.qwen_dim,
        text_to_indices=table.text_to_indices,
        unk_indices=table.unk_indices,
        field_types=table.field_types,
        max_steps=table.max_steps,
        num_queries=2,
        num_heads=4,
        depth=1,
        dropout=0.0,
        visual_token_dim=8,
        embedding=table.embedding,
        max_len=table.max_len,
    ).eval()
    assert conditioner.visual_norm is not None
    assert conditioner.visual_proj is not None

    tokens = table.vectorize(_conditions()[:2])
    visual = torch.randn(2, 6, 8, generator=torch.Generator().manual_seed(13))
    with torch.no_grad():
        output = conditioner(visual, **tokens)
    assert output.shape == (2, 16)
    assert torch.isfinite(output).all()

    with pytest.raises(ValueError, match="visual_tokens last dimension"):
        conditioner(torch.randn(2, 6, 16), **tokens)


def test_conditioner_validates_token_tensor_ranges(table, conditioner):
    tokens = table.vectorize([_conditions()[0]])
    visual = torch.randn(1, 4, 16)

    bad_types = {key: value.clone() for key, value in tokens.items()}
    bad_types["token_types"] = bad_types["token_types"] + 6
    with pytest.raises(ValueError, match="token_types"):
        conditioner(visual, **bad_types)

    bad_steps = {key: value.clone() for key, value in tokens.items()}
    bad_steps["token_steps"] = bad_steps["token_steps"] + 4
    with pytest.raises(ValueError, match="token_steps"):
        conditioner(visual, **bad_steps)

    bad_ids = {key: value.clone() for key, value in tokens.items()}
    bad_ids["token_ids"] = bad_ids["token_ids"] + VOCAB_SIZE
    with pytest.raises(ValueError, match="token_ids"):
        conditioner(visual, **bad_ids)


# ---------------------------------------------------------------------------
# Tiny Roll-JEPA base policy and TCAPolicy
# ---------------------------------------------------------------------------


def _tiny_config(stats_path: Path):
    return OmegaConf.create({
        "common": {
            "action_dim": 7,
            "state_dim": 7,
            "action_chunk_size": 16,
        },
        "dataset": {
            "norm_stats_path": str(stats_path),
            "camera_names": ["robot0_eye_in_hand"],
            "image_size": [32, 32],
        },
        "model": {
            "use_proprio": True,
            "vision_encoder": {
                "type": "resnet18", "pretrained": False, "unfreeze_epoch": 1,
            },
            "adapter": {"query_num": 1, "depth": 1, "num_heads": 4},
            "embed_dim": 16,
            "vision_dropout": 0.0,
            "action_dropout": 0.0,
            "future_feature_dropout": 0.0,
            "action_mlp": {"hidden_dims": [24, 24]},
            "future_feature_bptt": {"steps": 4, "action_chunk_size": 4},
            "future_feature_mlp": {"hidden_dims": [24, 24]},
        },
    })


def _tiny_model(tmp_path: Path):
    torch.manual_seed(0)
    stats = {
        "libero": {
            "action": {"min": [-1.0] * 7, "max": [1.0] * 7},
            "proprio": {"min": [-2.0] * 7, "max": [2.0] * 7},
        }
    }
    stats_path = tmp_path / "tiny_stats.json"
    stats_path.write_text(json.dumps(stats), encoding="utf-8")
    config = _tiny_config(stats_path)
    model = CNNBPTTPolicy(config, ["task_a", "task_b", "task_c"], str(stats_path))
    model.eval()
    return config, model, stats_path


def _make_tca_policy(table: ConditionTokenTable, base_model) -> TCAPolicy:
    torch.manual_seed(1)
    conditioner = TokenCrossAttentionConditioner(
        embed_dim=base_model.embed_dim,
        vocab_size=table.vocab_size,
        qwen_dim=table.qwen_dim,
        text_to_indices=table.text_to_indices,
        unk_indices=table.unk_indices,
        field_types=table.field_types,
        max_steps=table.max_steps,
        num_queries=4,
        num_heads=4,
        depth=2,
        dropout=0.1,
        visual_token_dim=base_model.embed_dim,
        embedding=table.embedding,
        max_len=table.max_len,
    )
    return TCAPolicy(base_model, conditioner, table).eval()


@pytest.fixture()
def tiny_model(tmp_path):
    return _tiny_model(tmp_path)


@pytest.fixture()
def tca_policy(tiny_model, table) -> TCAPolicy:
    _, base_model, _ = tiny_model
    return _make_tca_policy(table, base_model)


def _sample_pixels(batch: int = 2, seed: int = 123) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(
        0, 256, (batch, 1, 1, 3, 32, 32), dtype=torch.uint8, generator=generator
    )


def _sample_state(batch: int = 2, seed: int = 456) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, 7, generator=generator) * 0.2


def test_tca_policy_predict_action_and_5d_input(tca_policy, tiny_model):
    _, base_model, _ = tiny_model
    pick, place, _, _ = _conditions()
    conditions = [pick, place]
    pixel_values = _sample_pixels()
    state = _sample_state()

    assert tca_policy.camera_names == ("robot0_eye_in_hand",)
    assert tca_policy.history_len == 1
    assert tca_policy.embed_dim == 16

    with torch.no_grad():
        actions = tca_policy.predict_action(pixel_values, state, conditions)
    assert actions.shape == (2, 16, 7)
    assert torch.isfinite(actions).all()

    # 5D [B, C, 3, H, W] is tolerated and must give identical results.
    with torch.no_grad():
        actions_5d = tca_policy.predict_action(pixel_values[:, 0], state, conditions)
    torch.testing.assert_close(actions_5d, actions, atol=1e-6, rtol=1e-5)

    # Explicit wiring check: normalized float pixels -> encode_tokens, pooled
    # features -> encode, token table -> conditioner -> base action head.
    with torch.no_grad():
        normalized = base_model.normalize_pixel_values(pixel_values[:, 0])
        visual_tokens = base_model.online_encoder.encode_tokens(
            normalized.flatten(0, 1)
        )
        features = base_model.encode(pixel_values[:, 0])
        tokens = tca_policy.token_table.vectorize(conditions, device=features.device)
        task_embedding = tca_policy.conditioner(visual_tokens, **tokens)
        expected = base_model.predict_action(
            features, state, task_embedding=task_embedding
        )
    torch.testing.assert_close(actions, expected, atol=1e-6, rtol=1e-5)

    torch.testing.assert_close(
        tca_policy.denormalize_action(actions),
        base_model.denormalize_action(actions),
    )
    with torch.no_grad():
        semantic = tca_policy.encode_conditions(conditions)
    assert semantic.shape == (2, MAX_LEN, 16)
    assert torch.isfinite(semantic).all()


def test_tca_policy_passes_normalized_float_pixels_to_encode_tokens(
    tca_policy, tiny_model, monkeypatch
):
    _, base_model, _ = tiny_model
    pick, place, _, _ = _conditions()
    conditions = [pick, place]
    pixel_values = _sample_pixels(batch=2, seed=321)
    state = _sample_state()

    captured: dict[str, torch.Tensor] = {}
    original = base_model.online_encoder.encode_tokens

    def spy(tokens):
        captured["tokens"] = tokens.detach().clone()
        return original(tokens)

    monkeypatch.setattr(base_model.online_encoder, "encode_tokens", spy)
    with torch.no_grad():
        tca_policy.predict_action(pixel_values, state, conditions)

    assert "tokens" in captured
    seen = captured["tokens"]
    assert seen.is_floating_point()
    assert seen.dtype == torch.float32
    expected = base_model.normalize_pixel_values(pixel_values[:, 0]).flatten(0, 1)
    torch.testing.assert_close(seen, expected)


def test_tca_policy_forward_matches_predict_action(tca_policy):
    pick, place, _, _ = _conditions()
    conditions = [pick, place]
    pixel_values = _sample_pixels(seed=99)
    state = _sample_state(seed=100)
    action_sequence = (
        torch.randn(2, 16, 7, generator=torch.Generator().manual_seed(77)) * 0.2
    )

    with torch.no_grad():
        actions = tca_policy.predict_action(pixel_values, state, conditions)
        prediction = tca_policy(
            pixel_values, state, conditions, action_sequence=action_sequence
        )
    assert set(prediction) == {"action", "future_features"}
    torch.testing.assert_close(prediction["action"], actions, atol=1e-6, rtol=1e-5)
    assert prediction["future_features"].shape == (2, 16)
    assert torch.isfinite(prediction["future_features"]).all()


def test_tca_policy_rejects_bad_shapes_and_batch_mismatch(tca_policy):
    pick, place, _, _ = _conditions()
    conditions = [pick, place]
    state = torch.zeros(2, 7)

    with pytest.raises(ValueError, match="single current frame"):
        tca_policy.predict_action(
            torch.zeros(2, 2, 1, 3, 32, 32, dtype=torch.uint8), state, conditions
        )
    with pytest.raises(ValueError, match="camera views"):
        tca_policy.predict_action(
            torch.zeros(2, 1, 2, 3, 32, 32, dtype=torch.uint8), state, conditions
        )
    with pytest.raises(ValueError, match="pixel_values"):
        tca_policy.predict_action(
            torch.zeros(2, 3, 32, 32, dtype=torch.uint8), state, conditions
        )
    with pytest.raises(ValueError, match="conditions for a batch"):
        tca_policy.predict_action(
            torch.zeros(2, 1, 1, 3, 32, 32, dtype=torch.uint8), state, [place]
        )


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


def test_tca_checkpoint_roundtrip(tca_policy, tiny_model, tmp_path):
    _, _, stats_path = tiny_model
    pick, place, _, _ = _conditions()
    conditions = [pick, place]
    pixel_values = _sample_pixels(seed=55)
    state = _sample_state(seed=56)
    with torch.no_grad():
        reference = tca_policy.predict_action(pixel_values, state, conditions)

    metadata = {"note": "tca roundtrip", "num_queries": 4}
    # The live config says pretrained=True here; the saved config must force
    # pretrained=False because every backbone tensor comes from the state dict.
    tca_policy.base_model.config.model.vision_encoder.pretrained = True
    path = save_tca_checkpoint(tmp_path / "tca.pt", tca_policy, metadata=metadata)

    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert set(payload) == {
        "format", "version", "base_task_names", "base_config",
        "base_model_state_dict", "conditioner_config",
        "conditioner_state_dict", "metadata",
    }
    assert payload["format"] == TCA_CHECKPOINT_FORMAT
    assert payload["version"] == TCA_CHECKPOINT_VERSION
    assert payload["base_task_names"] == ["task_a", "task_b", "task_c"]
    assert payload["base_config"]["model"]["vision_encoder"]["pretrained"] is False
    assert Path(payload["base_config"]["dataset"]["norm_stats_path"]) == stats_path
    assert payload["metadata"] == metadata
    assert "embedding" not in payload["conditioner_config"]
    assert "token_embedding" in payload["conditioner_state_dict"]
    assert payload["conditioner_config"]["max_len"] == tca_policy.token_table.max_len

    config, loaded, loaded_metadata = load_tca_checkpoint(path)
    assert loaded_metadata == metadata
    assert config.model.vision_encoder.pretrained is False
    assert not loaded.training
    assert not loaded.base_model.training
    assert not loaded.conditioner.training
    assert loaded.camera_names == ("robot0_eye_in_hand",)
    assert loaded.history_len == 1
    assert loaded.token_table.max_len == tca_policy.token_table.max_len
    torch.testing.assert_close(
        loaded.token_table.embedding, tca_policy.token_table.embedding
    )
    for key, value in tca_policy.base_model.state_dict().items():
        torch.testing.assert_close(loaded.base_model.state_dict()[key], value)
    for key, value in tca_policy.conditioner.state_dict().items():
        torch.testing.assert_close(loaded.conditioner.state_dict()[key], value)

    with torch.no_grad():
        restored = loaded.predict_action(pixel_values, state, conditions)
    torch.testing.assert_close(restored, reference, atol=1e-6, rtol=1e-5)

    # Metadata defaults to an empty dict and the second save is reusable.
    path_without_metadata = save_tca_checkpoint(
        tmp_path / "tca_no_metadata.pt", tca_policy
    )
    _, _, empty_metadata = load_tca_checkpoint(path_without_metadata)
    assert empty_metadata == {}


def test_load_resolves_relative_norm_stats_against_repo_root(
    tca_policy, tiny_model, tmp_path, monkeypatch
):
    _, _, stats_path = tiny_model
    pick = _conditions()[0]
    path = save_tca_checkpoint(tmp_path / "tca.pt", tca_policy)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    relative_stats = os.path.relpath(stats_path, PROJECT_ROOT)
    payload["base_config"]["dataset"]["norm_stats_path"] = relative_stats
    relative_path = tmp_path / "tca_relative_stats.pt"
    torch.save(payload, relative_path)

    # From this working directory the stored relative path does not exist, so
    # the loader must resolve it against the repository root.
    monkeypatch.chdir(tmp_path)
    assert not Path(relative_stats).exists()
    config, loaded, _ = load_tca_checkpoint(relative_path)
    assert Path(config.dataset.norm_stats_path).resolve() == stats_path.resolve()
    assert loaded.token_table.max_len == tca_policy.token_table.max_len

    # An explicit override also works even if the stored path is missing.
    payload["base_config"]["dataset"]["norm_stats_path"] = "missing/tiny_stats.json"
    override_path = tmp_path / "tca_override_stats.pt"
    torch.save(payload, override_path)
    config, loaded, _ = load_tca_checkpoint(
        override_path, norm_stats_path=stats_path
    )
    assert Path(config.dataset.norm_stats_path).resolve() == stats_path.resolve()
    with torch.no_grad():
        actions = loaded.predict_action(
            _sample_pixels(seed=5), _sample_state(seed=6), [pick, pick]
        )
    assert actions.shape == (2, 16, 7)
