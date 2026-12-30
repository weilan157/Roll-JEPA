import torch
import pytest

from ..interface import (
    AdditiveConditionEncoder,
    StructuredConditionEncoder,
    build_object_vocab,
    create_condition_encoder,
    expand_object_vocab,
)
from ..schema import SemanticStep, StructuredCondition, STEP_FIELDS
from ..training import load_interface_checkpoint, save_interface_checkpoint
from .helpers import sample_conditions


def make_encoder(conditions=None):
    conditions = conditions or sample_conditions()
    torch.manual_seed(0)
    return StructuredConditionEncoder(
        16,
        object_vocab=build_object_vocab(conditions),
        max_steps=4,
        field_dim=8,
        step_dim=8,
        hidden_dim=24,
    ).eval()


def test_vectorize_shapes_padding_and_speed():
    conditions = sample_conditions()
    encoder = make_encoder(conditions)
    batch = encoder.vectorize_conditions(conditions)
    assert batch["field_ids"].shape == (3, 4, len(STEP_FIELDS))
    assert batch["speed_features"].shape == (3, 4, 2)
    assert batch["step_mask"].shape == (3, 4)
    assert batch["step_mask"].sum(dim=1).tolist() == [1, 2, 1]
    # first step of condition 0 has speed 0.5 -> normalized [0, 1]
    assert torch.allclose(batch["speed_features"][0, 0], torch.tensor([0.0, 1.0]))
    # absent steps are masked and zero-padded
    assert batch["field_ids"][0, 1].sum().item() == 0
    assert not batch["step_mask"][0, 1]
    # condition 2 has no speed
    assert batch["speed_features"][2, 0].sum().item() == 0.0


def test_forward_output_shape_and_unknown_object_bucket():
    conditions = sample_conditions()
    encoder = make_encoder(conditions)
    embeddings = encoder.forward_conditions(conditions)
    assert embeddings.shape == (3, 16)
    assert torch.isfinite(embeddings).all()

    unseen = StructuredCondition.from_dict({
        "steps": [{"skill": "pick", "source": "green cube", "gripper": "close"}]
    })
    batch = encoder.vectorize_conditions([unseen])
    source_index = STEP_FIELDS.index("source")
    assert batch["field_ids"][0, 0, source_index].item() == 0
    assert encoder._vocab_index["source"]["<unk>"] == 0


def test_forward_rejects_bad_shapes():
    encoder = make_encoder()
    batch = encoder.vectorize_conditions(sample_conditions()[:1])
    with pytest.raises(ValueError):
        encoder(batch["field_ids"][:, :2], batch["speed_features"], batch["step_mask"])
    with pytest.raises(ValueError):
        encoder(batch["field_ids"], batch["speed_features"][:, :2], batch["step_mask"])
    with pytest.raises(ValueError):
        encoder(batch["field_ids"], batch["speed_features"], batch["step_mask"][:, :2])
    with pytest.raises(ValueError):
        encoder.vectorize_conditions([])


def test_checkpoint_roundtrip(tmp_path):
    conditions = sample_conditions()
    encoder = make_encoder(conditions)
    with torch.no_grad():
        # Make weights non-default so the roundtrip is meaningful.
        for parameter in encoder.parameters():
            parameter.add_(0.01)
    path = save_interface_checkpoint(
        tmp_path / "interface.pt",
        encoder,
        task_names=["task_a", "task_b", "task_c"],
        labels=dict(zip(["task_a", "task_b", "task_c"], conditions)),
        metadata={"test": True},
    )
    loaded, payload = load_interface_checkpoint(path)
    assert payload["metadata"] == {"test": True}
    assert loaded.config_dict() == encoder.config_dict()
    with torch.no_grad():
        torch.testing.assert_close(
            loaded.forward_conditions(conditions), encoder.forward_conditions(conditions)
        )
    for key, value in encoder.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value)


def test_build_object_vocab_normalizes_and_excludes_specials():
    conditions = [
        StructuredCondition((SemanticStep(skill="pick", source="Red_Bowl", target="none"),)),
        StructuredCondition((SemanticStep(skill="place", source="red bowl", target="Plate"),)),
    ]
    assert build_object_vocab(conditions) == ["plate", "red bowl"]


def test_expand_object_vocab_preserves_old_rows_and_initializes_new_from_unk():
    conditions = sample_conditions()
    encoder = make_encoder(conditions)
    with torch.no_grad():
        for parameter in encoder.parameters():
            parameter.add_(0.03)
    new_condition = SemanticStep(
        skill="pick", source="green cube", target="none", gripper="close"
    )
    new_condition = StructuredCondition((new_condition,))
    old_before = encoder.forward_conditions(conditions)
    unknown_before = encoder.forward_conditions([new_condition])
    expanded = expand_object_vocab(encoder, [*conditions, new_condition])
    assert "green cube" in expanded.object_vocab
    assert len(expanded.object_vocab) == len(encoder.object_vocab) + 1
    torch.testing.assert_close(expanded.forward_conditions(conditions), old_before)
    # The new row starts as a copy of the old <unk> row, not a random vector.
    torch.testing.assert_close(
        expanded.forward_conditions([new_condition]), unknown_before
    )
    # Untouched encoder is returned unchanged when no phrase is missing.
    assert expand_object_vocab(encoder, conditions) is encoder
    # Existing rows are copied token-by-token even though sorted indices shift.
    for field in ("source", "target"):
        old_vocab = encoder.vocabs[field]
        new_vocab = expanded.vocabs[field]
        for token in old_vocab:
            torch.testing.assert_close(
                expanded.field_embeddings[field].weight[new_vocab.index(token)],
                encoder.field_embeddings[field].weight[old_vocab.index(token)],
                rtol=0,
                atol=0,
            )


def test_additive_encoder_shapes_factory_and_field_dropout():
    conditions = sample_conditions()
    torch.manual_seed(0)
    encoder = AdditiveConditionEncoder(
        16, object_vocab=build_object_vocab(conditions), max_steps=4,
        field_dim=8, field_dropout=0.25,
    ).eval()
    batch = encoder.vectorize_conditions(conditions)
    outputs = encoder(batch["field_ids"], batch["speed_features"], batch["step_mask"])
    assert outputs.shape == (3, 16) and torch.isfinite(outputs).all()
    # Eval mode is deterministic even with field dropout configured.
    torch.testing.assert_close(
        encoder.forward_conditions(conditions), encoder.forward_conditions(conditions)
    )
    # Training mode actually applies field dropout.
    encoder.train()
    torch.manual_seed(1)
    train_a = encoder.forward_conditions(conditions)
    torch.manual_seed(1)
    train_b = encoder.forward_conditions(conditions)
    torch.testing.assert_close(train_a, train_b)
    torch.manual_seed(2)
    assert not torch.allclose(train_a, encoder.forward_conditions(conditions))

    rebuilt = create_condition_encoder(encoder.config_dict())
    assert isinstance(rebuilt, AdditiveConditionEncoder)
    assert rebuilt.config_dict() == encoder.config_dict()
    rebuilt.load_state_dict(encoder.state_dict())
    rebuilt.eval()
    torch.testing.assert_close(rebuilt.forward_conditions(conditions), outputs)


def test_additive_encoder_expands_vocab_with_old_predictions_preserved():
    conditions = sample_conditions()
    encoder = AdditiveConditionEncoder(
        16, object_vocab=build_object_vocab(conditions), max_steps=4, field_dim=8
    ).eval()
    with torch.no_grad():
        for parameter in encoder.parameters():
            parameter.add_(0.02)
    new_condition = StructuredCondition((
        SemanticStep(skill="pick", source="green cube", gripper="close"),
    ))
    old_before = encoder.forward_conditions(conditions)
    unknown_before = encoder.forward_conditions([new_condition])
    expanded = expand_object_vocab(encoder, [*conditions, new_condition])
    assert isinstance(expanded, AdditiveConditionEncoder)
    torch.testing.assert_close(expanded.forward_conditions(conditions), old_before)
    torch.testing.assert_close(
        expanded.forward_conditions([new_condition]), unknown_before
    )


def test_encoder_factory_rejects_unknown_type():
    with pytest.raises(ValueError, match="Unknown encoder_type"):
        create_condition_encoder({"encoder_type": "diffusion", "embed_dim": 16})
