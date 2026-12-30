from pathlib import Path

import pytest
import torch

from ..interface import (
    AdditiveConditionEncoder,
    StructuredConditionEncoder,
    build_object_vocab,
)
from ..model_io import load_base_model
from ..training import (
    distill_interface,
    fusion_jepa_loss,
    load_fusion_checkpoint,
    load_interface_checkpoint,
    make_condition_table,
    save_fusion_checkpoint,
    select_trainable_parameters,
)
from .helpers import make_batch, make_tiny_model, sample_conditions


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SUPPLIED_CHECKPOINT = PROJECT_ROOT / "checkpoints/llm_qwen35_fusion/roll_jepa_epoch_45.pt"
BASE_CONFIG = PROJECT_ROOT / "experiments/qwen35_fusion/roll_jepa_epoch45.yaml"
DEFAULT_INTERFACE = PROJECT_ROOT / "checkpoints/llm_qwen35_fusion/fusion_interface.pt"


def test_distillation_fits_interface_without_touching_base(tmp_path):
    _, model = make_tiny_model(tmp_path)
    conditions = sample_conditions()
    labels = {name: conditions[i] for i, name in enumerate(model.task_names)}
    encoder = StructuredConditionEncoder(
        model.embed_dim,
        object_vocab=build_object_vocab(conditions),
        max_steps=4,
        field_dim=8,
        step_dim=8,
        hidden_dim=24,
    )
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    metrics = distill_interface(
        model, encoder, labels, list(model.task_names),
        steps=400, lr=5e-3, feature_loss_weight=0.0, log_every=0,
    )
    assert metrics["final_loss"] < metrics["initial_loss"] * 0.02
    assert metrics["final_metrics"]["embedding"]["cosine"] > 0.99
    assert metrics["final_metrics"]["embedding"]["mse"] < 1e-3
    for name, parameter in model.named_parameters():
        assert torch.equal(parameter, before[name]), f"base parameter changed: {name}"


def test_distillation_requires_labels_for_all_tasks(tmp_path):
    _, model = make_tiny_model(tmp_path)
    encoder = StructuredConditionEncoder(16, max_steps=4)
    with pytest.raises(KeyError, match="Missing condition labels"):
        distill_interface(model, encoder, {}, list(model.task_names), steps=2)


def test_fusion_action_loss_gradient_routing(tmp_path):
    config, model = make_tiny_model(tmp_path)
    conditions = sample_conditions()
    encoder = StructuredConditionEncoder(
        model.embed_dim,
        object_vocab=build_object_vocab(conditions),
        max_steps=4,
        field_dim=8,
        step_dim=8,
        hidden_dim=24,
    )
    table = make_condition_table(encoder, conditions)
    parameters = select_trainable_parameters(model, encoder, "interface_action")
    assert len(parameters) > 0
    assert all(p.requires_grad for p in encoder.parameters())
    assert model.action_mlp[1].weight.requires_grad
    assert not model.task_projection.weight.requires_grad
    assert not model.future_feature_mlp[1].weight.requires_grad
    assert not model.online_encoder.adapter.query_tokens.requires_grad
    assert not model.online_encoder.backbone.conv1.weight.requires_grad
    assert not model.task_embedding.weight.requires_grad

    batch = make_batch()
    loss, info = fusion_jepa_loss(model, encoder, batch, config, table)
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    assert encoder.field_embeddings["skill"].weight.grad is not None
    assert encoder.output[-1].weight.grad is not None
    assert model.action_mlp[1].weight.grad is not None
    assert model.action_output.weight.grad is not None
    assert model.task_projection.weight.grad is None
    assert model.task_embedding.weight.grad is None
    assert model.online_encoder.adapter.query_tokens.grad is None
    assert model.future_feature_mlp[1].weight.grad is None


def test_fusion_loss_rejects_out_of_range_task_id(tmp_path):
    config, model = make_tiny_model(tmp_path)
    conditions = sample_conditions()
    encoder = StructuredConditionEncoder(
        16, object_vocab=build_object_vocab(conditions), max_steps=4,
        field_dim=8, step_dim=8, hidden_dim=24,
    )
    table = make_condition_table(encoder, conditions)
    batch = make_batch(task_ids=(0, 9))
    with pytest.raises(IndexError, match="condition table"):
        fusion_jepa_loss(model, encoder, batch, config, table)


def test_adapter_centric_trainable_modes(tmp_path):
    _, model = make_tiny_model(tmp_path)
    encoder = StructuredConditionEncoder(16, max_steps=4)
    parameters = select_trainable_parameters(model, encoder, "adapter")
    assert parameters
    assert all(not p.requires_grad for p in encoder.parameters())
    assert model.online_encoder.adapter.query_tokens.requires_grad
    assert not model.action_mlp[1].weight.requires_grad
    assert not model.future_feature_mlp[1].weight.requires_grad
    assert not model.task_projection.weight.requires_grad
    assert not model.online_encoder.backbone.conv1.weight.requires_grad

    parameters = select_trainable_parameters(model, encoder, "interface_adapter")
    assert all(p.requires_grad for p in encoder.parameters())
    assert model.online_encoder.adapter.query_tokens.requires_grad
    assert not model.action_mlp[1].weight.requires_grad
    assert not model.task_projection.weight.requires_grad
    assert sum(p.numel() for p in parameters) == sum(
        p.numel() for p in encoder.parameters()
    ) + sum(p.numel() for p in model.online_encoder.adapter.parameters())

    parameters = select_trainable_parameters(model, encoder, "adapter_action")
    assert all(not p.requires_grad for p in encoder.parameters())
    assert model.online_encoder.adapter.query_tokens.requires_grad
    assert model.action_mlp[1].weight.requires_grad
    assert not model.task_projection.weight.requires_grad
    assert parameters


def test_full_fusion_checkpoint_roundtrip(tmp_path):
    config, model = make_tiny_model(tmp_path)
    conditions = sample_conditions()
    labels = {name: conditions[i] for i, name in enumerate(model.task_names)}
    encoder = StructuredConditionEncoder(
        16, object_vocab=build_object_vocab(conditions), max_steps=4,
        field_dim=8, step_dim=8, hidden_dim=24,
    )
    path = save_fusion_checkpoint(
        tmp_path / "fusion.pt", model, encoder, config,
        task_names=list(model.task_names), labels=labels,
        base_checkpoint_sha256="test",
        metadata={"test": True},
    )
    loaded_config, loaded_model, loaded_encoder, loaded_labels, payload = (
        load_fusion_checkpoint(path)
    )
    assert payload["metadata"] == {"test": True}
    assert loaded_labels == labels
    assert loaded_config.model.vision_encoder.pretrained is False
    for key, value in model.state_dict().items():
        torch.testing.assert_close(loaded_model.state_dict()[key], value)
    with torch.no_grad():
        torch.testing.assert_close(
            loaded_encoder.forward_conditions(conditions),
            encoder.forward_conditions(conditions),
        )


def test_additive_fusion_checkpoint_roundtrip(tmp_path):
    config, model = make_tiny_model(tmp_path)
    conditions = sample_conditions()
    labels = {name: conditions[i] for i, name in enumerate(model.task_names)}
    encoder = AdditiveConditionEncoder(
        16, object_vocab=build_object_vocab(conditions), max_steps=4,
        field_dim=8, field_dropout=0.1,
    ).eval()
    path = save_fusion_checkpoint(
        tmp_path / "additive_fusion.pt", model, encoder, config,
        task_names=list(model.task_names), labels=labels,
        base_checkpoint_sha256="test", metadata={"encoder": "additive"},
    )
    _, _, loaded_encoder, loaded_labels, payload = load_fusion_checkpoint(path)
    assert isinstance(loaded_encoder, AdditiveConditionEncoder)
    assert payload["metadata"] == {"encoder": "additive"}
    assert loaded_labels == labels
    with torch.no_grad():
        torch.testing.assert_close(
            loaded_encoder.forward_conditions(conditions),
            encoder.forward_conditions(conditions),
        )


@pytest.mark.skipif(not SUPPLIED_CHECKPOINT.exists(), reason="local supplied checkpoint not present")
def test_supplied_epoch45_checkpoint_loads_strictly():
    config, model, checkpoint = load_base_model(BASE_CONFIG, SUPPLIED_CHECKPOINT)
    assert checkpoint["epoch"] == 45
    assert len(checkpoint["task_names"]) == 40
    assert tuple(model.task_embedding.weight.shape) == (40, 384)
    assert model.embed_dim == 384
    assert model.action_chunk_size == 16
    assert model.action_dim == 7
    assert model.use_proprio is True
    assert config.model.use_proprio is True
    assert tuple(model.action_min.shape) == (7,)


@pytest.mark.skipif(not DEFAULT_INTERFACE.exists(), reason="local interface checkpoint not present")
def test_supplied_interface_checkpoint_loads():
    encoder, payload = load_interface_checkpoint(DEFAULT_INTERFACE)
    assert encoder.embed_dim == 384
    assert len(payload["task_names"]) == 40
    assert payload["metadata"]["qwen_in_training_graph"] is False
