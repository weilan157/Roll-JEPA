from unittest.mock import patch

import pytest
import torch

from ..fusion_policy import QwenFusionPolicy
from ..interface import StructuredConditionEncoder
from .helpers import make_tiny_model, sample_conditions


def _tiny_inputs(model, batch=2):
    generator = torch.Generator().manual_seed(7)
    pixel_values = torch.randint(
        0, 256, (batch, 1, 3, 64, 64), dtype=torch.uint8, generator=generator
    )
    state = torch.randn(batch, 7, generator=generator) * 0.2
    task_ids = torch.tensor([0, 2], dtype=torch.long)[:batch]
    action_sequence = torch.randn(batch, model.action_chunk_size, 7, generator=generator) * 0.2
    return pixel_values, state, task_ids, action_sequence


def test_embedding_override_matches_task_id_path(tmp_path):
    _, model = make_tiny_model(tmp_path)
    pixel_values, state, task_ids, actions = _tiny_inputs(model)
    with torch.inference_mode():
        features = model.encode(pixel_values)
        expected = model.predict(
            features, state, task_ids, action_sequence=actions
        )
        override_embedding = model.task_embedding(task_ids)
        actual = model.predict(
            features, state, action_sequence=actions,
            task_embedding=override_embedding,
        )
    torch.testing.assert_close(actual["action"], expected["action"], rtol=0, atol=1e-6)
    torch.testing.assert_close(
        actual["future_features"], expected["future_features"], rtol=0, atol=1e-6
    )


def test_embedding_override_rejects_ambiguous_or_bad_inputs(tmp_path):
    _, model = make_tiny_model(tmp_path)
    pixel_values, state, task_ids, _ = _tiny_inputs(model)
    features = model.encode(pixel_values)
    embedding = model.task_embedding(task_ids)
    with pytest.raises(ValueError, match="exactly one"):
        model.predict_action(features, state)
    with pytest.raises(ValueError, match="exactly one"):
        model.predict_action(
            features, state, task_ids, task_embedding=embedding
        )
    with pytest.raises(ValueError, match="Expected task_embedding shape"):
        model.predict_action(features, state, task_embedding=embedding[:, :-1])


def test_fusion_wrapper_matches_base_when_encoder_emits_task_embeddings(tmp_path):
    _, model = make_tiny_model(tmp_path)
    torch.manual_seed(0)
    encoder = StructuredConditionEncoder(
        16, object_vocab=["red bowl", "blue plate"], max_steps=4,
        field_dim=8, step_dim=8, hidden_dim=24,
    ).eval()
    wrapper = QwenFusionPolicy(model, encoder).eval()
    pixel_values, state, task_ids, _ = _tiny_inputs(model)
    conditions = sample_conditions()[:2]
    with torch.inference_mode(), patch.object(
        encoder, "forward_conditions", return_value=model.task_embedding(task_ids)
    ):
        fused = wrapper.predict_action(pixel_values, state, conditions)
        based = model(pixel_values, state, task_ids)["action"]
    torch.testing.assert_close(fused, based, rtol=0, atol=1e-6)
    assert fused.shape == (2, model.action_chunk_size, 7)


def test_fusion_wrapper_rejects_dimension_mismatch(tmp_path):
    _, model = make_tiny_model(tmp_path)
    encoder = StructuredConditionEncoder(
        8, max_steps=4, field_dim=4, step_dim=4, hidden_dim=8
    )
    with pytest.raises(ValueError, match="Condition encoder outputs"):
        QwenFusionPolicy(model, encoder)
