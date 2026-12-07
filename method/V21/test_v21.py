import torch

from method.V21.config import ModelConfig
from method.V21.losses import forecast_objective, group_balanced_mean
from method.V21.model import (
    DomainConditionedTokenAffine,
    EXAMPLE_OUTCOME_PROMPT,
    SeaClutterV21,
    interpretable_forecast_basis,
)


def _batch(batch_size=2):
    amplitude = torch.rand(batch_size, 64, 1) + 1.0
    phase = torch.rand(batch_size, 64, 1) * (2.0 * torch.pi)
    x = torch.cat((amplitude * torch.cos(phase), amplitude * torch.sin(phase), amplitude), dim=-1)
    metadata = torch.zeros(batch_size, 14)
    affines = torch.zeros(batch_size, 3, 2)
    affines[:, :, 0] = 1.0
    return x, metadata, affines


@torch.no_grad()
def _install_bank(model: SeaClutterV21):
    x, metadata, affines = _batch(batch_size=model.config.exemplar_bank_size)
    metadata[:, 0] = torch.linspace(0.0, 1.0, model.config.exemplar_bank_size)
    _, physics, _, patches = model.physical_inputs(x, affines)
    coefficients = torch.randn(model.config.exemplar_bank_size, model.config.forecast_basis_dim) * 0.05
    sample_indices = torch.arange(model.config.exemplar_bank_size)
    groups = sample_indices.remainder(8)
    model.install_exemplar_bank(
        patches, physics, metadata, coefficients, sample_indices, groups
    )
    return x, metadata, affines, physics


def test_v21_anchor_token_four_query_and_forward_contract():
    model = SeaClutterV21(ModelConfig(use_llm=False, metadata_dropout=0.0, enable_speckle=False))
    x, metadata, affines = _batch()
    output = model(x, metadata, affines)
    _, physics, _, patches = model.physical_inputs(x, affines)
    assert physics.shape == (2, 68)
    assert model.llm.family_ids.numel() == 42
    assert model.llm._numeric_tokens(patches, physics, metadata).shape == (2, 42, 160)
    assert output["prediction_dataset"].shape == (2, 64)
    assert output["forecast_coefficients"].shape == (2, 6)
    assert output["target_coefficient_scale"].shape == (6,)
    assert output["query_states"].shape == (2, 4, 160)
    assert output["concatenated_query_state"].shape == (2, 640)
    assert model.forecast_head.in_features == 640
    assert abs(float(output["forecast_shrinkage"]) - 0.43) < 1e-6


def test_target_basis_orthogonality():
    basis = interpretable_forecast_basis(64)
    gram = basis.transpose(0, 1) @ basis / 64.0
    assert torch.allclose(gram, torch.eye(6), atol=2e-5)


def test_exemplar_outcome_prompt_names_all_six_checkpoint_modes():
    for mode in ("level", "trend", "decay-8", "decay-32", "decay-128", "decay-512"):
        assert mode in EXAMPLE_OUTCOME_PROMPT


def test_condition_affine_is_exact_identity_at_initialization():
    adapter = DomainConditionedTokenAffine(metadata_dim=14, width=160, rank=8, scale=0.10)
    tokens = torch.randn(3, 7, 160)
    metadata = torch.randn(3, 14)
    conditioned, gamma, beta = adapter(tokens, metadata)
    assert torch.equal(conditioned, tokens)
    assert torch.count_nonzero(gamma) == 0
    assert torch.count_nonzero(beta) == 0


def test_group_balanced_mean_does_not_overweight_long_groups():
    values = torch.tensor([1.0, 1.0, 9.0])
    groups = torch.tensor([10, 10, 20])
    assert torch.allclose(group_balanced_mean(values, groups), torch.tensor(5.0))
    weights = torch.tensor([0.75, 0.75, 1.50])
    assert torch.allclose(group_balanced_mean(values, groups, weights), torch.tensor(5.0))
    assert not torch.allclose(group_balanced_mean(values, groups), values.mean())


def test_joint_objective_uses_only_existing_future_amplitude_labels():
    model = SeaClutterV21(
        ModelConfig(use_llm=False, metadata_dropout=0.0, enable_speckle=False)
    )
    x, metadata, affines = _batch(batch_size=4)
    outputs = model(x, metadata, affines)
    target = outputs["prediction_dataset"].detach() + 0.01 * torch.randn(4, 64)
    loss = forecast_objective(outputs, target, groups=torch.tensor([0, 0, 1, 2]))
    assert torch.isfinite(loss.primary)
    assert set(
        (
            "loss_group_balanced_amplitude_mse",
            "loss_train_whitened_coefficient_huber",
            "loss_adapter_regularization",
        )
    ).issubset(loss.metrics)
    loss.primary.backward()


def test_training_only_exemplar_bank_retrieves_two_nonself_examples():
    model = SeaClutterV21(
        ModelConfig(use_llm=False, metadata_dropout=0.0, enable_speckle=False)
    ).eval()
    x, metadata, affines, physics = _install_bank(model)
    selected, distances = model.llm._retrieve(
        physics[:3], metadata[:3], torch.arange(3)
    )
    assert selected.shape == (3, 2)
    assert distances.shape == (3, 2)
    assert torch.all(selected != torch.arange(3).unsqueeze(1))
    output = model(x[:3], metadata[:3], affines[:3], sample_indices=torch.arange(3))
    assert float(output["exemplar_prompt_active"]) == 1.0
    assert torch.isfinite(output["exemplar_retrieval_distance_mean"])
    assert output["prediction_dataset"].shape == (3, 64)


def test_v21_has_fixed_text_prompt_and_no_trainable_soft_prompt():
    model = SeaClutterV21(
        ModelConfig(use_llm=False, metadata_dropout=0.0, enable_speckle=False)
    )
    assert model.llm.soft_prompt_delta is None
    assert model.config.prompt_tuning is False
    assert model.config.prompt_delta_scale == 0.0
