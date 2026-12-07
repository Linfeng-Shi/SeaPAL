import torch

from method.V21.config import ModelConfig
from method.V21.ablations import (
    ABLATION_FULL_V21,
    ABLATION_NO_LLM,
    ABLATION_TIME_LLM_CONTEXT,
    ABLATION_TIME_LLM_REPROGRAMMING,
    TimeLLMContextPhysicsTokenLLM,
    TimeLLMReprogramming,
    model_class_for_ablation,
)
from method.V21.model import SeaClutterV21
from method.V21.run_task4_ablations import TASK4_ABLATION_SPLIT


def test_task4_ablation_split_is_exactly_04_06_00():
    assert TASK4_ABLATION_SPLIT == (0.4, 0.6, 0.0)
    assert sum(TASK4_ABLATION_SPLIT) == 1.0


def test_time_llm_reprogramming_matches_output_contract_and_backpropagates():
    layer = TimeLLMReprogramming(
        d_target=8,
        d_llm=12,
        vocab_size=17,
        num_tokens=5,
        n_heads=2,
        d_keys=4,
        dropout=0.0,
    )
    target = torch.randn(3, 7, 8, requires_grad=True)
    vocabulary = torch.randn(17, 12)
    output = layer(target, vocabulary)
    assert output.shape == (3, 7, 12)
    output.square().mean().backward()
    assert target.grad is not None
    assert layer.mapping_layer.weight.grad is not None


def test_time_llm_context_prompt_contains_all_reference_statistics():
    patches = torch.zeros(2, 8, 8, 23)
    patches[0, ..., 0] = torch.arange(64).reshape(8, 8)
    patches[1, ..., 0] = torch.arange(64, 0, -1).reshape(8, 8)
    texts = TimeLLMContextPhysicsTokenLLM.prompt_texts(patches, pred_len=64)
    assert len(texts) == 2
    for text in texts:
        assert "minimum" in text
        assert "maximum" in text
        assert "median" in text
        assert "trend" in text
        assert "top 5 lags" in text
    assert "upward" in texts[0]
    assert "downward" in texts[1]


def test_all_ablation_models_use_the_direct_query_protocol():
    assert model_class_for_ablation(ABLATION_FULL_V21) is not SeaClutterV21
    assert model_class_for_ablation(ABLATION_NO_LLM) is not SeaClutterV21
    assert model_class_for_ablation(ABLATION_TIME_LLM_REPROGRAMMING) is not SeaClutterV21
    assert model_class_for_ablation(ABLATION_TIME_LLM_CONTEXT) is not SeaClutterV21


def test_no_llm_direct_query_model_has_640_wide_forecast_head():
    model_class = model_class_for_ablation(ABLATION_NO_LLM)
    model = model_class(
        ModelConfig(use_llm=False, metadata_dropout=0.0, enable_speckle=False)
    )
    assert model.forecast_head.in_features == 640
