"""Run the decision benchmark on a small resident tensor without model assets."""
import pytest
import torch


@pytest.mark.gpu
def test_measure_actual_decisions_and_matched_outputs(cuda_device):
    from bench.issue401.benchmark import measure

    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        source = torch.rand((3, 64, 64), dtype=torch.float16, device=cuda_device)
        report = measure(source, lambda: source.clone(), 4 * source.numel(),
                         samples=2, requests=1, seed=42)
    arms = report["arms"]
    assert arms["auto_host"]["selected"]["implementation"] == "triton_pack"
    assert arms["limited_host"]["selected"]["cut"] == 4
    assert arms["limited_device"]["original_cut"] == 5
    assert arms["limited_host"]["observed_bytes_per_call"] == 49152
    assert arms["pinned_to_pageable"]["selected"]["pinned_bytes"] == 12288
    assert arms["inductor_host"]["expected_bytes"] == 24576
    assert arms["inductor_device"]["expected_bytes"] == 12288
    for i in range(6):
        assert arms[f"cut{i}"]["selected"]["cut"] == i
        assert arms[f"cut{i}"]["selected"]["implementation"] == "torch_stages"
    for arm in arms.values():
        assert len(arm["conversion"]["ms"]) == 2
        assert len(arm["request"]["ms"]) == 1
        assert arm["cold_ms"] > 0
