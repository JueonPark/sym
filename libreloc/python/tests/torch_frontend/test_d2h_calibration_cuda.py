"""Check the real calibration arms on a small CUDA input."""
import pytest


@pytest.mark.gpu
def test_calibration_records_each_concrete_path(cuda_device):
    import torch
    from bench.issue401.calibrate import measure, target

    fingerprint = target()
    assert fingerprint["extension_sha256"] and fingerprint["native_sha256"]
    assert "gpu_uuid" not in fingerprint
    assert "gpu_numa" in fingerprint
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        case = measure((3, 32, 32), 127, 5, seed=11, samples=2)
    assert len(case["arms"]) == 15
    assert len(case["order"]) == 3
    assert all(sorted(order) == sorted(case["arms"]) for order in case["order"])
    assert case["arms"]["intact_fx"]["expected_bytes"] == 3072
    for key, arm in case["arms"].items():
        assert len(arm["warm_us"]) == 2
        assert arm["first_us"] > 0 and arm["setup_us"] > 0
        if key != "intact_fx":
            assert arm["observed_bytes_per_call"] == arm["expected_bytes"]
            assert arm["executions"] == 4 and not arm["fallbacks"]
            assert bool(arm["pinned_bytes"]) == key.endswith("/pinned")
