import pytest

from bench.real_workloads.realesrgan import cpu_rgb8, vectorized_rgb8


def test_vectorized_host_matches_numpy_for_all_finite_half_values():
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    values = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.float16)
    wide = values[values.isfinite()].float().repeat(3, 1, 1)
    expected = cpu_rgb8(wide.clone())
    actual = vectorized_rgb8(torch, wide)
    assert actual.dtype == np.uint8
    np.testing.assert_array_equal(actual, expected)
