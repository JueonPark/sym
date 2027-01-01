"""Check profiler accounting on CPU, without timing assertions."""
from copy import deepcopy

import pytest

from bench.issue448.activity import compact_activity
from reloc_torch.stack_plans import COMPACT, FUSED


@pytest.mark.parametrize("plan,kernel", [
    (COMPACT, "triton_poi_fused_as_strided_constant_pad_nd_stack_0"),
    (FUSED, "_compact_pad_stack"),
])
def test_compact_activity_checks_both_uploads_and_fused_launch(plan, kernel):
    record = dict(
        wall_ns=100, copies=[[1, 1, 24, 10, 40], [1, 1, 12, 45, 60]],
        copy_streams=[5, 5], kernels=[[9, 70, 85]], fills=[],
        runtime=[["cudaDeviceSynchronize", 0, 1], ["cudaMemcpyAsync", 6, 9],
                 ["cudaMemcpyAsync", 12, 18], ["cudaStreamSynchronize", 20, 63],
                 ["cuLaunchKernel", 67, 69], ["cudaDeviceSynchronize", 69, 98]],
    )

    def inspect(row, stream=5):
        return compact_activity(row, "pixels/1", plan, [(1, 2), (1, 1)], {9: kernel}, stream)

    summary = inspect(record)
    assert summary["pinned_bytes"] == summary["h2d_bytes"] == 36
    assert summary["active_ns"] == 45 and summary["span_ns"] == 50
    assert summary["before_copy_api_ns"] == 6
    assert summary["copy_gap_ns"] == 5 and summary["to_kernel_ns"] == 10
    with pytest.raises(ValueError):
        inspect(record, stream=7)
    bad = deepcopy(record)
    bad["copies"][0][2], bad["copies"][1][2] = 12, 24
    with pytest.raises(ValueError):
        inspect(bad)
    bad = deepcopy(record)
    bad["runtime"].insert(2, ["cudaStreamSynchronize", 10, 11])
    with pytest.raises(ValueError):
        inspect(bad)
    bad = deepcopy(record)
    bad["kernels"].append([9, 85, 92])
    with pytest.raises(ValueError):
        inspect(bad)
