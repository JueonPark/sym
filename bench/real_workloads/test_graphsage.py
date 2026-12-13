import pytest

from bench.real_workloads.graphsage import staging_chunk


def test_large_trace_has_room_for_both_padded_slots():
    payloads = [22 << 20, 25 << 20]
    assert staging_chunk(payloads, 9 << 20) == 4 << 20
    assert staging_chunk(payloads, 8 << 20) is None


@pytest.mark.parametrize("payloads", [[1 << 20], [4 << 20, 26 << 20], [15 << 20]])
def test_small_or_mixed_trace_preserves_native_schedule(payloads):
    assert staging_chunk(payloads, 64 << 20) is None


def test_staging_budget_must_cover_native_small_wire():
    with pytest.raises(ValueError, match="4 MiB"):
        staging_chunk([1 << 20], 3 << 20)
