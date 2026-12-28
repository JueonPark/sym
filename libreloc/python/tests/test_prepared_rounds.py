"""Saved prepared H2D experiments check row identity and resource preconditions."""
import pytest


def test_replay_does_not_pool_resource_states_or_equal_wire_rows():
    from bench.issue401.prepared import CPU, FUSED, STAGED, catalog, validate
    rows = catalog(512, 'reuse_cpu')
    assert rows[CPU]['state'] == 'warm'
    assert rows[FUSED]['state'] == rows[STAGED]['state'] == 'growth'
    assert rows[FUSED]['wire_bytes'] == rows[STAGED]['wire_bytes'] == 524288
    assert rows[FUSED]['device_bytes'] == 1048576
    assert rows[STAGED]['device_bytes'] == 524288
    validate(rows, 512, 'reuse_cpu')
    for broken in (catalog(512, 'reset'), catalog(512, 'grow'), catalog(96, 'reuse_cpu'),
                   {CPU: rows[CPU], STAGED: rows[STAGED]}):
        with pytest.raises(ValueError):
            validate(broken, 512, 'reuse_cpu')
