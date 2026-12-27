"""Inspect a raw FX upload with known input dtype, without executing it."""
from types import SimpleNamespace

import torch

from . import compat


def upload(node, dtype):
    """Parse device and copy flags without running the original FX code."""
    if (compat.fx_kind(node) != "transfer" or len(node.all_input_nodes) != 1
            or not node.args or node.args[0] is not node.all_input_nodes[0]):
        return None
    source = SimpleNamespace(dtype=dtype, device=torch.device("cpu"))
    try:
        target, args, kwargs = compat.fx_canonical_call(node, source)
        if target not in (torch.ops.aten.to.device, torch.ops.aten._to_copy.default):
            return None
        opts = {k: v for k, v, _ in compat.bound_schema_arguments(target, args, kwargs)}
    except (ValueError, TypeError, RuntimeError):
        return None
    device = opts.get("device")
    nonblocking = opts.get("non_blocking", False)
    if (isinstance(device, torch.device) and device.type == "cuda"
            and opts.get("dtype") in (None, source.dtype)
            and opts.get("layout") in (None, torch.strided)
            and opts.get("memory_format") in (None, torch.preserve_format, torch.contiguous_format)
            and opts.get("pin_memory") in (False, None) and type(nonblocking) is bool):
        return device, nonblocking
    return None
