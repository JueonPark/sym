"""Read metadata and recognize unmodified host-to-device copies in raw FX."""

import torch

from . import compat


def value(node):
    return compat.graph_value(node) if isinstance(node, torch.fx.Node) else None


def transfer(node, *, nonblocking=False):
    if not isinstance(node, torch.fx.Node) or compat.fx_kind(node) != "transfer" or not node.args:
        return None
    src = node.args[0]
    before, after = value(src), value(node)
    if not (isinstance(before, torch.Tensor) and isinstance(after, torch.Tensor)
            and before.layout == after.layout == torch.strided
            and (before.device.type, after.device.type) == ("cpu", "cuda")
            and before.dtype == after.dtype and not before.is_quantized):
        return None
    try:
        target, args, kwargs = compat.fx_canonical_call(node, before)
        opts = {k: v for k, v, _ in compat.bound_schema_arguments(target, args, kwargs)}
    except (ValueError, TypeError, RuntimeError):
        return None
    if (opts.get("non_blocking", False) is nonblocking
            and opts.get("memory_format") in (None, torch.preserve_format)
            and opts.get("pin_memory") in (False, None) and "other" not in opts):
        return src
    return None
