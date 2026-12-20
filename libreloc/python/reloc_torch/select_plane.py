"""Transfer only the logical values of a select_plane view."""
import operator
import torch
from .regions import transfer
from .slice_window import view_plan


def select_plane_read(node):
    view = transfer(node)
    if view is None:
        return None
    if view.target == operator.getitem:
        key = view.args[1]
        keys = key if isinstance(key, tuple) else (key,)
        if (sum(type(k) is int for k in keys) != 1
                or any(type(k) is not int and k != slice(None) for k in keys)):
            return None
    elif view.target in ("select", torch.select, torch.ops.aten.select.int):
        index = view.args[2] if len(view.args) > 2 else view.kwargs.get("index")
        if type(index) is not int:
            return None
    else:
        return None
    return view_plan(node, view, "select_plane")
