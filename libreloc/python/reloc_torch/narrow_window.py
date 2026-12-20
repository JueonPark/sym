"""Transfer only the logical values of a narrow_window view."""
import torch
from .regions import transfer
from .slice_window import view_plan


def narrow_window_read(node):
    view = transfer(node)
    if view is None:
        return None
    if view.target not in ("narrow", torch.narrow, torch.ops.aten.narrow.default):
        return None
    start = view.args[2] if len(view.args) > 2 else view.kwargs.get("start")
    length = view.args[3] if len(view.args) > 3 else view.kwargs.get("length")
    if type(start) is not int or type(length) is not int or length < 0:
        return None
    return view_plan(node, view, "narrow_window")
