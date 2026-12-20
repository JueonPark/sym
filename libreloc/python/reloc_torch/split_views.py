"""Transfer only the logical values of a split_views view."""
import operator
import torch
from .regions import transfer
from .slice_window import view_plan


def split_views_read(node):
    view = transfer(node)
    if view is None:
        return None
    targets = ("split", torch.split, torch.ops.aten.split.Tensor, torch.ops.aten.split_with_sizes.default)
    if (view.target != operator.getitem or type(view.args[1]) is not int
            or view.args[0].target not in targets):
        return None
    return view_plan(node, view, "split_views")
