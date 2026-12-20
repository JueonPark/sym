"""Transfer only the logical values of a unbind_views view."""
import operator
import torch
from .regions import transfer
from .slice_window import view_plan


def unbind_views_read(node):
    view = transfer(node)
    if view is None:
        return None
    targets = ("unbind", torch.unbind, torch.ops.aten.unbind.int)
    if view is not None and any(u.target in targets for u in node.users):
        return view_plan(node, view, "unbind_views")
    if (view.target != operator.getitem or type(view.args[1]) is not int
            or view.args[0].target not in targets):
        return None
    return view_plan(node, view, "unbind_views")
