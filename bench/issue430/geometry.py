"""Isolate padding-only fill and coalesced H2D on the paired DETR controls."""
from .baseline import paired_gains
from .direct import DIRECT, Direct

C2 = "detr.v1/direct_padding"
C3 = "detr.v1/direct_geometry"
BOTH = "detr.v1/direct_geometry_padding"


def expected_plan(path, shapes):
    """Predict submissions independently from the two original FP32 RGB shapes."""
    height, width = map(max, zip(*shapes))
    batch = len(shapes)*3*height*width*4
    copies, fills = [], []
    payload = 0
    for h, w in shapes:
        payload += 3*h*w*4
        if h == height and w == width:
            copies.append("contiguous")
        elif h == height or (w == width and height*width*4 < 2**31):
            copies.append("2d")
        else:
            copies.append("3d")
        if w < width:
            fills.append("2d" if h == height else "3d")
        if h < height:
            fills.append("2d" if height*width*4 < 2**31 else "3d")
    padding = path in (C2, BOTH)
    geometry = path in (C3, BOTH)
    return dict(copy_modes=copies if geometry else ["per_plane"]*len(shapes),
                copy_calls=len(shapes)*(1 if geometry else 3),
                fill_modes=fills if padding else ["contiguous"],
                zero_bytes=batch-payload if padding else batch)


class Geometry(Direct):
    modes = {**Direct.modes, C2: "direct_padding", C3: "direct_geometry", BOTH: "direct_geometry_padding"}
    execution = dict(Direct.execution, stack_h2d=modes)
    counters = Direct.counters + ("direct_stack_last",)

    def plan(self, name, path):
        return expected_plan(path, self.schedule("validation")[name][1:])

    def zero_bytes(self, name, path):
        return self.plan(name, path)["zero_bytes"]

    def verify_rewrite(self, name, path, after, stats):
        super().verify_rewrite(name, path, after, stats)
        if path in self.modes and stats["direct_stack_last"] != self.plan(name, path):
            raise ValueError(f"unexpected stack geometry for {name} on {path}")

    def summarize(self, name, cases):
        rows = super().summarize(name, cases)
        for path in self.modes:
            row = rows[path]
            row["plan"] = cases[0]["graphs"][path]["stats"]["direct_stack_last"]
            if path != DIRECT:
                row["gain_vs_c1"] = paired_gains(rows[DIRECT]["p50_us"], row["p50_us"])
        return rows


STUDY = Geometry()

if __name__ == "__main__":
    STUDY.main("bench.issue430.geometry", __doc__)
