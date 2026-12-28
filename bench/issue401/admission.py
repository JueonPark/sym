"""Evaluate actual static admissions, separate transparent Torch and model requests."""
import argparse
from contextlib import ExitStack
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from uuid import uuid4

import torch

from bench.issue333.padded_stack import timed
from bench.real_workloads.realesrgan import forward, image_tensor, load_model, sha256
from reloc_torch import D2HAdmission, D2HPolicy, RelocBackend
from reloc_torch.d2h_profile import D2HProfile
from .admission_report import HELD, MATCHED, MODEL_SHAPES, REQUESTS, check_action
from .benchmark import _check
from .calibrate import conversion, measure, target
from .protocol import EXECUTION, OPTIONS, ROUNDS, SAMPLES


class Observed(RelocBackend):
    def __call__(self, gm, inputs):
        result = super().__call__(gm, inputs)
        self.intact = result.rewritten is gm
        self.handles = result.handles
        return result

    def observation(self):
        stats = self.stats()
        decision, = stats["d2h_admission"]["decisions"]
        return dict(intact=self.intact, handles=len(self.handles), decision=decision,
                    inductor=stats["inductor_executions"], folded=stats["folded_executions"],
                    fallbacks=stats["fallbacks"])


def factories(shape, profile):
    n = math.prod(shape)
    config = D2HAdmission(profile=profile, context="isolated_inference", state="warm")
    policies = dict(full=D2HPolicy(5*n, 4*n), limited=D2HPolicy(4*n, 0, allow_triton=False))
    return {name: partial(Observed, compute_backend="inductor", d2h_policy=policy, d2h_admission=config)
            for name, policy in policies.items()}


def requests(shape, profile, infer, rng):
    """The transparent arm moves the complete chain to CUDA before Inductor."""
    torch._dynamo.reset()
    expected = conversion(0, 255)(infer())
    with ExitStack() as stack:
        backend = factories(shape, profile)["full"]()
        compat = RelocBackend(compute_backend="inductor", d2h_policy=D2HPolicy(
            5*math.prod(shape), 4*math.prod(shape)))
        for owner in (backend, compat):
            stack.callback(owner.close)
        host = conversion(0, 255)
        arms = {"intact_fx": torch.compile(host, **OPTIONS),
                "admit": torch.compile(host, **(OPTIONS | dict(backend=backend))),
                "compat": torch.compile(host, **(OPTIONS | dict(backend=compat))),
                "transparent": torch.compile(conversion(5, 255), **OPTIONS)}
        names = sorted(arms)
        samples = {k: [] for k in names}
        order = []
        for i in range(REQUESTS + 1):
            rng.shuffle(names)
            order.append(names.copy())
            for name in names:
                out, ms, _ = timed(lambda: arms[name](infer()))
                _check(name, out, expected)
                if i:
                    samples[name].append(1000*ms)
                del out
        observation = backend.observation()
        check_action(observation, REQUESTS + 1)
        if compat.stats()["folded_executions"] != REQUESTS + 1 or compat.stats()["fallbacks"]:
            raise RuntimeError("compatibility dispatch changed")
        return dict(shape=shape, samples=samples, order=order, observation=observation,
                    output_sha256=hashlib.sha256(expected.numpy().tobytes()).hexdigest())


def worker(index, profile, assets):
    seed = 40800 + index
    rng = random.Random(seed)
    torch.set_num_threads(8)
    torch.backends.cudnn.deterministic = True
    schedule = list(HELD + MATCHED)
    rng.shuffle(schedule)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        report = dict(seed=seed, index=index, round_id=uuid4().hex, target=target(),
                      execution=EXECUTION, profile_sha256=profile.sha256, cases=[], requests=[],
                      revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                      assets={name: sha256(assets / name) for name in
                              ("dog.jpg", "RealESRGAN_x4plus.pth", "arch_util.py", "rrdbnet_arch.py")})
        for shape, scale, original in schedule:
            case = measure(shape, scale, original, seed=rng.randrange(2**32), samples=SAMPLES,
                           extra=factories(shape, profile))
            for name in ("full", "limited"):
                check_action(case["arms"][name], SAMPLES + 2)
            report["cases"].append(case)
            print(index, shape, scale, original, flush=True)
        gpu = torch.device("cuda:0")
        model = load_model(torch, assets, gpu)
        for shape in MODEL_SHAPES:
            image = image_tensor(torch, assets / "dog.jpg", (shape[2]//4, shape[1]//4))
            report["requests"].append(requests(shape, profile, lambda: forward(model, image, gpu), rng))
            print(index, "requests", shape, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--worker", type=int, choices=range(ROUNDS), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is None:
        for i in range(ROUNDS):
            subprocess.run([sys.executable, "-m", "bench.issue401.admission", str(args.directory),
                            "--assets", str(args.assets), "--sha256", args.sha256, "--worker", str(i)],
                           check=True)
        return
    profile = D2HProfile.load(args.directory / "profile.json", sha256=args.sha256)
    result = worker(args.worker, profile, args.assets)
    with (args.directory / f"admission-{args.worker}.json").open("x") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    main()
