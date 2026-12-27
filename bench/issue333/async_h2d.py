"""Qwen3 pinned BF16 upload, packed KV restore and four-token SQuAD request."""
import argparse
import json
from pathlib import Path

import torch

from bench.real_workloads.qwen import MODEL, pack_cache, tokenize_requests
from reloc_torch import RelocBackend

from .padded_stack import timed, warm
from .unbind import REVISION, decode


def upload(host):
    return host.to("cuda:0", non_blocking=True)


def restore(host):
    return upload(host).transpose(1, 2).contiguous().unbind(0)


def benchmark(model, host, suffix, profile):
    assert host.is_pinned()
    expected = restore(host)
    tokens = decode(model, suffix, expected)
    torch._dynamo.reset()
    backend = RelocBackend(compute_backend="inductor")
    graphs, arms = [], {}

    def capture(gm, inputs):
        result = backend(gm, inputs)
        graphs.append(dict(before=gm.code, after=result.rewritten.code))
        return result

    def measure(fn, impl, check):
        def first():
            nonlocal run
            run = fn if impl is None else torch.compile(fn, backend=impl, fullgraph=True, dynamic=False)
            return run(host)

        run = None
        output, cold, peak = timed(first)
        check(output)
        del output
        return run, dict(cold_ms=cold, cold_peak_bytes=peak, **warm(lambda: run(host)))

    def check_upload(output):
        torch.testing.assert_close(output.cpu(), host, rtol=0, atol=0, check_stride=True)

    def check_restore(output):
        torch.testing.assert_close(output, expected, rtol=0, atol=0, check_stride=True)

    try:
        for name, impl in (("eager", None), ("inductor", "inductor"), ("sym", capture)):
            copy, transfer = measure(upload, impl, check_upload)
            unpack, packed = measure(restore, impl, check_restore)

            def request():
                actual = decode(model, suffix, unpack(host))
                assert actual == tokens

            _, first, _ = timed(request)
            complete = warm(request)
            arms[name] = copy, unpack
            print(json.dumps(dict(arm=name, upload=transfer, restore=packed,
                                  first_request_ms=first, request=complete, tokens=tokens)), flush=True)
        stats = backend.stats()
        assert stats["folded_executions"] == stats["native_executions"] == 72, stats
        assert stats["async_h2d_bytes"] == 72 * host.nbytes
        assert not stats["fallbacks"] and stats["replaced_regions"] == len(graphs) == 2
        print(json.dumps(dict(graphs=graphs, stats=stats)), flush=True)
        if profile:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            for name, (copy, unpack) in arms.items():
                for case, run in (("upload", copy), ("restore", unpack)):
                    with torch.cuda.nvtx.range(f"{name}_{case}"):
                        run(host)
                        torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
    finally:
        backend.close()


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--squad", type=Path, required=True)
    parser.add_argument("--profile", action="store_true", help="trace one warm upload and restore per arm")
    parser.set_defaults(documents=1, min_prefix=256, max_prefix=4096)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    (prefix, questions), = tokenize_requests(tokenizer, args)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).eval().to("cuda:0")
        prefill = model(input_ids=torch.tensor([prefix], device="cuda:0"),
                        use_cache=True, logits_to_keep=1)
        host = pack_cache(torch, prefill.past_key_values)
        del prefill
        question, tokens = questions[0]
        print(json.dumps(dict(question=question, shape=list(host.shape), bytes=host.nbytes,
                              gpu=torch.cuda.get_device_name(), torch=torch.__version__)), flush=True)
        benchmark(model, host, torch.tensor([tokens], device="cuda:0"), args.profile)


if __name__ == "__main__":
    main()
