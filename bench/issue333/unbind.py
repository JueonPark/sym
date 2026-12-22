"""Qwen3 packed KV restore and greedy decode on one SQuAD prefix (#302, #345)."""
import argparse
import json
from pathlib import Path

import torch

from bench.real_workloads.qwen import MODEL, pack_cache, restore_cache, tokenize_requests
from reloc_torch import RelocBackend

from .padded_stack import device_events, timed, warm

REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def unpack(host):
    return host.to("cuda:0").transpose(1, 2).unbind(0)


def check_views(parts, reference, host):
    torch.testing.assert_close(parts, reference, rtol=0, atol=0, check_stride=True)
    storage = parts[0].untyped_storage()
    assert storage.nbytes() == host.nbytes
    for index, part in enumerate(parts):
        assert part.untyped_storage() is storage
        assert part.storage_offset() == index * host.stride(0)


def decode(model, suffix, parts):
    from transformers import DynamicCache

    cache = restore_cache(DynamicCache, parts)
    ids, tokens = suffix, []
    for _ in range(4):
        step = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        ids = step.logits[:, -1].argmax(dim=-1, keepdim=True)
        tokens.append(ids.item())
        cache = step.past_key_values
    return tokens


def benchmark(model, host, suffix, question, profile):
    reference = unpack(host)
    expected = decode(model, suffix, tuple(part.contiguous() for part in reference))
    for arm in ("eager", "inductor", "sym"):
        torch._dynamo.reset()
        backend = RelocBackend(compute_backend="inductor")
        graphs = []

        def capture(gm, args):
            run = backend(gm, args)
            graphs.append((gm.code, run.rewritten.code))
            return run

        def first():
            nonlocal restore
            restore = unpack if arm == "eager" else torch.compile(
                unpack, backend="inductor" if arm == "inductor" else capture,
                fullgraph=True, dynamic=False)
            return restore(host)

        def request():
            tokens = decode(model, suffix, restore(host))
            assert tokens == expected
            return tokens

        restore = None
        try:
            output, cold, _ = timed(first)
            check_views(output, reference, host)
            del output
            transfer = warm(lambda: restore(host))
            _, first_request, _ = timed(request)
            complete = warm(request)
            stats = backend.stats()
            if arm == "sym":
                assert stats["dynamo_compiles"] == stats["replaced_regions"] == 1
                assert stats["folded_executions"] == stats["unbind_transfers"] == 48
                assert stats["unbind_payload_bytes"] == 48 * host.nbytes
                assert not stats["fallbacks"]
            events = device_events(lambda: restore(host)) if profile else None
            print(json.dumps(dict(arm=arm, question=question, shape=list(host.shape),
                                  suffix_tokens=suffix.numel(), tokens=expected,
                                  cold_restore_ms=cold, restore=transfer,
                                  first_request_ms=first_request, request=complete,
                                  bytes=host.nbytes, events=events, stats=stats, graphs=graphs)),
                  flush=True)
        finally:
            backend.close()


def validate(model, host, questions):
    """Check both questions on every requested prefix outside the timing loop."""
    backend = RelocBackend(compute_backend="inductor")
    torch._dynamo.reset()
    try:
        restore = torch.compile(unpack, backend=backend, dynamic=False, fullgraph=True)
        reference = unpack(host)
        for question, tokens in questions:
            suffix = torch.tensor([tokens], device="cuda:0")
            expected = decode(model, suffix, tuple(part.contiguous() for part in reference))
            parts = restore(host)
            check_views(parts, reference, host)
            assert decode(model, suffix, parts) == expected
            print(json.dumps(dict(question=question, prefix=host.size(1), tokens=expected,
                                  checked_views=len(parts))), flush=True)
            del parts
        assert backend.stats()["unbind_transfers"] == len(questions)
        assert not backend.stats()["fallbacks"]
    finally:
        backend.close()


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--squad", type=Path, required=True)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--documents", type=int, default=1,
                        help="Validate two questions per document and time the first question")
    parser.set_defaults(min_prefix=256, max_prefix=4096)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    workload = tokenize_requests(tokenizer, args)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).eval().to("cuda:0")
        for i, (prefix, questions) in enumerate(workload):
            ids = torch.tensor([prefix], device="cuda:0")
            prefill = model(input_ids=ids, use_cache=True, logits_to_keep=1)
            host = pack_cache(torch, prefill.past_key_values)
            del prefill
            if i == 0:
                question, tokens = questions[0]
                benchmark(model, host, torch.tensor([tokens], device="cuda:0"), question, args.profile)
            validate(model, host, questions)
            del host


if __name__ == "__main__":
    main()
