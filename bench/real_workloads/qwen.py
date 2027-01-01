"""Qwen3-4B host-prefix cache replay on real SQuAD document questions."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

from .common import add_options, checkpoint_revision, cuda_environment, measure, save_report


MODEL = "Qwen/Qwen3-4B-Instruct-2507"


def tokenize_requests(tokenizer, args):
    articles = json.loads(args.squad.read_text(encoding="utf-8"))["data"]
    prepared = []
    for article in articles:
        paragraphs = article["paragraphs"]
        questions = [q for paragraph in paragraphs for q in paragraph["qas"] if q["answers"]]
        if len(questions) < 2:
            continue
        document = "\n\n".join(p["context"] for p in paragraphs)
        ids = [
            tokenizer.apply_chat_template([
                {"role": "user", "content": f"Answer using the document.\n\n{document}\n\nQuestion: {q['question']}"}
            ], add_generation_prompt=True, tokenize=True, return_dict=False)
            for q in questions[:2]
        ]
        first, second = ids
        prefix_length = next((i for i, pair in enumerate(zip(first, second)) if pair[0] != pair[1]),
                             min(len(first), len(second)))
        if not args.min_prefix <= prefix_length <= args.max_prefix or prefix_length >= min(map(len, ids)):
            continue
        prepared.append((first[:prefix_length], [(q["id"], tokens[prefix_length:])
                                                 for q, tokens in zip(questions[:2], ids, strict=True)]))
        if len(prepared) == args.documents:
            break
    if len(prepared) != args.documents:
        raise ValueError("The SQuAD input did not supply the requested number of eligible document prefixes")
    return prepared


def pack_cache(torch, cache):
    tensors = [part[0] for pair in cache.to_legacy_cache() for part in pair]
    heads, length, dim = tensors[0].shape
    host = torch.empty((len(tensors), length, heads, dim), dtype=tensors[0].dtype, pin_memory=True)
    # This is common cache population. It is outside the timed host-hit request.
    for target, tensor in zip(host.unbind(0), tensors, strict=True):
        target.copy_(tensor.transpose(0, 1))
    return host


def restore_cache(dynamic_cache, tensors):
    pairs = zip(tensors[::2], tensors[1::2], strict=True)
    return dynamic_cache.from_legacy_cache(tuple((key.unsqueeze(0), value.unsqueeze(0)) for key, value in pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--squad", type=Path, required=True, help="Official SQuAD dev-v2.0.json")
    parser.add_argument("--revision", help="Checkpoint commit SHA; defaults to the current published commit")
    parser.add_argument("--documents", type=int, default=8)
    parser.add_argument("--min-prefix", type=int, default=256)
    parser.add_argument("--max-prefix", type=int, default=2048)
    parser.add_argument("--new-tokens", type=int, default=16)
    parser.add_argument("--scratch-mib", type=int, default=384)
    add_options(parser)
    args = parser.parse_args()
    if min(args.documents, args.min_prefix, args.new_tokens, args.scratch_mib) < 1:
        parser.error("Document, prefix, generation and scratch limits must be positive")
    if args.max_prefix < args.min_prefix:
        parser.error("Maximum prefix length must be at least the minimum")
    torch, device = cuda_environment(args)
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    from reloc_torch.fast import FastTransfers, KVCacheSwap

    args.revision = checkpoint_revision(MODEL, args.revision)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=args.revision)
    workload = tokenize_requests(tokenizer, args)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=args.revision, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).eval().to(device)
    stop = model.generation_config.eos_token_id
    eos = set(stop if isinstance(stop, list) else [stop])

    def forward(ids, cache=None):
        return model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)

    with torch.inference_mode(), FastTransfers(device, gather_threads=args.threads, contexts=1,
                                               max_scratch_bytes=args.scratch_mib << 20) as owner:
        swap = KVCacheSwap(owner, model.config.num_key_value_heads, model.config.head_dim, dtype="bfloat16")
        requests = []
        for prefix, questions in workload:
            prefix_ids = torch.tensor([prefix], dtype=torch.long)
            prefill = forward(prefix_ids.to(device))
            host = pack_cache(torch, prefill.past_key_values)
            del prefill
            for qid, suffix in questions:
                requests.append((qid, prefix_ids, torch.tensor([suffix], dtype=torch.long), host))

        def packed_torch(_, host):
            packed = host.to(device, non_blocking=True)
            return restore_cache(DynamicCache, list(packed.transpose(1, 2).contiguous().unbind(0)))

        def view_torch(_, host):
            packed = host.to(device, non_blocking=True)
            return restore_cache(DynamicCache, packed.transpose(1, 2).unbind(0))

        def sym_restore(_, host):
            # DynamicCache accepts strided keys and values. The individual
            # views keep the shared CUDA allocation alive as the cache grows.
            packed = swap.restore_packed_wire(host)
            return restore_cache(DynamicCache, packed.transpose(1, 2).unbind(0))

        def wire_stats():
            # The wire path counts actual packed copies separately from
            # native layout dispatches. There is one swap in this benchmark.
            counters, = owner.stats()["wire_restore"]
            return {"logical_transfers": counters["packed_groups"], "payload_bytes": counters["payload_bytes"]}

        def recompute(prefix, _):
            return forward(prefix.to(device)).past_key_values

        def run(request, restore):
            _, prefix, suffix, host = request
            start = perf_counter_ns()
            cache = restore(prefix, host)
            step = forward(suffix.to(device), cache)
            tokens = []
            for i in range(args.new_tokens):
                token = step.logits[:, -1].argmax(dim=-1, keepdim=True)
                token_id = token.item()
                if i == 0:
                    ttft_ms = (perf_counter_ns() - start) / 1e6
                tokens.append(token_id)
                if token_id in eos or i + 1 == args.new_tokens:
                    break
                step = forward(token, step.past_key_values)
            return tokens, ttft_ms

        def check_cache(cache, expected):
            restored = (part[0] for pair in cache.to_legacy_cache() for part in pair)
            for tensor, ref in zip(restored, expected, strict=True):
                torch.testing.assert_close(tensor, ref, rtol=0, atol=0)

        for _, prefix, _, host in requests[::2]:
            expected = host.to(device).transpose(1, 2)
            for restore in (sym_restore, view_torch):
                check_cache(restore(prefix, host), expected)
            del expected
        swap.drain()

        def check(found, reference):
            if found[0] != reference[0]:
                raise RuntimeError(f"Greedy output mismatch: {found[0]} vs {reference[0]}")

        arms = {"torch_packed": lambda x: run(x, packed_torch), "torch_view": lambda x: run(x, view_torch),
                "torch_recompute": lambda x: run(x, recompute), "sym": lambda x: run(x, sym_restore)}
        rows = measure(torch, device, arms, requests, check, args, sym_stats=wire_stats,
                       per_response=lambda x: {"output_tokens": len(x[0]), "ttft_ms": x[1]})
        swap.drain()
        save_report(torch, device, args, model=MODEL, dataset="SQuAD v2 development set",
                    transformers=transformers.__version__, mode="serial host-prefix-hit replay",
                    requests=[{"question_id": q, "prefix_tokens": p.numel(), "suffix_tokens": s.numel(),
                               "prefix_payload_bytes": h.numel() * h.element_size()} for q, p, s, h in requests],
                    sym_stats=owner.stats(), measurements=rows)


if __name__ == "__main__":
    main()
