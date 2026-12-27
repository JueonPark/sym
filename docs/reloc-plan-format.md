# Reloc Plan Wire Formats

Binary encoding of a `#reloc.plan` attribute for the compiler → runtime
handoff. The decoder (`libreloc`, P2) never links MLIR: everything needed to
interpret a plan is defined here. The compiler-side encoder is
`mlir::reloc::encodePlan` (`sym/dialect/reloc/IR/RelocSerialization.h`).

Design rules for v0: fixed-width little-endian integers only, length-prefixed
strings, every section always present in a fixed order, no varints, no
compression, no optional sections. Inputs the format cannot represent are
encoder errors, never silent truncation.

## Primitives

| name | encoding |
|------|----------|
| `u8` | 1 byte |
| `u32` | 4 bytes, little-endian, unsigned |
| `i64` | 8 bytes, little-endian, two's complement |
| `str` | `u32` byte length, then that many UTF-8 bytes (no terminator) |

## Expressions (`expr`)

A symbolic scalar is a postfix opcode stream evaluated on a stack machine.
Encoding: `u32 op_count`, then `op_count` operations. A valid stream leaves
exactly one value on the stack. Binary operators pop the right operand, then
the left, and push the result.

| opcode | name | inline operand | meaning |
|--------|------|----------------|---------|
| `0x00` | PUSH_SYM | `u32` symbol index | push the value of symbol table entry *i* |
| `0x01` | PUSH_CONST | `i64` value | push a constant |
| `0x02` | ADD | — | push `l + r` |
| `0x03` | SUB | — | push `l - r` |
| `0x04` | MUL | — | push `l * r` |
| `0x05` | FLOORDIV | — | push `l floordiv r` (rounds toward −∞) |
| `0x06` | MOD | — | push `l mod r` (floor modulo; result has the divisor's sign) |
| `0x07` | PUSH_DIM | `u32` dim index | push destination-axis coordinate *d_i* — valid **only** inside inverse-map expressions |

FLOORDIV/MOD semantics match MLIR affine `floordiv`/`mod` and sym's pinned
`div`/`mod` semantics.

## Element types (`type`)

`u8 kind` + `u32 bitwidth`:

| kind | meaning | valid bitwidths |
|------|---------|-----------------|
| `0` | IEEE float | 16, 32, 64 |
| `1` | bfloat | 16 |
| `2` | signless integer | 1..64 |
| `3` | index | 64 (by convention) |

Anything else (complex types, non-signless integers, exotic floats, integers
wider than 64 bits) is unrepresentable in v0.

## Tensor descriptor (`tensor_desc`)

```
u32 rank
rank × expr        extents
u32 stride_count   (0 = canonical row-major, else == rank)
stride_count × expr strides
expr               offset
type               element type
```

## Typed value (`typed_value`, pad fill)

`type` + `u64 raw` — the value's bit pattern zero-extended to 64 bits
(IEEE/bfloat bit pattern for floats, two's-complement bits for integers),
little-endian.

## Plan layout (fixed section order)

```
0. magic            4 bytes ASCII "RPLN"
1. version          u32 = 0
2. symbol table     u32 count, count × str
3. src              tensor_desc
4. dst              tensor_desc
5. perm             u32 count, count × u32     (dst axis k <- src-view axis perm[k])
6. axes             u32 count, per axis:
                      str name, expr extent, expr src_stride, expr dst_stride
7. pad_fill         u32 count, per entry:
                      u32 dst_axis, expr lo, expr hi, typed_value fill
                      (lo/hi are leading/trailing pad WIDTHS, tensor.pad-style)
8. divisibility     u32 count, per entry: expr, i64 divisor
9. alignment        u32 count, per entry: u32 axis, i64 bytes
                      (axis < the axis count; enforced by the attribute
                      verifier, so the u32 narrowing is lossless)
10. contiguity      u32 count, count × u8 (0 or 1; count is 0 or the axis count)
11. flags           u8 no_copy, u8 runtime_pad_check   (0 or 1)
12. inverse         u32 num_dims, u32 num_results, num_results × expr
                      (square on the axes space: num_dims == num_results ==
                       axis count; PUSH_DIM allowed, PUSH_SYM not allowed in v0)
```

## Symbol table ordering

Symbol indices are assigned by **first use in encoding order** — the encoder
walks sections 3..8 in the layout order above (within a descriptor: extents,
strides, offset; within an axis: extent, src_stride, dst_stride; within a pad:
lo, hi; then each divisibility entry's expr in order), appending each
previously-unseen symbol name. This makes the byte stream a pure function of
the attribute.

## Worked example

The 1-D identity plan
`#reloc.plan<src = tensor<[8], i32>, dst = tensor<[8], i32>, perm = [0],
axes = [{name = "x", extent = 8, src_stride = 1, dst_stride = 1}],
inverse = affine_map<(d0) -> (d0)>>` encodes as (hex, annotated):

```
52 50 4c 4e                                  magic "RPLN"                            (4 bytes)
00 00 00 00                                  version 0                               (4 bytes)
00 00 00 00                                  symbol table: 0 entries                 (4 bytes)
01 00 00 00                                  src: rank 1                             (4 bytes)
  01 00 00 00 01 08 00 00 00 00 00 00 00     extent[0]: 1 op, PUSH_CONST 8           (13 bytes)
00 00 00 00                                  src: stride_count 0 (row-major)         (4 bytes)
  01 00 00 00 01 00 00 00 00 00 00 00 00     offset: 1 op, PUSH_CONST 0              (13 bytes)
02 20 00 00 00                               elem: kind 2 (int), bitwidth 32         (5 bytes)
01 00 00 00                                  dst: rank 1                             (4 bytes)
  01 00 00 00 01 08 00 00 00 00 00 00 00     extent[0]: 1 op, PUSH_CONST 8           (13 bytes)
00 00 00 00                                  dst: stride_count 0 (row-major)         (4 bytes)
  01 00 00 00 01 00 00 00 00 00 00 00 00     offset: 1 op, PUSH_CONST 0              (13 bytes)
02 20 00 00 00                               elem: kind 2 (int), bitwidth 32         (5 bytes)
01 00 00 00 00 00 00 00                      perm: count 1, [0]                      (8 bytes)
01 00 00 00                                  axes: count 1                           (4 bytes)
  01 00 00 00 78                             name "x" (str: len 1, "x")              (5 bytes)
  01 00 00 00 01 08 00 00 00 00 00 00 00     extent: 1 op, PUSH_CONST 8              (13 bytes)
  01 00 00 00 01 01 00 00 00 00 00 00 00     src_stride: 1 op, PUSH_CONST 1          (13 bytes)
  01 00 00 00 01 01 00 00 00 00 00 00 00     dst_stride: 1 op, PUSH_CONST 1          (13 bytes)
00 00 00 00                                  pad_fill: count 0                       (4 bytes)
00 00 00 00                                  divisibility: count 0                   (4 bytes)
00 00 00 00                                  alignment: count 0                      (4 bytes)
00 00 00 00                                  contiguity: count 0                     (4 bytes)
00 00                                        flags: no_copy 0, runtime_pad_check 0   (2 bytes)
01 00 00 00 01 00 00 00                      inverse: num_dims 1, num_results 1      (8 bytes)
  01 00 00 00 07 00 00 00 00                 result[0]: 1 op, PUSH_DIM 0             (9 bytes)
```

Section totals: magic 4 + version 4 + symbol table 4 + src tensor_desc 39
(4 rank + 13 extent + 4 stride_count + 13 offset + 5 elem type) + dst
tensor_desc 39 + perm 8 + axes 48 (4 count + 1 × (5 name + 13 extent + 13
src_stride + 13 dst_stride)) + pad_fill 4 + divisibility 4 + alignment 4 +
contiguity 4 + flags 2 + inverse 17 (4 num_dims + 4 num_results + 9 result
expr).

Total: 4+4+4+39+39+8+48+4+4+4+4+2+17 = **181 bytes**.

## Versioning

The `version` field is bumped on any layout change; v0 decoders must reject
other versions (decoder-side enforcement lands with P2).

v0 carries no per-section byte lengths, so decoders parse sections in full to
advance; any layout change (including additions) bumps the version, and v0
decoders must reject unknown versions rather than attempt partial reads.

| Version | Content | Encoder | Decoder |
| --- | --- | --- | --- |
| `0` | layout-only `#reloc.plan` (this document above); frozen, byte-identical goldens | `encodePlan` | `decodePlan` (v0 only) |
| `1` | typed `#reloc.typed_plan` (C3, issue [#143](https://github.com/JueonPark/sym/issues/143); below) | `encodeTypedPlan` | `decodeTypedPlan` (v1 only) |

`decodePlan` never accepts v1 and `decodeTypedPlan` never accepts v0: a
runtime built before v1 rejects a v1 blob with `unsupported wire format
version` at byte offset 4, and a v1 consumer asks `peekWireVersion` (or reads
bytes 4..8) before choosing the decoder. Nothing in v0 is reinterpreted: the
layout-only `elementSize` and `totalBytes` keep their meaning, and typed
footprints are separate fields of the typed bound result.

# Reloc Plan Wire Format v1 (typed plans)

Binary encoding of a `#reloc.typed_plan` ([reloc-typed-folding.md](reloc-typed-folding.md)):
the logical source and result descriptors, ONE folded layout plan (the v0
body verbatim, with fused pad fills in the result dtype), the ordered value
stages with their parameters and channel maps, and the original fills with
their entry stages. Same primitives, `expr`, `type`, `tensor_desc` and
`typed_value` as v0; the same design rules (fixed-width little-endian, fixed
section order, no optional sections, counts checked against the remaining
byte budget before any allocation).

## New primitives

```
stage_type   type, u8 signedness             (0 signless, 1 signed, 2 unsigned)
param        u8 kind                         (0 none, 1 inline, 2 binding)
             kind 1: u8 rank (0 or 1), type element, u32 count, count × u64 raw
                     (rank 0 => count 1; raw = the element's bit pattern
                      zero-extended to 64 bits, like typed_value)
             kind 2: str name, u8 rank (0 or 1), rank × expr extents, type element
```

Signedness is semantic: storage stays signless `i8` in the descriptors, and
the quantize output / dequantize input `stage_type` says `signed`. A `param`
of kind `binding` is the stable runtime identity of a parameter: its name,
its declared rank/extents (sym expressions over the plan symbols) and its
element type. No address, device or framework object is ever encoded.

## Expressions in v1

The v0 opcode set is unchanged. A third context, the **channel** context,
allows both `PUSH_SYM` (plan symbols) and `PUSH_DIM` (a coordinate of the
logical **result** descriptor, index `< result rank`). Plan-context and
inverse-context rules are as in v0.

## Plan layout (fixed section order)

```
0. magic            4 bytes ASCII "RPLN"
1. version          u32 = 1
2. symbol table     u32 count, count × str         (first use over sections 3..7)
3. source           tensor_desc                    (logical source; its type is the source dtype)
4. result           tensor_desc                    (logical result; logical rank; its type is the result dtype)
5. layout           the v0 body: v0 sections 3..12 verbatim
                      src/dst types == source/result types; pad_fill values are
                      the FUSED fills in the result dtype
6. stages           u32 count (>= 1), per stage:
                      u8 transform        0 cast, 1 quantize, 2 dequantize
                      u8 policy           0 ieee_rne, 1 exact, 2 symmetric_rne, 3 affine
                      stage_type input
                      stage_type output
                      u32 rank, rank × expr shape   (logical operand shape)
                      param scale
                      param zero_point
                      i64 axis            (-1 = per tensor, else a channel axis of `shape`)
                      u8 has_channel      (0 or 1)
                      [u32 num_dims, expr channel]  (present iff has_channel;
                                                     channel context; num_dims == result rank)
7. fills            u32 count, per entry:
                      u32 dst_axis, u32 stage, typed_value original
```

## Decoder-enforced invariants

Every rule below fails decoding (before any allocation beyond the checked
counts) with the byte offset of the violated item:

- transform/policy pairs and types follow [reloc-typed-semantics.md](reloc-typed-semantics.md):
  cast `f32 (signless) -> f16 (signless)` under `ieee_rne` or `f16 -> f32`
  under `exact`; quantize `f32 -> int 8 (signed)` under `symmetric_rne`;
  dequantize `int 8 (signed) -> f32` under `affine`;
- stage 0 consumes the source type, stage `k+1` consumes what stage `k`
  produces, the last stage produces the result type; the layout's `src`/`dst`
  types equal the source/result types and its `src` rank equals the source
  rank;
- a cast carries no parameters (both `param` kinds `none`, axis `-1`, no
  channel); quantize/dequantize carry a scale (`kind != none`) whose element
  type is `f32`; a zero point is an integer (`inline`: any width ≤ 64,
  `binding`: `int 32`); an absent zero point means the constant 0;
- axis `-1`: both parameters rank 0 and no channel; axis in `[0, rank)`:
  scale rank 1, zero point rank 0 or 1, channel present with
  `num_dims == result rank`; a rank-1 inline parameter whose axis extent is a
  constant stream must have exactly that many values (symbolic extents are
  bind-time guards);
- inline scale values are finite and strictly positive; inline zero points
  lie in `[-128, 127]` and are 0 under `symmetric_rne`, which also rejects a
  zero-point binding;
- a binding name is unique within a stage; a name reused by another stage
  must declare the same rank, element type and extents (otherwise
  "conflicting parameter declaration");
- every fill's `dst_axis` names exactly one layout `pad_fill` entry and
  every layout pad has exactly one fill; `stage <= stage count`; the original
  fill's type equals the type entering that stage (the source type at stage
  0); the layout's fused fill type equals the result type; folding the
  original through the later stages with the C1 reference arithmetic
  (casts; quantize/dequantize only with inline per-tensor parameters — any
  other parameter after the entry point is rejected) reproduces the fused
  fill bit for bit (NaN matches NaN);
- the layout body obeys every v0 rule, and no bytes follow section 7.

A decoded typed plan is a validated *representation*. It does not certify
that any kernel can execute it: binding (`bindTyped`) adds the symbol and
parameter guards and the footprints, and execution capability is R3's.

## Symbol table ordering (v1)

First use in encoding order over sections 3..7: source descriptor, result
descriptor, the layout body (as v0 orders it), then each stage's shape,
scale binding extents, zero-point binding extents and channel expression,
then nothing (fills carry no expressions). Channel maps use `PUSH_SYM` with
these indices; the attribute's own `symbols` list only fixes affine symbol
positions and is not encoded separately.

## Wire Format v2: indexed plans

`#reloc.indexed_plan` describes dense row or matrix selection, optionally
followed by one FP32↔FP16 cast. It is a separate plan kind, not an affine
inverse map: addresses depend on runtime index values. Encoding is
`encodeIndexedPlan`; the standalone decoder is `decodeIndexedPlan`.
The existing v0 and v1 encodings remain frozen.

```
0. magic            4 bytes ASCII "RPLN"
1. version          u32 = 2
2. symbol table     u32 count, count × str
3. source           tensor_desc       (physical input, before selection)
4. indices          tensor_desc       (separate runtime operand)
5. result           tensor_desc
6. axis and mode    u32               (see below)
7. policy           u8                (0 = ieee_rne, 1 = exact)
```

Descriptors and expressions use the primitives above. Symbols appear in
first-use order across source, indices, then result. No bytes follow section 7.
Index values are never serialized in the plan or compiler manifest.

All descriptors have positive rank, elided canonical row-major strides
(`stride_count = 0`) and a single `PUSH_CONST 0` offset. Indices use signless
i32/i64 storage interpreted as signed two's-complement values. Bit 31 of
the axis word selects `take_along_dim` and bit 30 selects `embedding`.
The flags are mutually exclusive. The remaining bits encode the axis.
The valid words are 0, 1, 0x40000000, 0x80000000 and 0x80000001.
Existing plans retain their original bytes. Older readers interpret the
embedding flag as an unsupported axis and reject the plan.

* A vector with word 0 selects rows on axis 0. The result shape is
  `[indices.shape[0], *source.shape[1:]]`.
* A matrix with word 0 or 1 performs `gather`. The result has the exact index
  shape. On the other axis, the index extent cannot exceed the source extent.
* A matrix with bit 31 set performs `take_along_dim` with i64 indices. The
  selected extent comes from the indices. On the other axis the source and
  index extents must agree or one must be 1. The result uses their maximum.
  For a singleton operand, the coordinate on this axis is always zero.
* Word 0x40000000 performs `embedding` on axis 0. A table of shape
  `[rows, width]` and positive-rank i32/i64 IDs produce a dense result of
  shape `[*indices.shape, width]`. The binder checks the product of the
  ID dimensions to count rows and preserves the original ID dimensions
  in the logical result. At ID coordinate `p` and feature coordinate `j`,
  the source element offset is `indices[p] * width + j`. A padding row
  follows the same rule as every other row.

Only `embedding` can change rank. The supported type pairs and policies are
listed below.

| Source → result | Policy |
| --- | --- |
| f32 → f32, f16 → f16, i8 → i8 | exact |
| f32 → f16 | ieee_rne |
| f16 → f32 | exact |

The decoder rejects malformed expressions, invalid symbol references,
nonpositive literal extents, unsupported descriptors/axis/type/policy pairs,
and statically unequal result dimensions. `bindIndexed` evaluates symbolic
extents with checked int64 arithmetic and enforces those shape rules. It
validates the exact symbol set, supplied index dtype/extents/byte count,
and every tensor byte footprint. For row selection, `embedding` and `gather`, each ID
must satisfy `0 <= id < source.shape[axis]`. For `take_along_dim`, the binder
normalizes each signed ID modulo the positive selected source extent. The
bound plan owns a compact snapshot with exactly one entry per physical index.
Order and duplicates are preserved.

For `gather` and `take_along_dim`, look up the ID at output coordinate `(r, c)`,
applying any index singleton expansion first. The source coordinate is
`(id, c)` for axis 0 or `(r, id)` for axis 1. Apply any source singleton
expansion to the non-selected coordinate. The staging scheduler uses the
result element count, while parameter bytes use the physical index count.
A chunk can start inside a logical result row for these two operations.
Vector selection and `embedding` transfer complete rows.

The executor reads directly into destination-type staging and uploads the
result using H2D `cpu_reference` dispatch. A host destination is also
supported for standalone reference execution. Empty selections, strided
physical sources and composed layout/quantization chains are outside v2.

Python consumers choose `load_indexed_plan` when `wire_version(blob) == 2`,
then call `bind_indexed(plan, symbols, (dtype, extents, bytes))` and
`prepare_index_select_program(bound, source_view)` before normal
`prepare_dispatch` / `execute_dispatch`. The physical source view must agree
with the bound shape and element width, and pass the usual storage-span proof.
Older v0/v1 loaders reject v2 instead of interpreting selection as a layout.

## Wire Format v3

Static windows use the standard little-endian `RPLN` header with version
3 and zero symbols. Two u32 counts give the number of inputs and results.
Both are positive. Each input must be used. Each result follows in the
order of the function's return operands.

| Field | Encoding | Meaning |
| --- | --- | --- |
| Input | u32 | Zero-based argument number |
| Base | i64 | Nonnegative displacement in source elements |
| Rank | u32 | Logical result rank, 1 through 64 |
| Shape | rank × i64 | Positive logical extents before canonicalization |
| Length | u32 | Bytes in the following complete nested artifact |
| Plan | length bytes | v0 layout or v1 ordered casts, including its header |

The nested source describes the whole original allocation. All references
to one input must agree on its dense shape and type. The nested layout's
axes describe valid cells. The decoder checks the last read against the
source, including the base, and checks dense disjoint output strides and
the padded byte count against the logical shape. Each result owns its
destination. Other nested versions, trailing data, unresolved parameters,
symbols, changed storage contracts and no-copy plans are unsupported.
The executable host subset is described in [Static window folding](reloc-windows.md).

Manifest schema 4 includes the standard compiler identity, status, wire and
schema versions and SHA-256 digests of the source and plan. It adds
`plan_count`, `inputs` and `results`. Each descriptor has `dtype` and
`shape`. Results also carry `input`, `base` and `typed`. Admission compares
these fields with the decoded program. The plan digest covers result order,
input slots, bases, shapes and every nested artifact.

## Wire Format v4

A host scalar masked fill uses the following little-endian fields, in order.

| Field | Encoding | Meaning |
| --- | --- | --- |
| Header | `RPLN`, u32 4, u32 0 | Version 4, zero symbols |
| Element width and fill | u32, u32 | 16 or 32 and the unsigned IEEE fill bits, zero extended |
| Ranks | u32 R, u32 M | 1 ≤ M ≤ R ≤ 64 |
| Source shape | R × i64 | Positive extents of both source and result |
| Physical mask shape | M × i64 | Positive extents of a dense CPU boolean tensor |
| Mask strides | R × i64 | Byte offsets per unit step along each output axis |

Align the mask to the trailing source axes. Each extent must equal the
source extent or one. Missing and singleton dimensions have stride zero.
Other strides are the product of the trailing physical mask extents.
The decoder checks the exact length, strides, scalar width and signed
64-bit byte footprint. The caller binds one byte per physical predicate
on each invocation. A nonzero byte selects the fill bits. Zero selects
the source element at the same coordinate. There are no tensor contents
or pointers in the artifact.

## Wire Format v5

A static blocking D2H byte conversion has the following little-endian fields.

| Field | Encoding | Meaning |
| --- | --- | --- |
| Header | `RPLN`, u32 5, u32 0 | Version 5, zero symbols |
| Scale | u32 | Integer in [1, 255] |
| Original cut | u32 | Number of GPU stages, 0 through 5 |
| Rank | u32 R | 1 ≤ R ≤ 64 |
| Legal cuts | 6 × u32 | Exactly 0, 1, 2, 3, 4, 5 in order |
| Shape | R × i64 | Positive dense extents shared by all stages |

The version fixes the order to exact FP16 widening to FP32, clamp to
[0, 1], FP32 scaling, round to nearest even and UINT8 conversion. NaN
produces zero. The FP32 footprint must fit a signed 64-bit byte count.
`reloc::decodeD2HPlan` requires exactly 48 + 8R bytes and exposes the fixed
stage sequence through `pyreloc.load_d2h_plan`. The Torch frontend checks
the decoded plan against the submitted recipe, the schema 12 manifest and
the SHA-256 digests of both the MLIR input and the plan. Target capabilities,
budgets, [implementation descriptions](d2h-bytes.md#inspecting-the-alternatives)
and estimates stay outside the wire format.

## Wire Format v6

A direct asynchronous H2D plan requires pinned input, current-stream DMA
and source retention until completion. The version fixes all three
requirements. All fields are little-endian.

| Field | Encoding | Meaning |
| --- | --- | --- |
| Header | `RPLN`, u32 6, u32 0 | Version 6, zero symbols |
| Element | u8 kind, u32 bits | Float 16 or 32, BFloat 16 or Integer 8 |
| Rank | u32 R | 1 ≤ R ≤ 64 |
| Bytes | i64 | Exact positive product of extents and element width in bytes |
| Shape | R × i64 | Positive dense extents shared by input and result |

The decoder requires exactly 29 + 8R bytes and checks the product for
signed 64-bit overflow. A binding must match the static canonical layout
on both ends. Device ordinal, stream, pointers and storage owners are
invocation inputs. The caller allocates the destination on the submission
stream or keeps it alive until completion.
