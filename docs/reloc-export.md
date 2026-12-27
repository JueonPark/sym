# Supported plan export (interface 1)

Build the compiler target `sym-reloc-export`, then invoke a form below.
The typed form uses the artifact contract from [C3 / #143](https://github.com/JueonPark/sym/issues/143).

```sh
# Layout-only chain: wire format v0 plan, manifest schema 1 (R1).
sym-reloc-export recipe.mlir --output plan.bin --manifest manifest.json
# Chain that may contain typed value transforms: wire format v1 typed plan,
# manifest schema 2 (C3, issue #143). Layout-only input is unchanged.
sym-reloc-export recipe.mlir --output plan.bin --manifest manifest.json --typed
# Row selection with optional cast: wire v2, manifest schema 3.
sym-reloc-export recipe.mlir --output plan.bin --manifest manifest.json --indexed --typed
# Static windows over one or more host inputs, wire v3, manifest schema 4
sym-reloc-export recipe.mlir --output plan.bin --manifest manifest.json --windows --typed
# Host scalar masked fill, wire v4, manifest schema 11
sym-reloc-export recipe.mlir --output plan.bin --manifest manifest.json --masked-fill
# Blocking D2H byte conversion, wire v5, manifest schema 12
sym-reloc-export recipe.mlir --output plan.bin --manifest manifest.json --d2h-bytes
# Attribution mode: the raw fold output without plan canonicalization.
sym-reloc-export recipe.mlir --output plan.bin --manifest manifest.json --no-canonicalize
```

`--no-canonicalize` skips the canonicalizer (`canonicalizePlan` /
`canonicalizeTypedPlan`: axis merging, expression re-simplification,
`no_copy` recomputation, stage and fill normalization) after the fold. The
plan describes the same transfer under the same wire format, schema and
manifest fields; only the plan bytes (and their digest) differ, and the
manifest does **not** record the mode, so a consumer that must tell the two
apart keys on the flag itself (the frontend's `CompilerClient(canonicalize=False)`
does, for its artifact cache and identities). It exists to measure the
canonicalizer's contribution ([bench/beat_torch](../bench/beat_torch/README.md#what-the-compiler-contributes))
and is never the default.

This compiler-only executable links MLIR/LLVM and has no Torch dependency.
`libreloc` remains MLIR/LLVM/Torch-free. `plan.bin` is exactly `encodePlan`
wire format v0 for a layout-only chain and exactly `encodeTypedPlan` wire
format v1 for a typed chain, or `encodeIndexedPlan` wire v2 for row selection, documented in
[reloc-plan-format.md](reloc-plan-format.md). The exporter does not bind
symbols or parameters, execute transfers, or replace a frontend callable.

Both output paths must be distinct and absent. Existing files are rejected
without modification (including existing artifacts from an earlier invocation).
New files are exclusively created; failures remove files created by this
invocation. Consumers must wait for exit 0 before reading the pair; publication
is not an atomic two-file transaction. Use a fresh temporary directory per
invocation to avoid stale outputs and concurrent readers.

Exit codes:

- **0:** Both the complete plan and success manifest were written.
- **2:** Valid input is outside the supported compilation subset. Only an
  `unsupported` manifest is written, containing `reason` and explanatory `detail`.
- **1:** Invalid command line, missing/unparseable/invalid MLIR, file I/O error,
  compiler pass/verifier error, or encoding error. Diagnostics go to stderr.
  There is no successful artifact or manifest from this invocation.

## Function binding contract

The Torch emitter attaches `reloc.contract` to the relocation function.
Its ordered `#reloc.tensor_desc` lists correspond one-to-one to the function
arguments and results. The verifier checks arity, shape and element type
against the signature. A missing stride list denotes canonical row-major
storage. Offsets default to zero. Both use elements as their unit.

Layout-only integer payloads use `i32` and `i64`. For byte storage the
function attribute `reloc.storage_dtype = "uint8"` or
`reloc.storage_dtype = "bool"` requires one `i8` input and one `i8` result.
The v0 wire plan describes physical storage. The logical type appears in
both manifest descriptors and in the hashed MLIR. In particular, byte
storage for a boolean payload differs from the `i1` predicate used by
`reloc.masked_fill`. The exporter accepts only transposes and reshapes for
these four storage types. Other transforms are rejected with
`storage_transform_unsupported`. An identity uses the identity permutation.

A second argument marked `{reloc.shape_input}` supplies sizes only. For
example, a pad can compute `target - w` from a source dimension `w` and
`%sizes: !sym.tensor<["target"], i64> {reloc.shape_input}`. Its contract
must declare the matching descriptor. The argument has no SSA uses and
requires no storage or transfer. Its dimensions must be distinct symbols
that occur in the plan and are independent of the source dimensions.

For these functions the manifest also carries `size_inputs` in descriptor
order. The frontend binds these positive dimensions from the graph's scalar
size reads on each call. Wire symbol order is still given by `symbols`.
`reloc.pad` keeps the signed width expressions in the plan. A negative width
returns to the original Torch region before any output allocation or launch.

```mlir
func.func private @example(!sym.tensor<[N, 4], f32>, !sym.tensor<[K], i64>)
    -> (!sym.tensor<[K], i64>, !sym.tensor<[4, N], f32>) attributes {
  reloc.contract = #reloc.contract<
    inputs = [#reloc.tensor_desc<[N, 4], f32, strides = [K, 1], offset = 2>,
              #reloc.tensor_desc<[K], i64>],
    outputs = [#reloc.tensor_desc<[K], i64>, #reloc.tensor_desc<[4, N], f32>],
    guards = [#reloc.guard<le, 4, K>, #reloc.guard<eq, N mod 2, 0>]>}
```

In this declaration, the leading extents of the two arguments bind `N` and
`K`. The first input starts two elements into its allocation. Its row stride
is the length of the second input. The guards require at least four elements
per row and an even row count. Any direct input occurrence of a repeated
symbol must give the same value. Symbols appearing only in derived expressions,
output shapes, strides, offsets or guards are invalid. Guards are conjunctive
integer comparisons (`eq`, `le`, `lt`). Floor division and modulo require a
positive constant divisor.

In Python, construct a `BindingContract` from `TensorSpec` and `ShapeGuard`
values. Pass the concrete input specs and full allocation capacities in bytes
to `bind_contract(contract, inputs, storage_bytes)`. For positive extents and
nonnegative strides the exclusive storage bound in elements is
`offset + 1 + sum((extent - 1) * stride)`. The binder checks signed 64-bit
arithmetic, including the logical byte count for zero-stride reads. It
returns concrete result layouts and required capacities for **separate,
fresh allocations**. For writes, after ignoring singleton axes and sorting
by increasing stride, each stride must cover the span of the previous axes.
An unproved layout fails binding. Rebind on every change of layout or storage
capacity.

The example describes an IR signature. The existing v0/v1/v2 exporter still
accepts only the chains below. Explicit strides, nonzero offsets or extra
guards preserve the original chain with `reloc.fallback_reason =
"binding_contract"` and cause export to return status 2 with no plan bytes.
Dense recipes retain the existing wire formats. Portable artifacts written
before the new function attribute remain readable.

## Static window regions

With `--windows`, one or more static window chains may share block arguments.
Return order determines result order. Each result requires a distinct chain
and an independent output buffer. See [window execution](reloc-windows.md)
for the supported operations, capabilities and API, and the
[wire v3 specification](reloc-plan-format.md#wire-format-v3) for framing.

## Supported chains without `--windows`

The input module must contain exactly one defined, single-block `func.func`
with one `!sym.tensor` source and one `!sym.tensor` result. Indexed chains take
a second argument for the index vector as described below. The body must be one
connected chain of `reloc.transpose`, `reloc.reshape`, and/or `reloc.pad`, plus,
under `--typed`, `reloc.cast`, `reloc.quantize` and/or `reloc.dequantize`, and
`func.return` must consume the final chain result. Every value has exactly its
next chain/return use. An identity recipe can use an identity transpose; an empty
chain is unsupported. No unrelated operations, branches, extra functions,
pre-folded `reloc.plan_result` / `reloc.typed_plan_result`, fallback markers, or
escaping intermediates are accepted. Tensor ranks must be positive, static
extents positive, and element types one of `f32`, `f16`, and signless `i8`,
unchanged throughout the chain except at a typed value transform, whose result
type is the transform's output type (C1 rules; the verifier rejects illegal
pairs). Stage parameters are `f32`/`f16`/`i8` scales and `i32` (or `i8`) zero
points. The current symbolic tensor parser rejects textual rank-zero types as
malformed input (exit 1); the exporter additionally checks rank before invoking
the fold. Symbolic extents and runtime parameters are guarded by the
frontend/runtime at binding time.

The tool runs the real `reloc-fold` pass, verifies its output, and requires one
complete `reloc.plan_result` (layout-only) or `reloc.typed_plan_result`
(typed, `--typed` only) with no fallback or residual chain operations.
A transfer-function bail rejects the entire recipe. For example,
transpose-then-noncontiguous-merge, pad-then-split, conflicting pad fills and
the typed bails of [reloc-typed-folding.md §3](reloc-typed-folding.md#3-rejection-boundaries)
(a pad crossing a per-channel or runtime-scaled quantize) produce
`fold_unsupported`, never a partial plan. Test passes and diagnostic scraping
are not part of this interface.

Reason codes are `invalid_function_count`, `unsupported_signature`,
`unsupported_operation`, `prefolded_input`, `unsupported_descriptor`,
`unsupported_dtype`, `unsupported_expression`, `disconnected_chain`,
`empty_chain`, `fold_unsupported`, and `typed_unsupported`. Consumers should
retain unknown future reason codes as fallback reasons. Syntactically or
verifier-invalid input is an error (exit 1), even if its intended operation
would be unsupported.

`typed_unsupported` marks a verifier-valid chain that contains a typed value
transform (`reloc.cast`, `reloc.quantize`, `reloc.dequantize`) submitted
**without** `--typed`: the layout-only interface (schema 1, wire format v0)
never encodes a value transform, so an R1 consumer that does not know the flag
keeps receiving exactly the manifests it always did. Their semantics are
defined in [reloc-typed-semantics.md](reloc-typed-semantics.md) (C1, issue
[#141](https://github.com/JueonPark/sym/issues/141)), their folded representation `#reloc.typed_plan` in
[reloc-typed-folding.md](reloc-typed-folding.md) (C2, issue [#142](https://github.com/JueonPark/sym/issues/142)), and the
artifact in the schema 2 section below (C3, issue [#143](https://github.com/JueonPark/sym/issues/143)). Under `--typed`,
`unsupported_expression` additionally covers parameter binding extents and
channel maps outside the manifest vocabularies.

## Manifest schema 1

All manifests contain `schema_version: 1`, `wire_version: 0`, `status`, and
`compiler`, whose fields are `name: "sym-reloc-export"`, `interface_version: 1`,
`llvm_version`, and `build_identity` (configured source revision/build type).
Successful manifests additionally contain:

- `plan_count: 1`.
- `symbols`: names in exactly the encoded wire symbol-table order, supplied by
  the encoder itself. Bind positional symbol values using this order.
- `logical_source` and `logical_destination`: original function descriptors,
  each with `shape`, dense row-major `strides`, zero `offset`, and `dtype`
  (`float32`, `float16`, `bfloat16`, `int8`, `int32`, `int64`, `uint8` or `bool`).
  They retain logical rank even if the
  encoded plan coalesces contiguous axes.
- `constraints: {"divisibility": [{"expr": Expr, "divisor": integer}, ...]}`:
  all compiler divisibility constraints in emission order.
- `plan_sha256`: lowercase hex SHA-256 of the exact plan bytes.
- `input_sha256`: lowercase hex SHA-256 of the exact input MLIR bytes.

`Expr` uses tagged JSON arrays:

```text
["const", signed_i64]
["symbol", name]
["add", Expr, Expr]
["mul", Expr, Expr]
["floordiv", Expr, positive_signed_i64]
["mod", Expr, positive_signed_i64]
```

Subtraction is represented by addition and multiplication by `-1`. Dense
strides are suffix products of logical extents; their expression trees can
retain products of constants. Compiler simplification may reassociate or
simplify equivalent expressions. A bridge must compare expression semantics
structurally/algebraically within this vocabulary, not parse printed strings.

The frontend must validate **both digests** against its submitted input and
loaded bytes, as well as versions, logical descriptors, symbols and constraints.
Identical shapes cannot associate an artifact with a recipe: square transpose
and identity have identical logical descriptors but different input digests.
Whitespace changes also change the input digest. Metadata is deterministic
across separate invocations of the same compiler build and identical input:
no timestamps, file paths, or random identifiers occur in success manifests.

The manifest is not a portable frontend Recipe. Transfer direction, original
callable and provenance remain frontend data. Pad scalar values live in the
v0 plan with their exact scalar bits; consumers must not reconstruct them by
round-tripping decimal text from diagnostics.

## Manifest schema 2 (typed plans, `--typed`)

A successful typed export publishes `schema_version: 2`, `wire_version: 1`,
the same `status`, `compiler`, `plan_count`, `symbols`, `logical_source`,
`logical_destination`, `constraints`, `plan_sha256` and `input_sha256` fields
as schema 1 (the two logical descriptors now carry the chain's source and
result dtypes, which differ), plus three sections describing the typed plan:

- `stages`: the value stages in program order, each an object with
  `transform` (`"cast"`, `"quantize"`, `"dequantize"`), `policy` (`"ieee_rne"`,
  `"exact"`, `"symmetric_rne"`, `"affine"`), `input_dtype`, `output_dtype`,
  `shape` (the stage operand's logical shape, `Expr` list; the shape `axis`
  refers to), `scale` and `zero_point` (`Param` or `null`), `axis` (`-1` per
  tensor) and `channel` (`null` per tensor, otherwise
  `{"dims": result_rank, "expr": ChannelExpr}`).
- `fills`: the original pad fills, each `{"dst_axis", "stage", "dtype",
  "bits"}`, where `stage` is the boundary the pad entered at (0 = before the
  first stage) and `bits` the exact bit pattern of the original value.
- `parameters`: the runtime parameter declarations in first-declaration
  order, one per name, each `{"name", "dtype", "extents": [Expr, ...]}`. Every
  one must be supplied by name to `pyreloc.bind_typed`.

`Param` is either an inline constant or a binding:

```text
{"kind": "inline",  "dtype": D, "shape": [] | [channels], "bits": [hex, ...]}
{"kind": "binding", "name": name, "dtype": D, "extents": [Expr, ...]}
```

`D` is `"float32"`, `"float16"`, `"int8"` or `"int32"`. Every scalar (`bits`
of parameters and fills) is a **lowercase hex string of the exact bit
pattern** (two's complement for integers), never decimal text; the wire blob
carries the same bits.

`ChannelExpr` is a vocabulary of its own: channel maps are affine over the
logical **result** coordinates and the plan symbols, and their divisors may be
symbolic:

```text
["const", signed_i64]
["dim", index]            # 0 <= index < dims (logical result rank)
["symbol", name]          # a name from `symbols`
["add", ChannelExpr, ChannelExpr]
["mul", ChannelExpr, ChannelExpr]
["floordiv", ChannelExpr, ChannelExpr]
["mod", ChannelExpr, ChannelExpr]
```

A bridge validates the channel expression structurally (tags, dimension
range, symbol membership); evaluating it is the runtime's job. The frontend
admission for schema 2 checks, on top of schema 1's checks: the stage
sequence against the recipe's value transforms (transform, policy, dtypes,
operand shape, axis, parameters), the fills against the recipe's pads (count,
dtype and bits), the parameter declarations against the recipe's bindings,
and each of those against the plan the runtime decoded with
`pyreloc.load_typed_plan`. It never routes a typed plan through the v0
decoder, nor a v0 plan through the typed one.

Unsupported manifests always use `schema_version: 1` / `wire_version: 0`,
whichever flag produced them: they describe no plan, and every consumer of
either interface reads them.

## Compatibility matrix

| Input chain | Flag | Exit | Plan | Manifest |
|---|---|---|---|---|
| layout-only, foldable | none | 0 | wire v0 | schema 1 |
| layout-only, foldable | `--typed` | 0 | wire v0, **byte-identical** to the row above | schema 1, identical |
| contains a value transform | none | 2 | none | schema 1, `typed_unsupported` |
| contains a value transform, foldable | `--typed` | 0 | wire v1 | schema 2 |
| typed fold bail | `--typed` | 2 | none | schema 1, `fold_unsupported` |
| pre-folded `plan_result` / `typed_plan_result` | either | 2 | none | schema 1, `prefolded_input` |
| verifier-invalid | either | 1 | none | none |

Consumers: a runtime built before C3 (`libreloc 0.1`) rejects every wire v1
blob at byte offset 4 with `unsupported wire format version` and knows no
schema 2 (this was measured against the pre-change `pyreloc` before the
runtime was rebuilt); a C3 runtime decodes v0 with `load_plan` and v1 with
`load_typed_plan`, and `wire_version(bytes)` tells them apart. A frontend
compiled recipe is portable as `format_version` 1 (layout-only) or 2 (typed);
a C3 frontend loads both, an older frontend rejects format 2 by version.

## Indexed export (`--indexed`, schema 3 / wire v2)

`--indexed` accepts a two-argument function starting with an indexed operation
over `!sym.tensor` operands. Each preserves the source dtype.

* `reloc.index_select %source, %indices axis 0` uses a rank-one i32/i64
  index operand and produces `[indices.shape[0], *source.shape[1:]]`.
* `reloc.gather %source, %indices axis 1` uses an i32/i64 matrix and a
  matrix source. Axis 0 is also supported. The result shape equals the
  index shape and the non-selected extent must fit the source.
* `reloc.take_along_dim %source, %indices axis 1` requires i64 matrix indices
  and a matrix source. Axis 0 is also supported. The verifier proves equality
  or singleton expansion on the other axis and checks the resulting shape.
  Binding wraps IDs modulo the selected source extent.
* `reloc.embedding %table, %ids axis 0` accepts a matrix table and positive-rank
  i32/i64 IDs. The result preserves all ID dimensions and appends the physical
  row width. The plan retains both the original table and ID descriptors.

One following `reloc.cast` is allowed with `--typed` for f32→f16 `ieee_rne`
or f16→f32 `exact`.
Identity f32/f16/i8 selection needs only `--indexed`.

The fold pass produces `reloc.indexed_plan_result` with both SSA operands
and a verified `#reloc.indexed_plan` attribute. Unsupported compositions
retain the whole original chain. Export rejects escaped intermediates,
extra operands, pre-folded input, and partial folds. Omitting `--indexed`
for the two-input signature yields `indexed_unsupported`; omitting `--typed`
for a cast yields `typed_unsupported`.

Successful manifests have `schema_version: 3`, `wire_version: 2` and the usual
compiler identity, plan count, symbols, digests, logical descriptors and
constraints. `logical_source` describes the **physical** source. Exactly one
selection object appears under `index_select`, `gather`, `take_along_dim` or
`embedding`. Only `take_along_dim` requires `int64` indices.
It contains the selected `axis`, `policy` (`exact` or `ieee_rne`) and
`indices`, a descriptor with `shape`, dense `strides`, zero `offset` and
`dtype: "int32" | "int64"`. Constraints contain an empty `divisibility` array;
native binding enforces the result shape and the selected index semantics.
There are no `stages`, `fills` or `parameters` fields in this manifest.

`CompiledRecipe` persists indexed recipes as portable `format_version: 3`.
Admission compares the selection kind, axis, source, indices, result and
policy against both the recipe and decoded wire bytes, including on reload.
Symbols bind from the physical source or index operand according to their recorded provenance.
The index values remain an input to each execution. Adding
`--indexed` to existing one-input layout/typed programs leaves their v0/v1
bytes and manifests unchanged.

## Host masked fill

`--masked-fill` accepts a function with exactly two arguments, a dense
floating-point source and a boolean mask, returning their sole
`reloc.masked_fill` result. The exporter runs the fold and verifies
`reloc.masked_fill_plan` before writing [wire v4](reloc-plan-format.md#wire-format-v4).
Manifest schema 11 carries the standard versions, status, compiler identity,
input and plan SHA-256 digests, `plan_count` (one), `shape`, `dtype`,
`mask_shape`, `mask_dtype` (`bool`), `mask_device` (`cpu`), `mask_strides`
and `fill_bits`. The Torch frontend checks these against the import and
decoded plan before caching it.

## Blocking byte downloads

`--d2h-bytes` requires one unbranched original chain and a single result.
The exporter runs `reloc-fold` and checks the resulting `reloc.d2h_plan`
before emitting [wire v5](reloc-plan-format.md#wire-format-v5). Manifest
schema 12 records the shape, ordered stages, integer scale, original cut,
all six legal cuts and both SHA-256 digests. The [Torch backend](d2h-bytes.md)
checks the decoded fields against the request before applying local budgets.

## Nonblocking pinned H2D

`--async-h2d` accepts a single `reloc.async_h2d` from a function argument
to the returned result. The exporter verifies the folded
`reloc.async_h2d_plan` before encoding [wire v6](reloc-plan-format.md#wire-format-v6).
Manifest schema 13 carries the static shape, dtype, exact byte count,
`pinned`, `current_stream`, `retain_until_complete` and both SHA-256
digests. All three flags must be true. The Torch backend checks the
manifest and decoded plan against the captured recipe and rechecks live
storage and pinning at submission.
