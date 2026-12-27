// RelocOps.td - Operation definitions for the Reloc dialect
#ifndef RELOC_OPS_TD
#define RELOC_OPS_TD

include "RelocDialect.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Reloc Operations
//===----------------------------------------------------------------------===//

class Reloc_Op<string mnemonic, list<Trait> traits = []> :
    Op<Reloc_Dialect, mnemonic, traits>;

// sym's symbolic tensor type, referenced across dialects via a predicate so
// no sym TableGen files need to be included here.
def Reloc_SymTensor : Type<
    CPred<"::mlir::isa<::mlir::sym::SymbolicTensorType>($_self)">,
    "sym symbolic tensor", "::mlir::sym::SymbolicTensorType">;

def Reloc_TransposeOp : Reloc_Op<"transpose", [Pure]> {
  let summary = "Permute the axes of a symbolic tensor";
  let description = [{
    Result dimension k equals operand dimension perm[k] — the same direction
    as #reloc.plan's perm (destination axis k <- source axis perm[k]).

    Example:
    ```mlir
    %0 = reloc.transpose %t perm [1, 0]
        : !sym.tensor<[64, 32], f32> -> !sym.tensor<[32, 64], f32>
    ```
  }];

  let arguments = (ins Reloc_SymTensor:$input, DenseI64ArrayAttr:$perm);
  let results = (outs Reloc_SymTensor:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::llvm::ArrayRef<int64_t>":$perm)>
  ];

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

// A blocking D2H boundary has no effect on logical values. It is movable
// only across the checked byte-conversion sequence in RelocFold.
class Reloc_UnaryStage<string mnemonic> : Reloc_Op<mnemonic, [Pure]> {
  let arguments = (ins Reloc_SymTensor:$input);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = [{
    $input attr-dict `:` qualified(type($input)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}
def Reloc_AsyncH2DOp : Reloc_UnaryStage<"async_h2d">;
def Reloc_AsyncH2DPlanOp : Reloc_Op<"async_h2d_plan", [Pure]> {
  let summary = "Direct pinned upload ordered after producers on the caller stream";
  let arguments = (ins Reloc_SymTensor:$input, I64Attr:$bytes);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = [{
    $input `pinned` `current_stream` `retain_until_complete` `bytes` $bytes
    attr-dict `:` qualified(type($input)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Reloc_D2HOp : Reloc_UnaryStage<"d2h">;
def Reloc_ClampUnitOp : Reloc_UnaryStage<"clamp_unit">;
def Reloc_RoundEvenOp : Reloc_UnaryStage<"round_even">;
def Reloc_ToUInt8Op : Reloc_UnaryStage<"to_uint8">;
def Reloc_ScaleOp : Reloc_UnaryStage<"scale"> {
  let arguments = (ins Reloc_SymTensor:$input, I64Attr:$factor);
  let assemblyFormat = [{
    $input `by` $factor attr-dict `:` qualified(type($input)) `->` qualified(type($result))
  }];
}

def Reloc_D2HPlanOp : Reloc_Op<"d2h_plan", [Pure]> {
  let summary = "Ordered FP32 byte conversion with legal blocking transfer cuts";
  let arguments = (ins Reloc_SymTensor:$input, I64Attr:$factor, I64Attr:$original,
                       DenseI64ArrayAttr:$cuts);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = [{
    $input `widen_f32` `clamp_unit` `scale` $factor `round_even` `to_uint8`
    `original` $original `cuts` $cuts attr-dict `:` qualified(type($input)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Reloc_MaskedFillOp : Reloc_Op<"masked_fill", [Pure]> {
  let summary = "Select a scalar bit pattern at true positions of a boolean mask";
  let arguments = (ins Reloc_SymTensor:$input, Reloc_SymTensor:$mask, I64Attr:$bits);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = [{
    $input `,` $mask `bits` $bits attr-dict `:` qualified(type($input)) `,` qualified(type($mask)) `->` qualified(type($result))
  }];
  let extraClassDeclaration = [{
    ::mlir::LogicalResult computeReads(::llvm::SmallVectorImpl<int64_t> &reads);
  }];
  let hasVerifier = 1;
}

def Reloc_MaskedFillPlanOp : Reloc_Op<"masked_fill_plan", [Pure]> {
  let summary = "Dense H2D staging with a host predicate and verified mask strides";
  let arguments = (ins Reloc_SymTensor:$input, Reloc_SymTensor:$mask,
                       DenseI64ArrayAttr:$reads, I64Attr:$bits);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = [{
    $input `,` $mask `host_mask` $reads `bits` $bits attr-dict `:` qualified(type($input)) `,` qualified(type($mask)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Reloc_BroadcastOp : Reloc_Op<"broadcast", [Pure]> {
  let summary = "Materialize a trailing-axis broadcast across a transfer";
  let arguments = (ins Reloc_SymTensor:$input);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = [{
    $input attr-dict `:` qualified(type($input)) `->` qualified(type($result))
  }];
  let extraClassDeclaration = [{
    ::mlir::LogicalResult computeStrides(::llvm::SmallVectorImpl<int64_t> &reads,
                                        ::llvm::SmallVectorImpl<int64_t> &writes);
  }];
  let hasVerifier = 1;
}

def Reloc_RepeatOp : Reloc_Op<"repeat", [Pure]> {
  let summary = "Tile a compact input into fresh dense storage across a transfer";
  let arguments = (ins Reloc_SymTensor:$input, DenseI64ArrayAttr:$factors);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = [{
    $input `factors` $factors attr-dict `:` qualified(type($input)) `->` qualified(type($result))
  }];
  let extraClassDeclaration = [{
    ::mlir::LogicalResult computeTiles(::llvm::SmallVectorImpl<int64_t> &tiles,
                                      ::llvm::SmallVectorImpl<int64_t> &reads,
                                      ::llvm::SmallVectorImpl<int64_t> &writes);
  }];
  let hasVerifier = 1;
}

def Reloc_RepeatInterleaveOp : Reloc_Op<"repeat_interleave", [Pure]> {
  let summary = "Repeat each coordinate consecutively in a fresh dense result";
  let description = [{
    A positive count splits the selected result coordinate into a source
    coordinate and a copy index. Omit the axis to flatten in row-major order.
  }];
  let arguments = (ins Reloc_SymTensor:$input, I64Attr:$count, OptionalAttr<I64Attr>:$axis);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = [{
    $input `count` $count (`axis` $axis^)? attr-dict `:` qualified(type($input)) `->` qualified(type($result))
  }];
  let extraClassDeclaration = [{
    ::mlir::LogicalResult computeTiles(::llvm::SmallVectorImpl<int64_t> &tiles,
                                      ::llvm::SmallVectorImpl<int64_t> &reads,
                                      ::llvm::SmallVectorImpl<int64_t> &writes);
  }];
  let hasVerifier = 1;
}

def Reloc_BroadcastCopyOp : Reloc_Op<"broadcast_copy", [Pure]> {
  let summary = "Read a compact backing with repetitions into fresh dense storage";
  let description = [{
    Periodic tiles split a repeated dimension into [factor, source extent].
    Interleave instead uses [source extent, count]. In both cases the copy
    index has zero read stride.
    The dense writes collapse to the result shape without a second copy.
  }];
  let arguments = (ins Reloc_SymTensor:$input, OptionalAttr<I64Attr>:$interleave,
                       OptionalAttr<I64Attr>:$axis, OptionalAttr<DenseI64ArrayAttr>:$tiles,
                       DenseI64ArrayAttr:$reads, DenseI64ArrayAttr:$writes);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = [{
    $input (`interleave` $interleave^ (`axis` $axis^)?)? (`tiles` $tiles^)? `reads` $reads `writes` $writes attr-dict `:` qualified(type($input)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Reloc_UnbindOp : Reloc_Op<"unbind", [Pure]> {
  let summary = "Transfer one dense backing and project its permuted views";
  let description = [{
    Order maps logical axes to backing axes. Result i fixes logical axis
    axis at coordinate i and drops that dimension. All results alias the
    same fresh backing, including when the remaining axes are permuted.
  }];
  let arguments = (ins Reloc_SymTensor:$input, DenseI64ArrayAttr:$order, I64Attr:$axis);
  let results = (outs Variadic<Reloc_SymTensor>:$outputs);
  let assemblyFormat = [{
    $input `order` $order `axis` $axis attr-dict `:` functional-type(operands, results)
  }];
  let extraClassDeclaration = [{
    ::mlir::LogicalResult computeViews(::llvm::SmallVectorImpl<int64_t> &strides,
                                      ::llvm::SmallVectorImpl<int64_t> &offsets);
  }];
  let hasVerifier = 1;
}

def Reloc_UnbindViewsOp : Reloc_Op<"unbind_views", [Pure]> {
  let summary = "Ordered aliases of one transferred backing, in element units";
  let arguments = (ins Reloc_SymTensor:$input, DenseI64ArrayAttr:$order, I64Attr:$axis,
                       DenseI64ArrayAttr:$strides, DenseI64ArrayAttr:$offsets);
  let results = (outs Variadic<Reloc_SymTensor>:$outputs);
  let assemblyFormat = [{
    $input `order` $order `axis` $axis `strides` $strides `offsets` $offsets
    attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def Reloc_SplitOp : Reloc_Op<"split", [Pure]> {
  let summary = "Project ordered transfer results from a static partition";
  let description = [{
    Sizes describe the complete partition, including unused empty pieces.
    Each index in pieces requests one nonempty result. Repeated indices
    describe separate copies of the same source interval.
  }];
  let arguments = (ins Reloc_SymTensor:$input, I64Attr:$axis,
                       DenseI64ArrayAttr:$sizes, DenseI64ArrayAttr:$pieces);
  let results = (outs Variadic<Reloc_SymTensor>:$outputs);
  let assemblyFormat = [{
    $input `axis` $axis `sizes` $sizes `pieces` $pieces attr-dict
    `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def Reloc_WindowOp : Reloc_Op<"window", [Pure]> {
  let summary = "Read count elements along an axis at start + index * step";
  let description = [{
    A normalized, rank-preserving view. The caller must resolve clipping
    and negative indices before constructing it. The step and count must be
    positive. Folding requires a proof that every selected index is in range.
  }];
  let arguments = (ins Reloc_SymTensor:$input, I64Attr:$axis,
                       I64Attr:$start, I64Attr:$count, I64Attr:$step);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = [{
    $input `axis` $axis `start` $start `count` $count `step` $step
    attr-dict `:` qualified(type($input)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Reloc_WindowPlanResultOp : Reloc_Op<"window_plan_result", [Pure]> {
  let summary = "A folded address map relative to a full source allocation";
  let description = [{
    The plan's source describes the full input. Base is an element displacement
    from that input's origin to the first valid read, independent of padding.
    For each valid output coordinate, subtract the leading pad widths, then
    take the dot product with the source strides and add base. Coordinates
    in pad regions use the staged fill and never dereference the input.
  }];
  let arguments = (ins Reloc_SymTensor:$input, I64Attr:$base, AnyAttr:$plan);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = [{
    $input `base` $base `plan` `(` $plan `)` attr-dict `:`
    qualified(type($input)) `->` qualified(type($result))
  }];
  let hasVerifier = 1;
}

def Reloc_CopyRegionsOp : Reloc_Op<"copy_regions", [Pure]> {
  let summary = "Update disjoint rectangles of the first tensor in source order";
  let description = [{
    The first operand supplies all untouched cells. Each following input
    supplies one dense rectangle across its leading planes, starting at
    (plane, row, column) in the flattened destination. This SSA operation
    models the value after the writes. Reusing the initial storage requires
    the caller to prove freshness and no intervening observers.
  }];
  let arguments = (ins Variadic<Reloc_SymTensor>:$inputs, DenseI64ArrayAttr:$origins);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = [{
    $inputs `origins` $origins attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    ::mlir::LogicalResult getByteOffsets(::llvm::SmallVectorImpl<int64_t> &offsets);
  }];
}

def Reloc_CopyPlanOp : Reloc_Op<"copy_plan", [Pure]> {
  let summary = "Verified rectangular copies into a dense initial tensor";
  let arguments = (ins Variadic<Reloc_SymTensor>:$inputs, DenseI64ArrayAttr:$origins,
                       DenseI64ArrayAttr:$offsets);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = [{
    $inputs `origins` $origins `offsets` $offsets attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def Reloc_ConcatOp : Reloc_Op<"concat", [Pure]> {
  let summary = "Concatenate ordered dense tensors along a normalized axis";
  let arguments = (ins Variadic<Reloc_SymTensor>:$inputs, I64Attr:$axis);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = [{
    $inputs `axis` $axis attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    ::mlir::LogicalResult getRowOffsets(::llvm::SmallVectorImpl<int64_t> &offsets);
  }];
}

def Reloc_ConcatPlanOp : Reloc_Op<"concat_plan", [Pure]> {
  let summary = "Place each source in a disjoint interval of every output row";
  let description = [{
    Flatten dimensions before axis into rows. The remaining dimensions make
    a contiguous row. Offsets are byte prefixes within a row in input order.
  }];
  let arguments = (ins Variadic<Reloc_SymTensor>:$inputs, I64Attr:$axis,
                       DenseI64ArrayAttr:$offsets);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = [{
    $inputs `axis` $axis `offsets` $offsets attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def Reloc_StackOp : Reloc_Op<"stack", [Pure]> {
  let summary = "Stack equal static tensors into a fresh leading batch axis";
  let arguments = (ins Variadic<Reloc_SymTensor>:$inputs, I64Attr:$axis);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = [{
    $inputs `axis` $axis attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def Reloc_StackPlanOp : Reloc_Op<"stack_plan", [Pure]> {
  let summary = "Place ordered window results at disjoint byte offsets in one batch";
  let description = [{
    Window plans describe writes relative to the start of their slots.
    The offsets partition the fresh dense result in operand order. No
    intermediate tensor allocation or additional stack copy is implied.
  }];
  let arguments = (ins Variadic<Reloc_SymTensor>:$inputs, DenseI64ArrayAttr:$offsets);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = [{
    $inputs `offsets` $offsets attr-dict `:` functional-type(operands, results)
  }];
  let hasVerifier = 1;
}

def Reloc_GatherOp : Reloc_Op<"gather", [Pure]> {
  let summary = "Gather one scalar per matrix index along a selected axis";
  let description = [{
    The result has exactly the index shape. The unselected coordinate is
    preserved and must fit the source. Index values are checked at binding.
  }];
  let arguments = (ins Reloc_SymTensor:$input, Reloc_SymTensor:$indices,
                       I64Attr:$axis);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = "$input `,` $indices `axis` $axis attr-dict `:` qualified(type($input)) `,` qualified(type($indices)) `->` qualified(type($result))";
  let hasVerifier = 1;
}

def Reloc_TakeAlongDimOp : Reloc_Op<"take_along_dim", [Pure]> {
  let summary = "Select matrix elements with singleton broadcasting and wrapped IDs";
  let description = [{
    The selected extent comes from the indices. On the other axis the
    extents must agree or one must be one. Each signed i64 index is reduced
    modulo the selected source extent before use.
  }];
  let arguments = (ins Reloc_SymTensor:$input, Reloc_SymTensor:$indices,
                       I64Attr:$axis);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = "$input `,` $indices `axis` $axis attr-dict `:` qualified(type($input)) `,` qualified(type($indices)) `->` qualified(type($result))";
  let hasVerifier = 1;
}

def Reloc_EmbeddingOp : Reloc_Op<"embedding", [Pure]> {
  let summary = "Read a table row for each coordinate of a tensor of IDs";
  let description = [{
    The result shape is the ID shape followed by the width of the matrix
    table. Every ID selects a complete current row, including padding rows.
    Only read-only inference lookups on axis 0 are represented.
  }];
  let arguments = (ins Reloc_SymTensor:$input, Reloc_SymTensor:$indices,
                       I64Attr:$axis);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = "$input `,` $indices `axis` $axis attr-dict `:` qualified(type($input)) `,` qualified(type($indices)) `->` qualified(type($result))";
  let hasVerifier = 1;
}

def Reloc_IndexSelectOp : Reloc_Op<"index_select", [Pure]> {
  let summary = "Select rows using a runtime signed integer index tensor";
  let description = [{
    Dimension-0 selection: result row i is input row indices[i]. Indices are
    rank-one i32/i64 values, checked against the source row count at binding.
    Order and repetitions are preserved. Empty tensors are not supported.
    The source and result element types agree; a following reloc.cast may
    fold into the same indexed plan. Other axes are currently unsupported.
  }];
  let arguments = (ins Reloc_SymTensor:$input, Reloc_SymTensor:$indices,
                       I64Attr:$axis);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = "$input `,` $indices `axis` $axis attr-dict `:` qualified(type($input)) `,` qualified(type($indices)) `->` qualified(type($result))";
  let hasVerifier = 1;
}

def Reloc_IndexedPlanAttrParam : Attr<
    CPred<"::mlir::isa<::mlir::reloc::IndexedPlanAttr>($_self)">,
    "reloc indexed plan"> {
  let storageType = [{ ::mlir::reloc::IndexedPlanAttr }];
  let returnType = [{ ::mlir::reloc::IndexedPlanAttr }];
  let convertFromStorage = "$_self";
}

def Reloc_IndexedPlanResultOp : Reloc_Op<"indexed_plan_result", [Pure]> {
  let summary = "Apply a folded indexed plan to its source and indices";
  let arguments = (ins Reloc_SymTensor:$input, Reloc_SymTensor:$indices,
                       Reloc_IndexedPlanAttrParam:$plan);
  let results = (outs Reloc_SymTensor:$result);
  let assemblyFormat = "$input `,` $indices `plan` `(` qualified($plan) `)` attr-dict `:` qualified(type($input)) `,` qualified(type($indices)) `->` qualified(type($result))";
  let hasVerifier = 1;
}

def Reloc_ReshapeOp : Reloc_Op<"reshape", [Pure]> {
  let summary = "Reinterpret a symbolic tensor's shape (row-major)";
  let description = [{
    Row-major reinterpretation of the operand into target_shape, whose
    entries are sym expression attributes and must equal the result
    dimensions. The element count is preserved; the verifier rejects only
    provably-changed counts (symbolically undecidable counts pass — the
    folding pass emits the constraint).

    Example:
    ```mlir
    %0 = reloc.reshape %t to [N floordiv 64, 64]
        : !sym.tensor<["N"], f32> -> !sym.tensor<[(N floordiv 64), 64], f32>
    ```
  }];

  let arguments = (ins Reloc_SymTensor:$input, ArrayAttr:$targetShape);
  let results = (outs Reloc_SymTensor:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input,
                   "::llvm::ArrayRef<::mlir::Attribute>":$targetShape)>
  ];

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def Reloc_PadOp : Reloc_Op<"pad", [Pure]> {
  let summary = "Pad one axis of a symbolic tensor";
  let description = [{
    lo/hi are leading/trailing pad WIDTHS (the tensor.pad convention,
    identical to #reloc.plan's pad_fill): the result dimension at `axis`
    equals operand dimension + lo + hi; all other dimensions are unchanged.
    `value` fills the padded elements and must match the element type.

    Example:
    ```mlir
    %0 = reloc.pad %t axis 0 lo 1 hi 1 value (0.0 : f32)
        : !sym.tensor<[6], f32> -> !sym.tensor<[8], f32>
    ```
  }];

  let arguments = (ins Reloc_SymTensor:$input, I64Attr:$axis, AnyAttr:$lo,
                       AnyAttr:$hi, TypedAttrInterface:$value);
  let results = (outs Reloc_SymTensor:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "int64_t":$axis,
                   "::mlir::Attribute":$lo, "::mlir::Attribute":$hi,
                   "::mlir::TypedAttr":$value)>
  ];

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

// #reloc.plan referenced via a predicate (like Reloc_SymTensor above) so no
// attribute TableGen files need to be included here.
def Reloc_PlanAttrParam : Attr<
    CPred<"::mlir::isa<::mlir::reloc::PlanAttr>($_self)">,
    "reloc plan attribute"> {
  let storageType = [{ ::mlir::reloc::PlanAttr }];
  let returnType = [{ ::mlir::reloc::PlanAttr }];
  let convertFromStorage = "$_self";
  let constBuilderCall = "$0";
}

def Reloc_PlanResultOp : Reloc_Op<"plan_result", [Pure]> {
  let summary = "Materialized relocation plan applied to a source tensor";
  let description = [{
    First-class result of the --reloc-fold pass: `input` relocated
    according to `plan`. Replaces a folded straight-line reloc.* chain so
    later passes can consume the #reloc.plan attribute directly.

    Example:
    ```mlir
    %0 = reloc.plan_result %t plan(#reloc.plan<...>)
        : !sym.tensor<[64, 32], f32> -> !sym.tensor<[32, 64], f32>
    ```
  }];

  let arguments = (ins Reloc_SymTensor:$input, Reloc_PlanAttrParam:$plan);
  let results = (outs Reloc_SymTensor:$result);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

// #reloc.typed_plan referenced via a predicate, like Reloc_PlanAttrParam.
def Reloc_TypedPlanAttrParam : Attr<
    CPred<"::mlir::isa<::mlir::reloc::TypedPlanAttr>($_self)">,
    "reloc typed plan attribute"> {
  let storageType = [{ ::mlir::reloc::TypedPlanAttr }];
  let returnType = [{ ::mlir::reloc::TypedPlanAttr }];
  let convertFromStorage = "$_self";
  let constBuilderCall = "$0";
}

def Reloc_TypedPlanResultOp : Reloc_Op<"typed_plan_result", [Pure]> {
  let summary = "Materialized typed plan applied to a source tensor";
  let description = [{
    First-class result of --reloc-fold for a chain that contains typed value
    transforms (C2, issue #142): `input` relocated and converted according
    to `plan`, a #reloc.typed_plan. The operand matches the plan's logical
    source descriptor and the result its logical result descriptor (element
    types exactly, extents unless provably different). Not exportable until
    C3 defines the typed artifact.

    Example:
    ```mlir
    %0 = reloc.typed_plan_result %t plan(#reloc.typed_plan<...>)
        : !sym.tensor<[2, 3], f32> -> !sym.tensor<[3, 2], i8>
    ```
  }];

  let arguments = (ins Reloc_SymTensor:$input, Reloc_TypedPlanAttrParam:$plan);
  let results = (outs Reloc_SymTensor:$result);

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Typed value transforms (C1, issue #141)
//===----------------------------------------------------------------------===//
//
// Value conversion is kept separate from address mapping: these ops preserve
// the logical shape (every result dimension equals the operand dimension) and
// change only the element type under a named numerical policy whose
// normative definition is docs/reloc-typed-semantics.md. Verifiers enforce
// static legality; value guards on runtime parameters and undecidable
// symbolic channel lengths are bind-time obligations handed to C3. A valid
// typed op is not yet an exportable artifact (C2/C3).

// #reloc.policy referenced via a predicate (like Reloc_PlanAttrParam) so no
// attribute TableGen files need to be included here.
def Reloc_NumericPolicyParam : Attr<
    CPred<"::mlir::isa<::mlir::reloc::NumericPolicyAttr>($_self)">,
    "reloc numerical policy attribute"> {
  let storageType = [{ ::mlir::reloc::NumericPolicyAttr }];
  let returnType = [{ ::mlir::reloc::NumericPolicy }];
  let convertFromStorage = "$_self.getValue()";
  let constBuilderCall =
      "::mlir::reloc::NumericPolicyAttr::get($_builder.getContext(), $0)";
}

def Reloc_CastOp : Reloc_Op<"cast", [Pure]> {
  let summary = "Convert element values between floating-point types";
  let description = [{
    Element-wise floating-point conversion with an explicit numerical
    policy. Supported pairs: f32 -> f16 and f32 -> bf16 under `ieee_rne`
    (round to nearest even, overflow to infinity, subnormals preserved) and
    f16 -> f32 and bf16 -> f32 under `exact`. Integer storage never appears
    in a cast: quantization and dequantization are distinct operations.

    Example:
    ```mlir
    %0 = reloc.cast %t policy ieee_rne
        : !sym.tensor<[4, 6], f32> -> !sym.tensor<[4, 6], f16>
    ```
  }];

  let arguments = (ins Reloc_SymTensor:$input, Reloc_NumericPolicyParam:$policy);
  let results = (outs Reloc_SymTensor:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::Type":$elementType,
                   "::mlir::reloc::NumericPolicy":$policy)>
  ];

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def Reloc_QuantizeOp : Reloc_Op<"quantize", [Pure]> {
  let summary = "Quantize f32 values to signed int8 with declared parameters";
  let description = [{
    f32 -> signed int8 (stored as signless `i8`; the signed interpretation is
    part of this operation). `scale` (f32, the size of one quantization
    step; the reciprocal is formed once in binary32) and the optional
    `zero_point` (signless integer in [-128, 127], default 0) are either
    dense constants or `#reloc.binding` runtime declarations. Without `axis`
    the form is per tensor (rank-0 parameters); with `axis` it is per
    channel along that operand axis (rank-1 scale whose length equals the
    axis extent; zero point rank 0 or 1). The only defined policy is
    `symmetric_rne`, which admits only the constant zero point 0.

    Example:
    ```mlir
    %0 = reloc.quantize %t axis 1 scale(dense<[0.5, 1.0, 2.0]> : tensor<3xf32>)
        policy symmetric_rne
        : !sym.tensor<[2, 3, 4], f32> -> !sym.tensor<[2, 3, 4], i8>
    ```
  }];

  let arguments = (ins Reloc_SymTensor:$input, AnyAttr:$scale,
                       OptionalAttr<AnyAttr>:$zero_point,
                       OptionalAttr<I64Attr>:$axis,
                       Reloc_NumericPolicyParam:$policy);
  let results = (outs Reloc_SymTensor:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::Attribute":$scale,
                   "::mlir::Attribute":$zeroPoint,
                   "::std::optional<int64_t>":$axis,
                   "::mlir::reloc::NumericPolicy":$policy)>
  ];

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

def Reloc_DequantizeOp : Reloc_Op<"dequantize", [Pure]> {
  let summary = "Dequantize signed int8 values to f32 with declared parameters";
  let description = [{
    signed int8 (signless `i8` storage) -> f32 under the `affine` policy:
    fl32((q - zero_point) * scale), one binary32 rounding. Parameter forms
    and channel-axis rules are those of reloc.quantize; zero points may take
    any value in [-128, 127]. Dequantization is not the inverse of
    quantization and is never cancelled against it.

    Example:
    ```mlir
    %0 = reloc.dequantize %q scale(#reloc.binding<"s" : [], f32>) policy affine
        : !sym.tensor<["N"], i8> -> !sym.tensor<["N"], f32>
    ```
  }];

  let arguments = (ins Reloc_SymTensor:$input, AnyAttr:$scale,
                       OptionalAttr<AnyAttr>:$zero_point,
                       OptionalAttr<I64Attr>:$axis,
                       Reloc_NumericPolicyParam:$policy);
  let results = (outs Reloc_SymTensor:$result);

  let builders = [
    OpBuilder<(ins "::mlir::Value":$input, "::mlir::Attribute":$scale,
                   "::mlir::Attribute":$zeroPoint,
                   "::std::optional<int64_t>":$axis,
                   "::mlir::reloc::NumericPolicy":$policy)>
  ];

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

#endif // RELOC_OPS_TD
