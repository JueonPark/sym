//===- Decode.h - wire-format v0 decoder ----------------------*- C++ -*-===//
//
// The runtime's trust boundary: decodePlan validates everything
// (docs/reloc-plan-format.md) and never trusts a count before checking it
// against the remaining byte budget. Errors carry the byte offset of the
// violated item.
//
//===----------------------------------------------------------------------===//

#ifndef RELOC_DECODE_H
#define RELOC_DECODE_H

#include "reloc/Plan.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace reloc {

struct DecodeError {
  size_t offset = 0;
  std::string message;
};

using DecodeResult = std::variant<RelocationPlan, DecodeError>;

/// Decode a wire-format-v0 plan. On success the RelocationPlan satisfies
/// every structural invariant listed in the format doc (validated here,
/// not assumed): section arities, expression stack discipline, opcode
/// context rules, and index ranges. Rejects every other version (a v1
/// typed blob fails here exactly as it does on a pre-v1 runtime).
DecodeResult decodePlan(const uint8_t *data, size_t size);

/// The wire version of a blob with a valid header, or nullopt when the
/// magic is wrong or the header is truncated. Lets a consumer choose
/// between decodePlan (v0) and decodeTypedPlan (v1) without guessing.
std::optional<uint32_t> peekWireVersion(const uint8_t *data, size_t size);

using TypedDecodeResult = std::variant<TypedRelocationPlan, DecodeError>;

/// Decode a wire-format-v1 typed plan (C3, issue #143). Validates every
/// invariant of the "Decoder-enforced invariants" list in the format doc:
/// the v0 layout body, transform/policy/type pairs with signedness, the
/// stage type chain, parameter kinds/ranks/types/inline values, binding
/// declaration consistency, channel expressions over the result rank, and
/// fills that fold to the layout's fused fills. Rejects every other
/// version. A decoded plan is a validated representation, not an execution
/// capability.
TypedDecodeResult decodeTypedPlan(const uint8_t *data, size_t size);

/// Wire v5 fixes the ordered FP16-to-byte pipeline. Values are byte widths.
enum class D2HType : uint8_t { FP16 = 2, FP32 = 4, UInt8 = 1 };

struct D2HStage {
  const char *name;
  D2HType result;
};

/// Only the decoder can construct a plan. The owner of the input still has
/// to check its layout, the submitted recipe and the manifest digests.
class D2HPlan {
public:
  static constexpr std::array<D2HStage, 5> stages{{
      {"widen_f32", D2HType::FP32},
      {"clamp_unit", D2HType::FP32},
      {"scale", D2HType::FP32},
      {"round_even", D2HType::FP32},
      {"to_uint8", D2HType::UInt8},
  }};
  static constexpr std::array<uint32_t, 6> cuts{0, 1, 2, 3, 4, 5};
  const std::vector<int64_t> shape;
  const uint64_t elements;
  const uint32_t scale, originalCut;

private:
  D2HPlan(std::vector<int64_t> shape, uint64_t elements, uint32_t scale,
          uint32_t originalCut)
      : shape(std::move(shape)), elements(elements), scale(scale),
        originalCut(originalCut) {}
  friend std::variant<D2HPlan, DecodeError> decodeD2HPlan(const uint8_t *,
                                                          size_t);
};

std::variant<D2HPlan, DecodeError> decodeD2HPlan(const uint8_t *data,
                                                 size_t size);

std::variant<AsyncH2DPlan, DecodeError> decodeAsyncH2DPlan(const uint8_t *data,
                                                           size_t size);

std::variant<MaskedFillPlan, DecodeError>
decodeMaskedFillPlan(const uint8_t *data, size_t size);

/// Validate broadcast reads and byte footprints before using a plan.
std::optional<std::string> validateMaskedFillPlan(const MaskedFillPlan &plan);

using IndexedDecodeResult = std::variant<IndexedRelocationPlan, DecodeError>;
IndexedDecodeResult decodeIndexedPlan(const uint8_t *data, size_t size);

/// Shared decoder/binder validation for the indexed plan's static contract.
/// Shape equalities involving symbols and index bounds are checked at bind.
std::optional<std::string>
validateIndexedPlan(const IndexedRelocationPlan &plan);

} // namespace reloc

#endif // RELOC_DECODE_H
