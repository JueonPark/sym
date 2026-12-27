//===- Version.h - libreloc version and wire-format constants ---*- C++ -*-===//
//
// libreloc is the standalone runtime for #reloc.plan execution. It is
// MLIR-free and torch-free by contract: its only compiler-facing input is
// the serialized wire format (docs/reloc-plan-format.md, frozen v0).
//
//===----------------------------------------------------------------------===//

#ifndef RELOC_VERSION_H
#define RELOC_VERSION_H

#include <cstdint>

namespace reloc {

/// The layout-only wire-format version decodePlan decodes. Decoders must
/// reject any other version (spec: "Versioning").
inline constexpr uint32_t kWireFormatVersion = 0;

/// The typed wire-format version decodeTypedPlan decodes (C3, issue #143;
/// spec: "Wire Format v1"). v0 stays frozen and byte-identical.
inline constexpr uint32_t kTypedWireFormatVersion = 1;
/// Dense row-selection plans with an explicit index operand; v0/v1 unchanged.
inline constexpr uint32_t kIndexedWireFormatVersion = 2;

/// Static window regions with ordered results and embedded v0/v1 plans.
inline constexpr uint32_t kWindowWireFormatVersion = 3;
inline constexpr uint32_t kMaskedFillWireFormatVersion = 4;
inline constexpr uint32_t kD2HWireFormatVersion = 5;
inline constexpr uint32_t kAsyncH2DWireFormatVersion = 6;

/// Human-readable library identification.
const char *versionString();

} // namespace reloc

#endif // RELOC_VERSION_H
