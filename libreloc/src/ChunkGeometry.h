// The constant-size part of planChunks. Only expand the schedule that runs.
#ifndef RELOC_CHUNK_GEOMETRY_H
#define RELOC_CHUNK_GEOMETRY_H

#include "reloc/ChunkSchedule.h"

namespace reloc::detail {
struct ChunkGeometry {
  int64_t validOuter = 0, paddedOuter = 0, outerLo = 0;
  int64_t rowBytes = 0, rowsPerChunk = 0;
  size_t maxChunkBytes = 0;
  bool serialized = true;

  size_t count() const {
    return serialized ? 1 : 1 + (paddedOuter - 1) / rowsPerChunk;
  }
  bool covers(size_t bytes) const {
    return !serialized && rowBytes > 0 && bytes % size_t(rowBytes) == 0 &&
           bytes / size_t(rowBytes) == size_t(paddedOuter);
  }
  ChunkSchedule expand() const;
};

ChunkGeometry chunkGeometry(const BoundPlan &bound, int nBuffers,
                            size_t chunkSizeOverride);
} // namespace reloc::detail
#endif
