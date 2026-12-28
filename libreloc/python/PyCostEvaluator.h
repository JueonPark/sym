#ifndef RELOC_PYCOSTEVALUATOR_H
#define RELOC_PYCOSTEVALUATOR_H

#include <pybind11/pybind11.h>

namespace reloc::costmodel {
struct ImplementationDecision;
}
pybind11::dict
typedDecisionReport(const reloc::costmodel::ImplementationDecision &);

void registerCostEvaluatorBindings(pybind11::module_ &m);

#endif
