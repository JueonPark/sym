"""Optional Torch frontend contracts.

Importing this package is intentionally Torch-free. Torch is loaded only when
``check_version`` or a later explicit observer/inventory/backend entry point is
used. ``RelocBackend`` (a ``torch.compile`` backend) and ``eager_transfers``
(a scoped dispatch mode) are the opt-in execution entry points.
"""

from .compat import CompatibilityError, check_version
from .eligibility import classify
from .records import Eligibility, GraphRecord, TensorMetadata, TransferRecord

__all__ = (
    "CompatibilityError",
    "Eligibility",
    "GraphRecord",
    "TensorMetadata",
    "TransferRecord",
    "check_version",
    "classify",
    "observe_transfers",
    "TransferObserver",
    "graph_inventory",
    "normalize_graph",
    "import_graph",
    "analyze_uploads",
    "analyze_consumer_reads",
    "CompilerClient",
    "CompiledRecipe",
    "UnsupportedRecipe",
    "RelocBackend",
    "GPUReplay",
    "GPUReplayPolicy",
    "ConsumerLayoutPolicy",
    "PackedWireRestore",
    "ConsumerLayoutDecision",
    "lower_consumer_layout",
    "PreparedExecutionPolicy",
    "PreparedPlacement",
    "D2HPolicy",
    "D2HShadow",
    "D2HAdmission",
    "eager_transfers",
    "prepare_weights",
    "PreparedWeights",
    "PreparedTransfers",
    "PreparedWireWeights",
    "PreparedWeightGroup",
    "TransferResources",
    "IndexedH2DPolicy",
    "AUTO",
    "prepare_transfer_group",
    "execute_transfer_group",
    "TransferQueue",
    "TransferCompletion",
    "PlacementPolicy",
    "PlacementProfile",
    "FastTransfers",
    "PreparedGroup",
    "FastWeights",
    "KVCacheSwap",
    "PackedOutputArena",
    "MemoryBudgetError",
    "TransferMemoryPlan",
    "plan_transfer_memory",
)


def __getattr__(name):
    if name in {"ConsumerLayoutPolicy", "ConsumerLayoutDecision", "lower_consumer_layout", "PackedWireRestore"}:
        from . import consumer_layout
        value = getattr(consumer_layout, name)
        globals()[name] = value
        return value
    if name in {"GPUReplay", "GPUReplayPolicy"}:
        from . import gpu_replay
        value = getattr(gpu_replay, name)
        globals()[name] = value
        return value
    if name in {"PackedOutputArena", "MemoryBudgetError", "TransferMemoryPlan", "plan_transfer_memory"}:
        from . import memory
        value = getattr(memory, name)
        globals()[name] = value
        return value
    if name == "D2HAdmission":
        from .d2h_admission import D2HAdmission
        globals()[name] = D2HAdmission
        return D2HAdmission
    if name == "D2HShadow":
        from .d2h_shadow import D2HShadow
        globals()[name] = D2HShadow
        return D2HShadow
    if name == "D2HPolicy":
        from .d2h import D2HPolicy
        globals()[name] = D2HPolicy
        return D2HPolicy
    if name == "PreparedPlacement":
        from .prepared_placement import PreparedPlacement
        globals()[name] = PreparedPlacement
        return PreparedPlacement
    if name == "PreparedExecutionPolicy":
        from .automatic import PreparedExecutionPolicy
        globals()[name] = PreparedExecutionPolicy
        return PreparedExecutionPolicy
    if name == "PreparedGroup":
        from .prepared_group import PreparedGroup
        globals()[name] = PreparedGroup
        return PreparedGroup
    if name == "PreparedTransfers":
        from .preparation import PreparedTransfers
        globals()[name] = PreparedTransfers
        return PreparedTransfers
    if name in {"PlacementPolicy", "PlacementProfile"}:
        from .placement import PlacementPolicy, PlacementProfile
        globals().update(PlacementPolicy=PlacementPolicy, PlacementProfile=PlacementProfile)
        return globals()[name]
    if name == "PreparedWeightGroup":
        from .weight_group import PreparedWeightGroup
        globals()[name] = PreparedWeightGroup
        return PreparedWeightGroup
    if name == "PreparedWireWeights":
        from .wire_weights import PreparedWireWeights
        globals()[name] = PreparedWireWeights
        return PreparedWireWeights
    if name in {"FastTransfers", "FastWeights", "KVCacheSwap"}:
        from .fast import FastTransfers, FastWeights, KVCacheSwap
        globals().update(FastTransfers=FastTransfers, FastWeights=FastWeights, KVCacheSwap=KVCacheSwap)
        return globals()[name]
    if name in {"TransferQueue", "TransferCompletion"}:
        from .asynchronous import TransferQueue, TransferCompletion
        globals().update(TransferQueue=TransferQueue, TransferCompletion=TransferCompletion)
        return globals()[name]
    if name in {"prepare_transfer_group", "execute_transfer_group"}:
        from .group import prepare_transfer_group, execute_transfer_group

        globals().update(prepare_transfer_group=prepare_transfer_group,
                         execute_transfer_group=execute_transfer_group)
        return globals()[name]
    if name in {"AUTO", "TransferResources", "IndexedH2DPolicy"}:
        from .resources import AUTO, IndexedH2DPolicy, TransferResources

        globals().update(AUTO=AUTO, TransferResources=TransferResources, IndexedH2DPolicy=IndexedH2DPolicy)
        return globals()[name]
    if name in {"CompilerClient", "CompiledRecipe", "UnsupportedRecipe"}:
        from .compiler import CompilerClient, CompiledRecipe, UnsupportedRecipe

        globals().update(
            CompilerClient=CompilerClient,
            CompiledRecipe=CompiledRecipe,
            UnsupportedRecipe=UnsupportedRecipe,
        )
        return globals()[name]
    if name == "RelocBackend":
        from .backend import RelocBackend

        globals()[name] = RelocBackend
        return RelocBackend
    if name == "eager_transfers":
        from .eager import eager_transfers

        globals()[name] = eager_transfers
        return eager_transfers
    if name in {"prepare_weights", "PreparedWeights"}:
        from .weights import PreparedWeights, prepare_weights

        globals().update(prepare_weights=prepare_weights, PreparedWeights=PreparedWeights)
        return globals()[name]
    if name in {"normalize_graph", "import_graph"}:
        from .fx_import import import_graph, normalize_graph

        globals().update(import_graph=import_graph, normalize_graph=normalize_graph)
        return globals()[name]
    if name == "analyze_consumer_reads":
        from .consumer_reads import analyze_consumer_reads
        globals()[name] = analyze_consumer_reads
        return analyze_consumer_reads
    if name == "analyze_uploads":
        from .upload_analysis import analyze_uploads
        globals()[name] = analyze_uploads
        return analyze_uploads
    if name == "graph_inventory":
        from .graph_inventory import graph_inventory
        globals()[name] = graph_inventory
        return graph_inventory
    if name in {"observe_transfers", "TransferObserver"}:
        from .observer import TransferObserver, observe_transfers

        return {"observe_transfers": observe_transfers, "TransferObserver": TransferObserver}[name]
    raise AttributeError(name)
