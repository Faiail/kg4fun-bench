from torch_geometric.data import InMemoryDataset
from .hetero_kg4fun_graph import HeteroKG4FUNGraph
from .unified_hetero_kg4fun_graph import UnifiedHeteroKG4FUNGraph
from .homo_kg4fun_graph import HomoKG4FUNGraph

GRAPH_REGISTRY: dict[str, type[InMemoryDataset]] = {
    "HeteroKG4FUNGraph": HeteroKG4FUNGraph,
    "UnifiedHeteroKG4FUNGraph": UnifiedHeteroKG4FUNGraph,
    "HomoKG4FUNGraph": HomoKG4FUNGraph,
}


def get_graph_cls(graph_name: str) -> type[InMemoryDataset]:
    if graph_name not in GRAPH_REGISTRY:
        raise ValueError(
            f"Unknown graph_name '{graph_name}'. "
            f"Available graph classes: {list(GRAPH_REGISTRY.keys())}"
        )
    return GRAPH_REGISTRY[graph_name]
