from .kg4fun_graph import KG4FUNGraph
from .unified_kg4fun_graph import UnifiedKG4FUNGraph

GRAPH_REGISTRY: dict[str, type[KG4FUNGraph]] = {
    "KG4FUNGraph": KG4FUNGraph,
    "UnifiedKG4FUNGraph": UnifiedKG4FUNGraph,
}


def get_graph_cls(graph_name: str) -> type[KG4FUNGraph]:
    if graph_name not in GRAPH_REGISTRY:
        raise ValueError(
            f"Unknown graph_name '{graph_name}'. "
            f"Available graph classes: {list(GRAPH_REGISTRY.keys())}"
        )
    return GRAPH_REGISTRY[graph_name]
