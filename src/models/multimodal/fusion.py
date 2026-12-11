import torch
import torch.nn as nn
from torch_geometric.data import Data


def compute_node_log_degree(kg: Data) -> torch.Tensor:
    """Return ``log1p(undirected_degree)`` of shape ``(num_nodes,)`` for ``kg``."""
    deg = torch.zeros(kg.num_nodes, device=kg.x.device, dtype=torch.float32)
    num_dir = int(kg.num_directed_edges)
    if num_dir > 0:
        u = kg.edge_index[0, :num_dir]
        v = kg.edge_index[1, :num_dir]
        ones = torch.ones(num_dir, device=kg.x.device, dtype=torch.float32)
        deg.scatter_add_(0, u, ones)
        deg.scatter_add_(0, v, ones)
    return torch.log1p(deg)


def compute_edge_log_degree(
    kg: Data, node_log_deg: torch.Tensor | None = None
) -> torch.Tensor:
    """Return mean endpoint ``log1p(degree)`` of shape ``(num_raw_edges,)`` for ``kg``."""
    if node_log_deg is None:
        node_log_deg = compute_node_log_degree(kg)
    edge_log_deg = torch.zeros(
        kg.raw_edge_x.size(0), device=kg.x.device, dtype=torch.float32
    )
    num_dir = int(kg.num_directed_edges)
    if num_dir > 0:
        u = kg.edge_index[0, :num_dir]
        v = kg.edge_index[1, :num_dir]
        vals = 0.5 * (node_log_deg[u] + node_log_deg[v])
        edge_log_deg = edge_log_deg.index_copy(0, kg.edge_ids, vals)
    return edge_log_deg


def _zscore_rows(scores: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mean = scores.mean(dim=-1, keepdim=True)
    std = scores.std(dim=-1, keepdim=True, unbiased=False).clamp(min=eps)
    return (scores - mean) / std


class DegreeConditionedGate(nn.Module):
    """Schema-agnostic gate blending Text and KG similarity scores.

    Computes ``g = sigmoid(w0 + w1 * log1p(deg))`` (``gate_type="degree"``),
    ``sigmoid(w0)`` (``gate_type="scalar"``), or constant ``sigmoid(init_bias)``
    (``gate_type="fixed"``), then returns:
        ``fused = (1 - g) * text_scores + g * graph_scores``
    """

    VALID_GATE_TYPES = ("degree", "scalar", "fixed")

    def __init__(
        self,
        gate_type: str = "degree",
        init_bias: float = -2.0,
        init_deg_weight: float = 0.0,
        normalize_scores: bool = False,
    ) -> None:
        super().__init__()
        if gate_type not in self.VALID_GATE_TYPES:
            raise ValueError(
                f"Invalid gate_type='{gate_type}'. Expected one of {self.VALID_GATE_TYPES}."
            )
        self.gate_type = gate_type
        self.normalize_scores = normalize_scores

        if gate_type == "fixed":
            self.register_buffer("bias", torch.tensor(float(init_bias)))
            self.register_buffer("deg_weight", torch.tensor(0.0))
        elif gate_type == "scalar":
            self.bias = nn.Parameter(torch.tensor(float(init_bias)))
            self.register_buffer("deg_weight", torch.tensor(0.0))
        else:
            self.bias = nn.Parameter(torch.tensor(float(init_bias)))
            self.deg_weight = nn.Parameter(torch.tensor(float(init_deg_weight)))

    def compute_gate(
        self, batch_size: int, log_deg: torch.Tensor | None, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if self.gate_type == "degree":
            if log_deg is None:
                raise ValueError("log_deg is required when gate_type='degree'")
            ld = log_deg.to(device=device, dtype=dtype).view(-1, 1)
            return torch.sigmoid(self.bias.to(dtype) + self.deg_weight.to(dtype) * ld)
        g = torch.sigmoid(self.bias.to(device=device, dtype=dtype)).view(1, 1)
        return g.expand(batch_size, 1)

    def forward(
        self,
        text_scores: torch.Tensor,
        graph_scores: torch.Tensor,
        log_deg: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.normalize_scores:
            t_in = _zscore_rows(text_scores)
            g_in = _zscore_rows(graph_scores)
        else:
            t_in = text_scores
            g_in = graph_scores

        g = self.compute_gate(
            batch_size=t_in.size(0),
            log_deg=log_deg,
            device=t_in.device,
            dtype=t_in.dtype,
        )
        fused = (1.0 - g) * t_in + g * g_in
        return fused, g
