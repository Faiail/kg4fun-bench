from torch_geometric.nn import ResGatedGraphConv
from torch_geometric.nn.models.basic_gnn import BasicGNN


class ResGatedGNN(BasicGNN):
    supports_edge_weight: bool = False
    supports_edge_attr: bool = True
    supports_norm_batch: bool

    def init_conv(self, in_channels: int, out_channels: int, **kwargs):
        return ResGatedGraphConv(in_channels, out_channels, **kwargs)
