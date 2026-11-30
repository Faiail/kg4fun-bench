from torch_geometric.nn.models.basic_gnn import BasicGNN
from torch_geometric.nn import TransformerConv


class TransformerGNN(BasicGNN):
    supports_edge_weight: bool = False
    supports_edge_attr: bool = True
    supports_norm_batch: bool

    def init_conv(self, in_channels, out_channels, **kwargs):
        return TransformerConv(in_channels, out_channels, **kwargs)