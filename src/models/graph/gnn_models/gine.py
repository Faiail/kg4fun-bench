from torch_geometric.nn import GINEConv
from torch_geometric.nn.models import MLP
from torch_geometric.nn.models.basic_gnn import BasicGNN


class GINE(BasicGNN):
    supports_edge_weight: bool = False
    supports_edge_attr: bool = True
    supports_norm_batch: bool

    def init_conv(self, in_channels: int, out_channels: int, **kwargs):
        mlp = MLP(
            [in_channels, out_channels, out_channels],
            act=self.act,
            act_first=self.act_first,
            norm=self.norm,
            norm_kwargs=self.norm_kwargs,
        )
        return GINEConv(mlp, **kwargs)
