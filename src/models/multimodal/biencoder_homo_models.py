from src.models.graph.shared_homo_complete_graph_model import (
    SharedHomoGraphCompleteModel,
)
from src.models.graph.shared_homo_edge_graph_model import SharedHomoGraphEdgeModel
from src.models.graph.shared_homo_node_graph_model import SharedHomoGraphNodeModel
from src.models.text.shared_complete_text_model import SharedCompleteTextEncoder
from src.models.text.shared_text_model import SharedTextEncoder
from src.models.utils import ReturnKeys
from .base_multimodal import (
    _BaseMultimodalCompleteModel,
    _BaseMultimodalSingleModel,
)


class MultimodalBiEncoderHomoNodeModel(_BaseMultimodalSingleModel):
    """Bi-Encoder Text + Homogeneous GNN with degree-conditioned score gating (Node)."""

    _text_cls = SharedTextEncoder
    _graph_cls = SharedHomoGraphNodeModel
    _is_cross = False
    _item_type = ReturnKeys.NODE


class MultimodalBiEncoderHomoEdgeModel(_BaseMultimodalSingleModel):
    """Bi-Encoder Text + Homogeneous GNN with degree-conditioned score gating (Edge)."""

    _text_cls = SharedTextEncoder
    _graph_cls = SharedHomoGraphEdgeModel
    _is_cross = False
    _item_type = ReturnKeys.EDGE


class MultimodalBiEncoderHomoCompleteModel(_BaseMultimodalCompleteModel):
    """Bi-Encoder Text + Homogeneous GNN with degree-conditioned score gating (Complete)."""

    _text_cls = SharedCompleteTextEncoder
    _graph_cls = SharedHomoGraphCompleteModel
    _is_cross = False
