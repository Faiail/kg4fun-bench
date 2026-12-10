from src.models.graph.shared_homo_complete_graph_model import (
    SharedHomoGraphCompleteModel,
)
from src.models.graph.shared_homo_edge_graph_model import SharedHomoGraphEdgeModel
from src.models.graph.shared_homo_node_graph_model import SharedHomoGraphNodeModel
from src.models.text.shared_cross_complete_text_model import (
    SharedCompleteCrossEncodedTextModel,
)
from src.models.text.shared_cross_text_model import SharedCrossEncodedTextModel
from src.models.utils import ReturnKeys
from .base_multimodal import (
    _BaseMultimodalCompleteModel,
    _BaseMultimodalSingleModel,
)


class MultimodalCrossHomoNodeModel(_BaseMultimodalSingleModel):
    """Cross-Encoded (TGLU) Text + Homogeneous GNN with degree-conditioned score gating (Node)."""

    _text_cls = SharedCrossEncodedTextModel
    _graph_cls = SharedHomoGraphNodeModel
    _is_cross = True
    _item_type = ReturnKeys.NODE


class MultimodalCrossHomoEdgeModel(_BaseMultimodalSingleModel):
    """Cross-Encoded (TGLU) Text + Homogeneous GNN with degree-conditioned score gating (Edge)."""

    _text_cls = SharedCrossEncodedTextModel
    _graph_cls = SharedHomoGraphEdgeModel
    _is_cross = True
    _item_type = ReturnKeys.EDGE


class MultimodalCrossHomoCompleteModel(_BaseMultimodalCompleteModel):
    """Cross-Encoded (TGLU) Text + Homogeneous GNN with degree-conditioned score gating (Complete)."""

    _text_cls = SharedCompleteCrossEncodedTextModel
    _graph_cls = SharedHomoGraphCompleteModel
    _is_cross = True
