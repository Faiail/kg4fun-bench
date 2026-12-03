from .ontomap import *
from .inductive_split_processor import InductiveSplitProcessor
from .hybrid_split_processor import HybridSplitProcessor
from .logmap import LogMapPreprocessor
from .hetero_schema_converter import HeteroSchemaConverter
from .hetero_input_kg_converter import HeteroInputKGConverter
from .homo_schema_converter import HomoSchemaConverter
from .homo_input_kg_converter import HomoInputKGConverter
from .node_feature_extractor import NodeFeatureExtractor


def preprocess_fn(parameters, cls):
    globals()[cls](parameters)()
