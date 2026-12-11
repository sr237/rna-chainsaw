"""Advanced configurations use the configurable production classifier."""
from .model import HybridMirNA


class ImprovedHybridMirNA(HybridMirNA):
    """Compatibility wrapper selecting edge-aware GAT and cross-attention."""
    def __init__(self, config):
        config.gnn_type = "gat"
        config.fusion = "cross_attention"
        super().__init__(config)
