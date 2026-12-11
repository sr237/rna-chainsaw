"""Model and training configuration."""
from dataclasses import asdict, dataclass


@dataclass
class ModelConfig:
    llm_model_name: str = "armheb/DNA_bert_6"
    llm_hidden_size: int = 768
    freeze_llm: bool = True
    gnn_type: str = "gine"  # GINE consumes typed edge features.
    gnn_hidden_dim: int = 128
    fusion: str = "concat"  # concat | cross_attention
    use_sequence: bool = True
    use_structure: bool = True
    fusion_dim: int = 256
    loss: str = "cross_entropy"  # cross_entropy | focal | label_smoothing
    label_smoothing: float = 0.1
    focal_gamma: float = 2.0
    class_weights: tuple = (1.0, 1.0)
    batch_size: int = 16
    num_epochs: int = 10
    patience: int = 3
    weight_decay: float = 0.01
    llm_lr: float = 2e-5
    gnn_lr: float = 1e-3
    warmup_steps: int = 0
    max_seq_length: int = 128
    seed: int = 42

    def to_dict(self):
        return asdict(self)
