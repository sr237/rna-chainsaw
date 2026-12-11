"""Sequence and typed RNA-structure graph classifier."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, GATConv, RGCNConv, global_mean_pool
from transformers import AutoModel, AutoTokenizer

from .config import ModelConfig


class HybridMirNA(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.llm_model_name)
        self.llm = AutoModel.from_pretrained(config.llm_model_name, trust_remote_code=True)
        for parameter in self.llm.parameters():
            parameter.requires_grad = not config.freeze_llm
        hidden = config.gnn_hidden_dim
        self.edge_embedding = nn.Embedding(3, hidden)
        mlp1 = nn.Sequential(nn.Linear(5, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        mlp2 = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.gnn_type = config.gnn_type.lower()
        if self.gnn_type == "gine":
            self.gnn1, self.gnn2 = GINEConv(mlp1, edge_dim=hidden), GINEConv(mlp2, edge_dim=hidden)
        elif self.gnn_type == "gcn":
            # Relational GCN: the relation ID is the edge type from graph_builder.
            self.gnn1, self.gnn2 = RGCNConv(5, hidden, num_relations=3), RGCNConv(hidden, hidden, num_relations=3)
        elif self.gnn_type == "gat":
            self.gnn1, self.gnn2 = GATConv(5, hidden, edge_dim=1), GATConv(hidden, hidden, edge_dim=1)
        else:
            raise ValueError("gnn_type must be gine, gcn, or gat")
        self.dropout = nn.Dropout(0.2)
        self.fusion_type = config.fusion
        self.seq_proj = nn.Linear(config.llm_hidden_size, config.fusion_dim)
        self.struct_proj = nn.Linear(hidden, config.fusion_dim)
        self.cross_attention = nn.MultiheadAttention(config.fusion_dim, 8, batch_first=True)
        self.classifier = nn.Sequential(nn.Linear(config.fusion_dim * (2 if config.fusion == 'concat' else 1), config.fusion_dim), nn.ReLU(), nn.Dropout(0.3), nn.Linear(config.fusion_dim, 2))

    def forward(self, input_ids, attention_mask, graph):
        seq = self.llm(input_ids=input_ids, attention_mask=attention_mask, return_dict=True).last_hidden_state[:, 0]
        seq = self.seq_proj(seq)
        x, edge_index, batch = graph.x, graph.edge_index, graph.batch
        edge_type = graph.edge_attr.reshape(-1).long().clamp(0, 2)
        if self.gnn_type == "gine":
            edge = self.edge_embedding(edge_type)
            x = self.dropout(F.relu(self.gnn1(x, edge_index, edge)))
            x = F.relu(self.gnn2(x, edge_index, edge))
        elif self.gnn_type == "gat":
            edge = edge_type.float().unsqueeze(-1)
            x = self.dropout(F.elu(self.gnn1(x, edge_index, edge_attr=edge)))
            x = F.elu(self.gnn2(x, edge_index, edge_attr=edge))
        else:
            x = self.dropout(F.relu(self.gnn1(x, edge_index, edge_type)))
            x = F.relu(self.gnn2(x, edge_index, edge_type))
        struct = self.struct_proj(global_mean_pool(x, batch))
        if not self.config.use_sequence:
            seq = torch.zeros_like(seq)
        if not self.config.use_structure:
            struct = torch.zeros_like(struct)
        if self.fusion_type == "concat":
            fused = torch.cat((seq, struct), dim=-1)
        elif self.fusion_type == "cross_attention":
            tokens = torch.stack((seq, struct), dim=1)
            fused, _ = self.cross_attention(tokens, tokens, tokens, need_weights=False)
            fused = fused.mean(dim=1)
        else:
            raise ValueError("fusion must be concat or cross_attention")
        return self.classifier(fused)

    def get_separate_parameter_groups(self):
        groups = []
        llm = [p for p in self.llm.parameters() if p.requires_grad]
        other = [p for name, p in self.named_parameters() if not name.startswith("llm.") and p.requires_grad]
        if llm:
            groups.append({"params": llm, "lr": self.config.llm_lr})
        if other:
            groups.append({"params": other, "lr": self.config.gnn_lr})
        return groups
