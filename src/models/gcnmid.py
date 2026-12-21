"""GCNMID：GNN（小分子图） + Attention-CNN（miRNA 序列）融合。"""
import torch
import torch.nn as nn

from src.features.gnn_encoder import GNNEncoder
from src.features.cnn_encoder import AttentionCNNEncoder


class GCNMID(nn.Module):
    def __init__(self, n_fingerprint, n_word, dim, layer_gnn,
                 window, layer_cnn, layer_output):
        super().__init__()
        self.gnn = GNNEncoder(n_fingerprint, dim, layer_gnn)
        self.cnn = AttentionCNNEncoder(n_word, dim, window, layer_cnn)
        self.W_out = nn.ModuleList([nn.Linear(2 * dim, 2 * dim)
                                    for _ in range(layer_output)])
        self.W_interaction = nn.Linear(2 * dim, 2)

    def forward(self, fingerprints, adjacency, words):
        compound_vector = self.gnn(fingerprints, adjacency)
        protein_vector = self.cnn(compound_vector, words)
        cat_vector = torch.cat((compound_vector, protein_vector), 1)
        for layer in self.W_out:
            cat_vector = torch.relu(layer(cat_vector))
        return self.W_interaction(cat_vector)