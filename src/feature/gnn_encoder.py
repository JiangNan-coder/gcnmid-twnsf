"""GNN 编码器：r-radius 子图向量聚合。"""
import torch
import torch.nn as nn


class GNNEncoder(nn.Module):
    def __init__(self, n_fingerprint, dim, layer_gnn):
        super().__init__()
        self.embed_fingerprint = nn.Embedding(n_fingerprint, dim)
        self.W_gnn = nn.ModuleList([nn.Linear(dim, dim) for _ in range(layer_gnn)])

    def forward(self, fingerprints, adjacency):
        xs = self.embed_fingerprint(fingerprints)
        for i in range(len(self.W_gnn)):
            hs = torch.relu(self.W_gnn[i](xs))
            xs = xs + torch.matmul(adjacency, hs)
        return torch.unsqueeze(torch.mean(xs, 0), 0)