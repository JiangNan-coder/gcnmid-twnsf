"""Attention-CNN 编码器：miRNA 序列 n-mer 特征聚合。"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionCNNEncoder(nn.Module):
    def __init__(self, n_word, dim, window, layer_cnn):
        super().__init__()
        self.embed_word = nn.Embedding(n_word, dim)
        self.W_cnn = nn.ModuleList([
            nn.Conv2d(1, 1, kernel_size=2 * window + 1, stride=1, padding=window)
            for _ in range(layer_cnn)
        ])
        self.W_attention = nn.Linear(dim, dim)

    def forward(self, compound_vector, words):
        xs = self.embed_word(words)
        xs = torch.unsqueeze(torch.unsqueeze(xs, 0), 0)
        for i in range(len(self.W_cnn)):
            xs = torch.relu(self.W_cnn[i](xs))
        xs = torch.squeeze(torch.squeeze(xs, 0), 0)

        h = torch.relu(self.W_attention(compound_vector))
        hs = torch.relu(self.W_attention(xs))
        weights = torch.tanh(F.linear(h, hs))
        ys = torch.t(weights) * hs
        return torch.unsqueeze(torch.mean(ys, 0), 0)