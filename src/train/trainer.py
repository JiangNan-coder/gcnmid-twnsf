"""训练/测试循环，使用 pooled TP/FP/FN 计算指标。"""
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from src.evaluation.metrics import compute_metrics


class Trainer:
    def __init__(self, model, lr=1e-3, weight_decay=0.0):
        self.model = model
        self.optimizer = optim.Adam(model.parameters(), lr=lr,
                                    weight_decay=weight_decay)

    def train_epoch(self, dataset):
        np.random.shuffle(dataset)
        total = 0.0
        for data in dataset:
            inputs, label = data[:-1], data[-1]
            pred = self.model(*inputs)
            loss = F.cross_entropy(pred, label)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total += loss.item()
        return total


class Tester:
    def __init__(self, model, device):
        self.model = model
        self.device = device

    @torch.no_grad()
    def predict(self, dataset):
        ys, scores = [], []
        for data in dataset:
            inputs, label = data[:-1], data[-1]
            pred = self.model(*inputs)
            prob = F.softmax(pred, 1).cpu().numpy()[0, 1]
            ys.append(int(label.cpu().numpy()[0]))
            scores.append(float(prob))
        return np.array(ys), np.array(scores)

    def evaluate(self, dataset, threshold):
        y, s = self.predict(dataset)
        return compute_metrics(y, s, threshold)