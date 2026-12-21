"""miRNA 序列 -> n-gram word ID。"""
from collections import defaultdict
import numpy as np


class miRNAPreprocessor:
    def __init__(self, ngram: int):
        self.ngram = int(ngram)
        self.word_dict = defaultdict(lambda: len(self.word_dict))

    def split_sequence(self, sequence: str) -> np.ndarray:
        sequence = "-" + sequence + "="
        words = [
            self.word_dict[sequence[i:i + self.ngram]]
            for i in range(len(sequence) - self.ngram + 1)
        ]
        return np.array(words)