"""miRNA n-mer 特征封装（供 CNN 编码器使用）。"""
from src.data.preprocess_mirna import miRNAPreprocessor


class miRNAngramFeature:
    def __init__(self, ngram=3):
        self.preprocessor = miRNAPreprocessor(ngram=ngram)

    def __call__(self, sequence: str):
        return self.preprocessor.split_sequence(sequence)