"""分子图特征封装（供 GNN 编码器使用）。"""
from src.data.preprocess_smiles_rdkit import GraphPreprocessor


class MolecularGraphFeature:
    def __init__(self, radius=2):
        self.preprocessor = GraphPreprocessor(radius=radius)

    def __call__(self, smiles: str):
        fingerprints, adjacency = self.preprocessor.process_smiles(smiles)
        return {"fingerprints": fingerprints, "adjacency": adjacency}