"""SMILES -> 分子图（原子 ID、键 ID、r-radius 子图指纹、邻接矩阵）。"""
from collections import defaultdict
import numpy as np
from rdkit import Chem


class GraphPreprocessor:
    def __init__(self, radius: int):
        self.radius = int(radius)
        self.atom_dict = defaultdict(lambda: len(self.atom_dict))
        self.bond_dict = defaultdict(lambda: len(self.bond_dict))
        self.fingerprint_dict = defaultdict(lambda: len(self.fingerprint_dict))
        self.edge_dict = defaultdict(lambda: len(self.edge_dict))

    def create_atoms(self, mol):
        atoms = [a.GetSymbol() for a in mol.GetAtoms()]
        for a in mol.GetAromaticAtoms():
            atoms[a.GetIdx()] = (atoms[a.GetIdx()], "aromatic")
        return np.array([self.atom_dict[a] for a in atoms])

    def create_ijbonddict(self, mol):
        i_jbond_dict = defaultdict(list)
        for b in mol.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            bond = self.bond_dict[str(b.GetBondType())]
            i_jbond_dict[i].append((j, bond))
            i_jbond_dict[j].append((i, bond))
        return i_jbond_dict

    def extract_fingerprints(self, atoms, i_jbond_dict):
        if len(atoms) == 1 or self.radius == 0:
            return np.array([self.fingerprint_dict[a] for a in atoms])

        nodes, i_jedge_dict = list(atoms), i_jbond_dict
        for _ in range(self.radius):
            fingerprints = [None] * len(nodes)
            for i in range(len(nodes)):
                neighbors = [(nodes[j], edge) for j, edge in i_jedge_dict.get(i, [])]
                fp = (nodes[i], tuple(sorted(neighbors)))
                fingerprints[i] = self.fingerprint_dict[fp]

            _i_jedge_dict = defaultdict(list)
            for i, j_edge in i_jedge_dict.items():
                for j, edge in j_edge:
                    both_side = tuple(sorted((fingerprints[i], fingerprints[j])))
                    new_edge = self.edge_dict[(both_side, edge)]
                    _i_jedge_dict[i].append((j, new_edge))

            nodes, i_jedge_dict = fingerprints, _i_jedge_dict

        return np.array(fingerprints)

    def create_adjacency(self, mol):
        return np.array(Chem.GetAdjacencyMatrix(mol))

    def process_smiles(self, smiles: str):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Failed to parse SMILES: {smiles}")
        mol = Chem.AddHs(mol)
        atoms = self.create_atoms(mol)
        bond_dict = self.create_ijbonddict(mol)
        fingerprints = self.extract_fingerprints(atoms, bond_dict)
        adjacency = self.create_adjacency(mol)
        return fingerprints, adjacency