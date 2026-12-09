from itertools import permutations
from pathlib import Path
import sys
import unittest

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch_geometric.data import Batch, Data

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ranking_metrics import candidate_ranking
from run_experiment import NTSPredictor, VARIANTS, predictor_from_config


class RevisionMethodTests(unittest.TestCase):
    def test_variants_forward_backward_and_checkpoint(self):
        edge = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
        g = Data(node_indices=torch.arange(5), edge_index=edge, num_nodes=5)
        batch = Batch.from_data_list([Data(global_indices=torch.arange(3), edge_index=edge, num_nodes=3)])
        positions, topics = torch.zeros(3, dtype=torch.long), torch.tensor([2, 3, 4])
        degrees = torch.ones(5, 1)
        config = dict(embedding_dim=8, hidden_dim=8, out_dim=8, heads=2, dropout=0.,
                      pooling="candidate-attention", fusion="rich")
        self.assertIs(type(predictor_from_config(5, degrees, config)), NTSPredictor)
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                spec = dict(config, variant=variant)
                model = predictor_from_config(5, degrees, spec)
                def logits(m):
                    return m(*m.encode_pairs(batch, positions, topics, m.encode_gkn(g)))
                scores = logits(model)
                self.assertEqual(scores.shape, (3,))
                scores.sum().backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))
                other = predictor_from_config(5, degrees, spec)
                other.load_state_dict(model.state_dict(), strict=True)
                torch.testing.assert_close(logits(model.eval()), logits(other.eval()))
                if variant == "shared":
                    self.assertIs(model.lkn_gnn1, model.gkn_gnn1)

    def test_ties_against_exhaustive_orderings(self):
        y = np.array([0, 1, 0, 1, 1, 0])
        scores = np.array([3., 2., 2., 2., 1., 1.])
        obs = candidate_ranking(scores, y, (2, 9))
        discount = 1 / np.log2(np.arange(2, 4))
        expected = []
        for tie1 in permutations((1, 2, 3)):
            for tie2 in permutations((4, 5)):
                ordered = y[[0, *tie1, *tie2]]
                expected.append([ordered[:2].sum() / y.sum(), ordered[:2] @ discount / discount.sum(),
                                 1 / (1 + np.flatnonzero(ordered)[0])])
        np.testing.assert_allclose([obs["recall@2"], obs["ndcg@2"], obs["mrr"]], np.mean(expected, axis=0))
        self.assertEqual(obs["recall@9"], 1.)
        self.assertAlmostEqual(obs["ap"], average_precision_score(y, scores))
        self.assertAlmostEqual(obs["auc"], roc_auc_score(y, scores))

    def test_undefined_and_invalid_ranking_inputs(self):
        self.assertTrue(all(np.isnan(v) for v in candidate_ranking([1], [0]).values()))
        self.assertTrue(np.isnan(candidate_ranking([0], [1])["auc"]))
        for s, y in (([float("nan")], [1]), ([1, 2], [1]), ([1], [2])):
            with self.assertRaises(ValueError):
                candidate_ranking(s, y)
