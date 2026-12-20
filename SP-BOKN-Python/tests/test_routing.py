import unittest

import numpy as np
import torch

from spbokn.config import Settings
from spbokn.graph import GraphSelector
from spbokn.routing import fit_graph, make_input, predict, reference_alpha
from spbokn.spectral import distances


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.z = np.array([[1., 0.], [0.8, 0.6], [0., 1.], [0.6, 0.8], [0.7, 0.7]])
        self.d = distances(self.z)
        self.c = np.arange(40).reshape(5, 8) / 40
        self.banks = [
            {"anchor": 0, "members": [0, 1], "records": [
                {"task": 1, "gain": 0., "cost": 2., "error": 0.1}]},
            {"anchor": 2, "members": [2], "records": [
                {"task": 2, "gain": -0.5, "cost": 4., "error": 0.2}]},
        ]

    def inputs(self):
        return make_input(self.z, self.c, self.d, [2, 0, 1], self.banks, 3, [1, 0])

    def test_candidate_order_and_masks(self):
        data = self.inputs()
        self.assertEqual(data["n_candidates"], 2)
        self.assertEqual(data["links"].tolist(), [[1, 2, 0, 3, 3], [0, 0, 1, 1, 0]])
        torch.testing.assert_close(data["task_features"][-1, :2], torch.tensor([0.6, 0.8]))
        attrs = data["edge_attr"]
        torch.testing.assert_close(attrs[0, 1:], torch.zeros(4))
        torch.testing.assert_close(attrs[1, 1:], torch.tensor([0., 0.5, 1., 1.]))
        torch.testing.assert_close(attrs[2, 1:], torch.tensor([-1., 1., 1., 1.]))
        torch.testing.assert_close(attrs[-2:, 1:], torch.zeros(2, 4))
        torch.testing.assert_close(attrs[-2:, 0], torch.tensor([0.8, 0.6]))
        torch.testing.assert_close(data["operator_features"][0, -5:],
                                   torch.tensor([2 / 3, 0.1, 0.1, 0.5, 0.]))

    def test_held_out_and_future_records_cannot_change_graph(self):
        before = self.inputs()
        for i in [3, 4]:
            self.banks[0]["members"].append(i)
            self.banks[0]["records"].append(
                {"task": i, "gain": 1000., "cost": 5000., "error": 3.})
        after = self.inputs()
        for key in before:
            torch.testing.assert_close(before[key], after[key])
        self.banks[0]["anchor"] = 3
        with self.assertRaises(ValueError):
            self.inputs()

    def test_mixture_target(self):
        truth = torch.ones(3, 5)
        pred = torch.stack((truth * 0.25, truth * 1.25))
        alpha = reference_alpha(pred, truth, [0., 0.], 0.)
        torch.testing.assert_close(alpha, torch.tensor([0.25, 0.75]), atol=1e-6, rtol=1e-6)
        equal = torch.stack((truth, truth))
        cheap = reference_alpha(equal, truth, [1., 0.], 0.1)
        torch.testing.assert_close(cheap, torch.tensor([0., 1.]), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(reference_alpha(equal[:1], truth, [1.], 0.), torch.ones(1))
        with self.assertRaises(ValueError):
            reference_alpha(pred, torch.zeros_like(truth), [1., 1.], 0.)

    def test_graph_supervision_and_freezing(self):
        torch.manual_seed(8)
        cfg = Settings(graph_lr=0.01)
        graph = GraphSelector(2, width=8, heads=2).double()
        inputs = self.inputs()
        a, b = predict(graph, inputs, cfg)
        self.assertFalse(a.requires_grad or b.requires_grad)
        samples = [(inputs, torch.tensor([0., 1.]), torch.tensor([0., 0.75]))]
        start = fit_graph(graph, samples, cfg, 1)
        end = fit_graph(graph, samples, cfg, 5)
        self.assertLess(end, start)
        self.assertFalse(graph.training)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in graph.parameters()))


if __name__ == "__main__":
    unittest.main()
