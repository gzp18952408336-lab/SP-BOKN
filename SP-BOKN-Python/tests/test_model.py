import unittest

import torch

from spbokn.graph import GraphSelector, RelationAttention, task_edges
from spbokn.model import AdaptedModel, FrozenMixture, LocalOperator, ResidualNet


class FieldTests(unittest.TestCase):
    def test_nominal_architecture(self):
        op = LocalOperator()
        residual = ResidualNet()
        self.assertEqual(sum(p.numel() for p in op.parameters()), 51_717)
        self.assertEqual(sum(p.numel() for p in residual.parameters()), 22_405)
        x, c = torch.randn(4, 3), torch.randn(8)
        torch.testing.assert_close(op(x, c), op(x, c.expand(4, -1)))
        self.assertEqual(tuple(op(x, c).shape), (4, 5))

    def test_frozen_inheritance_and_zero_start(self):
        operators = [LocalOperator(8, 2) for _ in range(2)]
        scores = torch.tensor([0.2, 0.8], requires_grad=True)
        mixture = FrozenMixture(operators, scores)
        model = AdaptedModel(mixture, ResidualNet(8, 2))
        x, c = torch.randn(10, 3), torch.randn(1, 8)
        q, delta = model.parts(x, c)
        torch.testing.assert_close(q, 0.2 * operators[0](x, c) + 0.8 * operators[1](x, c))
        self.assertEqual(delta.count_nonzero().item(), 0)
        q.square().mean().backward()
        self.assertIsNone(scores.grad)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in mixture.parameters()))
        self.assertGreater(model.residual.net[-1].weight.grad.norm().item(), 0)
        with self.assertRaises(ValueError):
            FrozenMixture(operators, [-0.5, 1.5])
        with self.assertRaises(ValueError):
            FrozenMixture(operators, [0.5, 0.2])

    def test_spatial_derivatives_include_residual_input(self):
        torch.manual_seed(9)
        model = AdaptedModel(FrozenMixture([LocalOperator(8, 2)], [1.]), ResidualNet(8, 2)).double()
        with torch.no_grad():
            model.residual.net[-1].weight.normal_()
        x = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
        c = torch.randn(8, dtype=torch.float64)
        q = model(x, c)[:, 0]
        dx = torch.autograd.grad(q.sum(), x, create_graph=True)[0][:, 0]
        dxx = torch.autograd.grad(dx.sum(), x, create_graph=True)[0][:, 0]
        step = 1e-4
        shift = x.new_tensor([step, 0, 0])
        with torch.no_grad():
            plus, minus = model(x + shift, c)[:, 0], model(x - shift, c)[:, 0]
            torch.testing.assert_close(dx, (plus - minus) / (2 * step), atol=1e-8, rtol=1e-6)
            torch.testing.assert_close(dxx, (plus + minus - 2 * q) / step**2, atol=2e-7, rtol=1e-4)
        dxx.square().mean().backward()
        self.assertGreater(model.residual.net[0].weight.grad.norm().item(), 0)


class GraphTests(unittest.TestCase):
    def test_symmetric_nearest_neighbors(self):
        features = torch.tensor([[1., 0., 0.], [0.8, 0.6, 0.5], [0., 1., 1.]])
        links, attrs = task_edges(features, 2, 1)
        self.assertEqual(links.tolist(), [[0, 1, 1, 2], [1, 0, 2, 1]])
        torch.testing.assert_close(attrs[:, 0], torch.tensor([0.8, 0.8, 0.6, 0.6]))
        torch.testing.assert_close(attrs[:, 1], torch.full((4,), 0.5))
        self.assertEqual(task_edges(features[:1], 2, 20)[0].shape, (2, 0))

    def test_attention_is_per_receiver(self):
        relation = RelationAttention(4, 2, 2)
        with torch.no_grad():
            relation.attention.zero_()
            relation.value.weight.copy_(torch.eye(4))
        source = torch.randn(3, 4)
        target = torch.randn(3, 4)
        links = torch.tensor([[0, 1, 2], [0, 0, 1]])
        actual = relation(source, target, links, torch.zeros(3, 2))
        expected = torch.stack((source[:2].mean(0), source[2], torch.zeros(4)))
        torch.testing.assert_close(actual, expected)

    def test_graph_heads_follow_candidate_order(self):
        torch.manual_seed(42)
        graph = GraphSelector(6, width=8, heads=2)
        tasks, operators = torch.randn(4, 14), torch.randn(2, 11)
        links = torch.tensor([[0, 1, 2, 3, 3], [1, 0, 0, 0, 1]])
        attrs = torch.randn(5, 5)
        attrs[-2:, 1:] = 0
        alpha, beta = graph(tasks, operators, links, attrs, 2, 2)
        self.assertTrue(((beta >= 0) & (beta <= 1)).all())
        torch.testing.assert_close(alpha.sum(), torch.tensor(1.))
        order = [0, 1, 2, 4, 3]
        a_rev, b_rev = graph(tasks, operators, links[:, order], attrs[order], 2, 2)
        torch.testing.assert_close(alpha.flip(0), a_rev)
        torch.testing.assert_close(beta.flip(0), b_rev)
        (-alpha[0].log() + beta.square().sum()).backward()
        for p in graph.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_single_candidate(self):
        graph = GraphSelector(4, width=8, heads=2)
        alpha, beta = graph(torch.randn(1, 12), torch.randn(1, 9),
                            torch.tensor([[0], [0]]), torch.zeros(1, 5), 20, 1)
        torch.testing.assert_close(alpha, torch.ones(1))
        self.assertEqual(beta.shape, alpha.shape)


if __name__ == "__main__":
    unittest.main()
