import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from spbokn.physics import (
    Physics, boundary_loss, data_loss, pde_residual, prepare_boundary, relative_error,
    sampling_indicators,
)


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        self.phys = Physics(2.0, 0.4, 0.3, 1.5, (1., 1., 1., 2., 3.))
        self.points = torch.tensor([[0.1, 0.2, 0.3], [0.5, 0.25, 0.1]], dtype=torch.float64)

    def test_fully_developed_flow(self):
        def field(x):
            u = 1 - x[:, 2].square()
            p = -2 * self.phys.mu * x[:, 0]
            return torch.stack([u, u*0, u*0, p, 0*u+1], dim=1)

        residual = pde_residual(field, self.points, self.phys)
        torch.testing.assert_close(residual, torch.zeros_like(residual))

    def test_manufactured_solution_and_gradient(self):
        amplitude = torch.tensor(1., requires_grad=True, dtype=torch.float64)

        def field(x):
            return torch.cat([x.square(), x.sum(1, keepdim=True),
                              amplitude * x.square().sum(1, keepdim=True)], dim=1)

        x, phys = self.points, self.phys
        residual = pde_residual(field, x, phys)
        expected = torch.cat([
            2 * x.sum(1, keepdim=True),
            2 * phys.rho * x**3 + 1 - 2 * phys.mu,
            2 * (x**3).sum(1, keepdim=True) - 6 * phys.diffusivity,
        ], dim=1)
        torch.testing.assert_close(residual * x.new_tensor(phys.residual_scale), expected)
        residual.square().sum().backward()
        torch.testing.assert_close(amplitude.grad, 2 * residual[:, -1].square().sum())

    def test_legacy_dimensionless_equations(self):
        reynolds = 229.1451
        diffusion = 6.8675e-6
        density, speed, viscosity, c_range = 1000., .2, .001, 672.1 - 611.
        length = reynolds * viscosity / (density * speed)
        pressure = density * speed**2
        phys = Physics(density, viscosity, diffusion * speed * length, length,
                       (speed, speed, speed, pressure, c_range))

        def field(x):
            y = x / length
            return torch.cat([speed * y.square(), pressure * y.sum(1, keepdim=True) + 120.,
                              611. + c_range * y.square().sum(1, keepdim=True)], dim=1)

        x = self.points
        r = pde_residual(field, x * length, phys)
        expected = torch.cat([2 * x.sum(1, keepdim=True),
                              2 * x**3 + 1 - 2 / reynolds,
                              2 * (x**3).sum(1, keepdim=True) - 6 * diffusion], dim=1)
        torch.testing.assert_close(r, expected, atol=1e-12, rtol=1e-12)

    def test_transport_treats_velocity_as_given(self):
        u = self.points.new_tensor(3., requires_grad=True)
        c = self.points.new_tensor(2., requires_grad=True)

        def field(x):
            return torch.cat([u * x[:, :1], 0 * x, c * x[:, :1]], dim=1)

        r = pde_residual(field, self.points, self.phys)
        du, dc = torch.autograd.grad(r[:, 4].sum(), (u, c))
        torch.testing.assert_close(du, torch.zeros_like(du))
        torch.testing.assert_close(dc, u * self.points[:, 0].sum() / self.phys.residual_scale[-1])

    def test_indicators_and_errors(self):
        def first(x):
            return torch.cat([x, 0*x[:, :2]], dim=1)

        def second(x):
            return first(x) + x.new_tensor([0, 0, 0, 4, 0])

        x = self.points
        a, v = sampling_indicators([first, second], torch.tensor([0.25, 0.75]), x, self.phys)
        torch.testing.assert_close(a, torch.full_like(a, self.phys.length * np.sqrt(3)))
        torch.testing.assert_close(v, torch.full_like(v, 0.75))
        self.assertEqual(data_loss(first(x), second(x), self.phys).item(), 4.0)
        self.assertEqual(relative_error(first(x) * 2, first(x), self.phys).item(), 1.0)

    def test_explicit_boundary(self):
        task = SimpleNamespace(cond=[2.5])
        points = np.array([[0., 0., 0.], [1., 0., 0.]])
        data = dict(
            interior=points, inlet=points, inlet_velocity=[[1., 0., 0.], [3., 0., 0.]],
            inlet_weight=[1., 3.], membrane=points, spacer=points, spacer_normal=[[0., 0., 7.]]*2,
            left=points, right=points + [0., 1., 0.], c_in=0., c_m=0.,
            outlet=points, outlet_pressure=[0., 0.],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bc.npz"
            np.savez(path, **data)
            bc = prepare_boundary(task, path)
            np.testing.assert_allclose(bc.points["inlet_velocity"][:, 0], [1., 3.])
            np.testing.assert_allclose(bc.points["spacer_normal"][:, 2], 1.)
            data.pop("spacer_normal")
            np.savez(path, **data)
            with self.assertRaisesRegex(ValueError, "spacer_normal"):
                prepare_boundary(task, path)

        batch = bc.sample(2, np.random.default_rng(3), "cpu", dtype=torch.float64)
        slope = torch.tensor(2., requires_grad=True, dtype=torch.float64)

        def field(x):
            return torch.cat([0*x, 0*x[:, :1], slope*x[:, 2:]], dim=1)

        loss = boundary_loss(field, batch, self.phys)
        self.assertAlmostEqual(loss.item(), (1.0 + 9.0 + 2.0) / 10)
        loss.backward()
        self.assertAlmostEqual(slope.grad.item(), 0.2)

    def test_inferred_boundary_uses_only_descriptor_labels(self):
        x = np.array([[0., .2, .4], [.3, .6, 0.], [.4, 0., .5], [.1, .1, .1], [.6, .7, .8]])
        task = SimpleNamespace(x=x, lo=np.zeros(3), hi=np.ones(3), q=np.zeros((5, 5)),
                               cond=[.1], desc=np.array([3]), pool=np.arange(5))
        bc = prepare_boundary(task)
        np.testing.assert_equal(bc.points["spacer"], x[[3]])
        np.testing.assert_equal(bc.interior, x[[4]])
        np.testing.assert_equal(bc.points["right"], [[.4, 1., .5]])

    def test_normal_from_fluid_half_space(self):
        angle = np.arange(12) * np.pi / 6
        rings = []
        for z in (0.1, 0.3, 0.5, 0.7):
            r = np.sqrt(1.0 - z*z)
            rings.append(np.column_stack([r*np.cos(angle), r*np.sin(angle), np.full(12, z)]))
        x = np.vstack([np.zeros((1, 3)), *rings]) * 0.1 + 0.5
        task = SimpleNamespace(x=x, lo=np.zeros(3), hi=np.ones(3), q=np.zeros((len(x), 5)),
                               cond=[.1], desc=np.array([0]), pool=np.arange(len(x)))
        bc = prepare_boundary(task)
        np.testing.assert_allclose(np.abs(bc.points["spacer_normal"]), [[0., 0., 1.]], atol=1e-10)
