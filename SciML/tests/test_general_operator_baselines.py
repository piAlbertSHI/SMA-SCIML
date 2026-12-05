from __future__ import annotations

import unittest

import torch

from SciML.models.operators.general_baselines import (
    GraphNeuralOperator,
    PointDeepONet,
    PointOperatorConfig,
    RegularGridFNO,
    RegularGridPointAdapter,
)


class GeneralOperatorBaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20261204)
        self.config = PointOperatorConfig(
            spatial_dim=2,
            input_channels=2,
            output_channels=2,
            parameter_dim=1,
            control_dim=1,
            boundary_dim=1,
            width=16,
            rank=8,
            fourier_bands=2,
            graph_layers=1,
            nearest_nodes=5,
        )
        self.batch = 2
        self.nodes = 13
        self.coordinates = torch.rand(self.batch, self.nodes, 2)
        self.fields = torch.rand(self.batch, self.nodes, 2)
        self.mask = torch.ones(self.batch, self.nodes, dtype=torch.bool)
        self.mask[1, -4:] = False
        self.weights = torch.where(self.mask, torch.rand(self.batch, self.nodes) + 0.1, 0.0)
        self.boundary = torch.rand(self.batch, self.nodes, 1)
        self.query_coordinates = torch.rand(self.batch, 7, 2)
        self.query_boundary = torch.rand(self.batch, 7, 1)
        self.times = torch.tensor([0.1, 0.4, 1.0])
        self.controls = torch.rand(self.batch, 3, 1)
        self.events = torch.tensor([[-1, 0, 1], [-1, -1, 2]])
        self.parameters = torch.rand(self.batch, 1)

    def test_deeponet_variable_point_input(self) -> None:
        model = PointDeepONet(self.config)
        result = model(
            self.coordinates, self.fields, self.query_coordinates, self.times,
            parameters=self.parameters, controls=self.controls, events=self.events,
            input_weights=self.weights, input_mask=self.mask,
            input_boundary=self.boundary, query_boundary=self.query_boundary,
        )
        self.assertEqual(tuple(result.shape), (self.batch, 3, 7, 2))
        self.assertTrue(torch.isfinite(result).all())

    def test_graph_operator_variable_point_mesh_input(self) -> None:
        model = GraphNeuralOperator(self.config)
        result = model(
            self.coordinates, self.fields, self.query_coordinates, self.times,
            parameters=self.parameters, controls=self.controls, events=self.events,
            input_weights=self.weights, input_mask=self.mask,
            input_boundary=self.boundary, query_boundary=self.query_boundary,
        )
        self.assertEqual(tuple(result.shape), (self.batch, 3, 7, 2))
        self.assertTrue(torch.isfinite(result).all())
        result.square().mean().backward()
        self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                            for parameter in model.parameters()))

    def test_grid_fno_runs_on_one_and_two_dimensional_domains(self) -> None:
        for spatial_dim, shape, input_channels, output_channels in (
            (1, (17,), 1, 1),
            (2, (10, 12), 2, 2),
        ):
            model = RegularGridFNO(
                spatial_dim=spatial_dim,
                input_channels=input_channels,
                output_channels=output_channels,
                control_dim=1,
                parameter_dim=1,
                event_types=4,
                width=16,
                modes=4,
                layers=2,
                fourier_bands=2,
            )
            grid = torch.rand(self.batch, input_channels, *shape)
            result = model(
                grid, self.times, controls=self.controls,
                events=self.events, parameters=self.parameters,
            )
            self.assertEqual(tuple(result.shape), (self.batch, 3, output_channels, *shape))
            self.assertTrue(torch.isfinite(result).all())
            result.square().mean().backward()
            self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                                for parameter in model.parameters()))

    def test_point_grid_adapter_rasterizes_and_samples_linear_fields(self) -> None:
        cases = (
            (RegularGridPointAdapter((17,), ((-1.0, 1.0),), neighbors=4), 1),
            (RegularGridPointAdapter((9, 13), ((-1.0, 1.0), (-2.0, 2.0)), neighbors=4), 2),
        )
        for adapter, spatial_dim in cases:
            coordinates = adapter.grid_coordinates(torch.zeros((), dtype=torch.float32))
            if spatial_dim == 1:
                values = 3.0 * coordinates[:, :1] + 1.0
                queries = torch.tensor([[-0.73], [-0.2], [0.17], [0.81]])
                expected = 3.0 * queries + 1.0
            else:
                values = coordinates[:, :1] + 2.0 * coordinates[:, 1:2]
                queries = torch.tensor([[-0.71, -1.3], [-0.1, 0.4], [0.63, 1.6]])
                expected = queries[:, :1] + 2.0 * queries[:, 1:2]
            fields = values.unsqueeze(0).requires_grad_()
            grid = adapter.rasterize(coordinates, fields)
            prediction = adapter.sample(grid.unsqueeze(1), queries)
            self.assertEqual(tuple(prediction.shape), (1, 1, len(queries), 1))
            torch.testing.assert_close(prediction[0, 0], expected, rtol=1e-5, atol=1e-6)
            prediction.square().mean().backward()
            self.assertIsNotNone(fields.grad)
            self.assertTrue(torch.isfinite(fields.grad).all())

    def test_point_grid_adapter_ignores_padded_nonfinite_points(self) -> None:
        adapter = RegularGridPointAdapter((11, 9), ((0.0, 1.0), (0.0, 1.0)), neighbors=3)
        coordinates = torch.tensor([
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [float("nan"), float("nan")]],
        ])
        fields = torch.tensor([[[0.0], [1.0], [2.0], [3.0], [float("nan")]]])
        mask = torch.tensor([[True, True, True, True, False]])
        grid = adapter.rasterize(coordinates, fields, input_mask=mask)
        self.assertTrue(torch.isfinite(grid).all())
        queries = torch.tensor([[0.5, 0.5]])
        sampled = adapter.sample(grid.unsqueeze(1), queries)
        self.assertTrue(torch.isfinite(sampled).all())

    def test_point_adapter_bridges_the_shared_fno_interface(self) -> None:
        adapter = RegularGridPointAdapter((12, 10), ((0.0, 1.0), (0.0, 1.0)), neighbors=4)
        fno = RegularGridFNO(
            spatial_dim=2, input_channels=1, output_channels=1,
            width=8, modes=3, layers=1, fourier_bands=1,
        )
        dense_coordinates = adapter.grid_coordinates(torch.zeros((), dtype=torch.float32))
        selected = torch.tensor([0, 7, 15, 28, 39, 47, 63, 74, 89, 101, 117])
        input_coordinates = dense_coordinates[selected]
        input_fields = (input_coordinates[:, :1] + input_coordinates[:, 1:2]).unsqueeze(0)
        query_coordinates = dense_coordinates[torch.tensor([11, 22, 55, 90])]
        query_times = torch.tensor([0.25, 0.8])
        grid_input = adapter.rasterize(input_coordinates, input_fields)
        grid_output = fno(grid_input, query_times)
        point_output = adapter.sample(grid_output, query_coordinates)
        self.assertEqual(tuple(point_output.shape), (1, 2, 4, 1))
        self.assertTrue(torch.isfinite(point_output).all())


if __name__ == "__main__":
    unittest.main()

