from __future__ import annotations

import unittest

import torch

from SciML.models.operators.hro_general import (
    HROGeneralConfig,
    HROGeneralOperator,
    make_hro_general_config,
)


class HROGeneralOperatorTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(241204)
        self.config = HROGeneralConfig(
            spatial_dim=2,
            input_channels=2,
            output_channels=2,
            parameter_dim=3,
            control_dim=2,
            boundary_dim=1,
            width=16,
            latent_tokens=5,
            attention_heads=4,
            attention_layers=1,
            fourier_bands=3,
            event_types=3,
            local_graph_layers=1,
        )
        self.model = HROGeneralOperator(self.config)
        self.batch = 2
        self.nodes = 13
        self.coordinates = torch.rand(self.batch, self.nodes, 2)
        self.fields = torch.rand(self.batch, self.nodes, 2)
        self.boundary = torch.randint(0, 2, (self.batch, self.nodes, 1)).float()
        self.weights = torch.rand(self.batch, self.nodes) + 0.1
        self.parameters = torch.rand(self.batch, 3)
        self.times = torch.tensor([0.0, 0.07, 0.31, 0.8])
        self.controls = torch.rand(self.batch, len(self.times), 2)
        self.events = torch.tensor([[-1, 0, -1, 1], [-1, -1, 2, -1]])

    def test_arbitrary_query_grid_and_batched_mesh_edges(self) -> None:
        query_coordinates = torch.rand(self.batch, 9, 2)
        query_boundary = torch.randint(0, 2, (self.batch, 9, 1)).float()
        base_edges = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
                                   [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]])
        edges = base_edges.unsqueeze(0).expand(self.batch, -1, -1)
        prediction = self.model(
            self.coordinates,
            self.fields,
            query_coordinates,
            self.times,
            parameters=self.parameters,
            controls=self.controls,
            events=self.events,
            input_weights=self.weights,
            input_boundary=self.boundary,
            query_boundary=query_boundary,
            edge_index=edges,
        )
        self.assertEqual(tuple(prediction.shape), (self.batch, len(self.times), 9, 2))
        self.assertTrue(torch.isfinite(prediction).all())

    def test_input_permutation_invariance_without_mesh_edges(self) -> None:
        query_coordinates = torch.rand(self.batch, 7, 2)
        reference = self.model(
            self.coordinates, self.fields, query_coordinates, self.times,
            parameters=self.parameters, controls=self.controls, events=self.events,
            input_weights=self.weights, input_boundary=self.boundary,
        )
        permutation = torch.randperm(self.nodes)
        permuted = self.model(
            self.coordinates[:, permutation], self.fields[:, permutation], query_coordinates,
            self.times, parameters=self.parameters, controls=self.controls, events=self.events,
            input_weights=self.weights[:, permutation], input_boundary=self.boundary[:, permutation],
        )
        torch.testing.assert_close(reference, permuted, rtol=1e-5, atol=1e-6)

    def test_event_conditioning_and_aligned_initial_value(self) -> None:
        no_events = torch.full_like(self.events, -1)
        reference = self.model(
            self.coordinates, self.fields, self.coordinates, self.times,
            parameters=self.parameters, controls=self.controls, events=no_events,
            input_weights=self.weights, input_boundary=self.boundary,
            preserve_aligned_initial=True,
        )
        changed = self.model(
            self.coordinates, self.fields, self.coordinates, self.times,
            parameters=self.parameters, controls=self.controls, events=self.events,
            input_weights=self.weights, input_boundary=self.boundary,
            preserve_aligned_initial=True,
        )
        torch.testing.assert_close(reference[:, 0], self.fields, rtol=0, atol=0)
        torch.testing.assert_close(changed[:, 0], self.fields, rtol=0, atol=0)
        self.assertGreater(torch.max(torch.abs(reference[:, 2:] - changed[:, 2:])).item(), 1e-7)

    def test_initial_identity_must_be_requested_explicitly(self) -> None:
        prediction = self.model(
            self.coordinates, self.fields, self.coordinates, self.times[:1],
            parameters=self.parameters, controls=self.controls[:, :1],
            input_weights=self.weights, input_boundary=self.boundary,
        )
        self.assertGreater(torch.max(torch.abs(prediction[:, 0] - self.fields)).item(), 1e-7)

    def test_backward_has_finite_gradients(self) -> None:
        query_coordinates = torch.rand(self.batch, 6, 2)
        edges = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
                              [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]])
        prediction = self.model(
            self.coordinates, self.fields, query_coordinates, self.times,
            parameters=self.parameters, controls=self.controls, events=self.events,
            input_weights=self.weights, input_boundary=self.boundary, edge_index=edges,
        )
        prediction.square().mean().backward()
        gradients = [parameter.grad for parameter in self.model.parameters() if parameter.requires_grad]
        self.assertTrue(gradients)
        self.assertTrue(all(gradient is not None and torch.isfinite(gradient).all()
                            for gradient in gradients))

    def test_shape_validation_rejects_invalid_event_ids(self) -> None:
        invalid_events = self.events.clone()
        invalid_events[0, 0] = self.config.event_types
        with self.assertRaisesRegex(ValueError, "event IDs"):
            self.model(
                self.coordinates, self.fields, self.coordinates, self.times,
                parameters=self.parameters, controls=self.controls, events=invalid_events,
                input_weights=self.weights, input_boundary=self.boundary,
            )

    def test_screened_architecture_variants_forward_and_backward(self) -> None:
        query_coordinates = torch.rand(self.batch, 7, 2)
        base_edges = torch.stack((
            torch.arange(self.nodes - 1), torch.arange(1, self.nodes)
        ))
        variants = (
            ("capacity_direct_time", False),
            ("capacity_local_skip", False),
            ("capacity_local_relative", False),
            ("capacity_local_field", False),
            ("capacity_local_skip_field", False),
            ("capacity_local_skip_field_wide_stencil", False),
            ("capacity_local_skip_field_wider_stencil", False),
            ("capacity_direct_time_local_skip_field", True),
            ("capacity_local_skip_field_time_gate", True),
            ("capacity_local_skip_field_residual", True),
            ("capacity_local_output", False),
            ("capacity_local_fourier_field", False),
            ("capacity_transient_residual", True),
        )
        for variant, transient in variants:
            with self.subTest(variant=variant):
                config = make_hro_general_config(
                    spatial_dim=2,
                    input_channels=2,
                    output_channels=2,
                    variant=variant,
                    transient=transient,
                    parameter_dim=3,
                    control_dim=2,
                    boundary_dim=1,
                )
                model = HROGeneralOperator(config)
                prediction = model(
                    self.coordinates,
                    self.fields,
                    query_coordinates,
                    self.times,
                    parameters=self.parameters,
                    controls=self.controls,
                    events=self.events,
                    input_weights=self.weights,
                    input_boundary=self.boundary,
                    query_boundary=torch.randint(0, 2, (self.batch, 7, 1)).float(),
                    edge_index=base_edges,
                )
                self.assertEqual(tuple(prediction.shape), (self.batch, len(self.times), 7, 2))
                self.assertTrue(torch.isfinite(prediction).all())
                prediction.square().mean().backward()
                gradients = [p.grad for p in model.parameters() if p.requires_grad]
                self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))

    def test_transient_residual_is_zero_at_time_zero(self) -> None:
        config = make_hro_general_config(
            spatial_dim=2,
            input_channels=2,
            output_channels=2,
            variant="capacity_transient_residual",
            transient=True,
        )
        model = HROGeneralOperator(config)
        prediction = model(
            self.coordinates,
            self.fields,
            self.coordinates,
            torch.tensor([0.0, 0.3]),
        )
        torch.testing.assert_close(
            prediction[:, 0], torch.zeros_like(prediction[:, 0]), rtol=0, atol=0
        )


if __name__ == "__main__":
    unittest.main()

