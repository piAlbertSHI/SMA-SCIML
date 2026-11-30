import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from SciML.models.v12.learning_historical_rollout import HistoricalModel, mask
from SciML.models.v13.hierarchical_operator import HierarchicalStateOperator, OperatorConfig, joint_loss

ROOT=Path(__file__).resolve().parents[2]


class HierarchicalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
        base=HistoricalModel.load(ROOT/'checkpoints/historical-rollout-r1/s20260910/model.pt')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            cls.model=HierarchicalStateOperator(base,OperatorConfig(width=32,attention_heads=4,latent_tokens=4,attention_layers=1,memory_size=48,query_chunk=7))
            cls.model.eval()
        with np.load(ROOT/'data/historical12_state.npz',allow_pickle=False) as d:
            ci=int(np.flatnonzero(d['split']=='train')[0]);use=d['case_index']==ci
            cls.initial=torch.tensor(d['initial'][ci:ci+1]);cls.control=torch.tensor(d['control'][ci:ci+1])
            cls.before=torch.tensor(d['before'][use]);cls.truth=torch.tensor(d['after'][use])[None]
        cls.times=torch.tensor([0.,.3,1.],dtype=torch.float64)
        cls.positions=torch.tensor([0.,.1,.4,.8,1.],dtype=torch.float64)

    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_all_stage_masks_and_projection(self):
        for stage in range(1,6):
            x=self.before[stage-1:stage]
            out=self.model.step(x,self.control,stage)['state']
            np.testing.assert_allclose(out.detach().numpy()[:,~mask(stage)],x.numpy()[:,~mask(stage)],atol=1e-12,rtol=0)
            self.assertTrue(torch.equal(out[:,[0,50,101]],torch.zeros(1,3,dtype=out.dtype)))
            self.assertTrue(torch.all((out[:,153:204]>=0)&(out[:,153:204]<=1)))
            torch.testing.assert_close(out[:,414:],-out[:,414:].flip(-1),rtol=0,atol=0)

    def test_hard_initial_value_and_chunk_equivalence(self):
        x=self.before[1:2]
        out=self.model.step(x,self.control,2,times=self.times,positions=self.positions)
        from SciML.models.v12.learning_coordinate_operator import interpolate
        initial=interpolate(self.model.initial_fields(x,2),self.model.decoder.grid,self.positions)
        torch.testing.assert_close(out['field'][:,:,0],initial,rtol=0,atol=0)
        single=self.model.decoder(out['latent'],self.model.initial_fields(x,2),self.times[1:2],self.positions)
        torch.testing.assert_close(out['field'][:,:,1:2],single,rtol=1e-12,atol=1e-12)

    def test_cross_step_field_gradient_reaches_earlier_state_and_memory(self):
        first=self.model.step(self.initial,self.control,1)
        later=self.model.step(first['state'],self.control,2,first['memory'],times=self.times,positions=self.positions)
        loss=later['field'][:,:,1:].square().mean()
        gradients=torch.autograd.grad(loss,(first['state'],first['memory']))
        for g in gradients:
            self.assertTrue(torch.isfinite(g).all());self.assertGreater(float(g.abs().max()),1e-10)

    def test_causal_prefix_and_learned_restart(self):
        with torch.no_grad():
            one=self.model(self.initial,self.control,1)
            two=self.model(self.initial,self.control,2)
        torch.testing.assert_close(one['states'],two['states'][:,:4],rtol=0,atol=0)
        self.assertEqual(two['keys'],[(1,1),(1,2),(1,3),(1,4),(1,5),(2,1),(2,2),(2,3),(2,4)])
        fresh=self.model.step(two['states'][:,3],self.control,5)['state']
        self.assertGreater(float((fresh-two['states'][:,4]).abs().max().detach()),1e-10)

    def test_checkpoint_is_self_contained_and_exact(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'model.pt';self.model.save(path,metadata={'status':'unit_contract_only'})
            loaded=HierarchicalStateOperator.load(path)
            with torch.no_grad():
                a=self.model(self.initial,self.control,1,times=self.times,positions=self.positions)
                b=loaded(self.initial,self.control,1,times=self.times,positions=self.positions)
            for k in ('states','fields','final_memory'):torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
            with self.assertRaises(FileExistsError):self.model.save(path)

    def test_material_context_is_explicit_and_checkpoint_replayable(self):
        base = HistoricalModel.load(ROOT/'checkpoints/historical-rollout-r1/s20260910/model.pt')
        config = OperatorConfig(width=32, attention_heads=4, latent_tokens=4,
                                attention_layers=1, memory_size=48,
                                query_chunk=7, material_context=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            model = HierarchicalStateOperator(base, config)
        model.eval()
        material_features = torch.tensor([[1., 0.]], dtype=torch.float64)
        with self.assertRaises(ValueError):
            model(self.initial, self.control, 1,
                  times=self.times, positions=self.positions)
        with torch.no_grad():
            result = model(self.initial, self.control, 1,
                           times=self.times, positions=self.positions,
                           material_features=material_features)
        self.assertEqual(tuple(result['fields'].shape),
                         (1, 2, 2, len(self.times), len(self.positions)))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'material_context.pt'
            model.save(path, metadata={'status':'unit_contract_only'})
            loaded = HierarchicalStateOperator.load(path)
            with torch.no_grad():
                replay = loaded(self.initial, self.control, 1,
                                times=self.times, positions=self.positions,
                                material_features=material_features)
            for key in ('states','fields','final_memory'):
                torch.testing.assert_close(result[key], replay[key], rtol=0, atol=0)

    def test_channel_separated_decoder_has_two_self_contained_heads(self):
        base = HistoricalModel.load(ROOT/'checkpoints/historical-rollout-r1/s20260910/model.pt')
        config = OperatorConfig(width=32, attention_heads=4, latent_tokens=4,
                                attention_layers=1, memory_size=48,
                                query_chunk=7, decoder_channel_heads=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            model = HierarchicalStateOperator(base, config)
        model.eval()
        self.assertTrue(hasattr(model.decoder, 'output_heads'))
        self.assertEqual(len(model.decoder.output_heads), 2)
        with torch.no_grad():
            result = model(self.initial, self.control, 1,
                           times=self.times, positions=self.positions)
        self.assertEqual(tuple(result['fields'].shape),
                         (1, 2, 2, len(self.times), len(self.positions)))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'channel_heads.pt'
            model.save(path, metadata={'status':'unit_contract_only'})
            loaded = HierarchicalStateOperator.load(path)
            with torch.no_grad():
                replay = loaded(self.initial, self.control, 1,
                                times=self.times, positions=self.positions)
            for key in ('states', 'fields', 'final_memory'):
                torch.testing.assert_close(result[key], replay[key], rtol=0, atol=0)

    def test_fluid_only_decoder_head_preserves_sma_shared_path(self):
        base = HistoricalModel.load(ROOT/'checkpoints/historical-rollout-r1/s20260910/model.pt')
        config = OperatorConfig(width=32, attention_heads=4, latent_tokens=4,
                                attention_layers=1, memory_size=48,
                                query_chunk=7, decoder_fluid_head=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(23)
            model = HierarchicalStateOperator(base, config)
        model.eval()
        self.assertTrue(hasattr(model.decoder, 'fluid_output'))
        self.assertFalse(hasattr(model.decoder, 'output_heads'))
        with torch.no_grad():
            result = model(self.initial, self.control, 1,
                           times=self.times, positions=self.positions)
        self.assertEqual(tuple(result['fields'].shape),
                         (1, 2, 2, len(self.times), len(self.positions)))
        with self.assertRaises(ValueError):
            OperatorConfig(decoder_channel_heads=True, decoder_fluid_head=True)

    def test_fluid_residual_head_starts_from_shared_fluid_output(self):
        base = HistoricalModel.load(ROOT/'checkpoints/historical-rollout-r1/s20260910/model.pt')
        config = OperatorConfig(width=32, attention_heads=4, latent_tokens=4,
                                attention_layers=1, memory_size=48,
                                query_chunk=7, decoder_fluid_residual_head=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(29)
            model = HierarchicalStateOperator(base, config)
        model.eval()
        self.assertTrue(torch.equal(model.decoder.fluid_residual_output[-1].weight,
                                    torch.zeros_like(model.decoder.fluid_residual_output[-1].weight)))
        self.assertTrue(torch.equal(model.decoder.fluid_residual_output[-1].bias,
                                    torch.zeros_like(model.decoder.fluid_residual_output[-1].bias)))
        with torch.no_grad():
            result = model(self.initial, self.control, 1,
                           times=self.times, positions=self.positions)
        self.assertEqual(tuple(result['fields'].shape),
                         (1, 2, 2, len(self.times), len(self.positions)))
        with self.assertRaises(ValueError):
            OperatorConfig(decoder_fluid_residual_head=True,
                            decoder_fluid_residual_scale=0.0)

    def test_fluid_stage_heads_use_exchange_stage_specific_paths(self):
        base = HistoricalModel.load(ROOT/'checkpoints/historical-rollout-r1/s20260910/model.pt')
        config = OperatorConfig(width=32, attention_heads=4, latent_tokens=4,
                                attention_layers=1, memory_size=48,
                                query_chunk=7, decoder_fluid_stage_heads=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(41)
            model = HierarchicalStateOperator(base, config)
        model.eval()
        self.assertEqual(len(model.decoder.fluid_stage_outputs), 2)
        with torch.no_grad():
            stage2 = model.step(self.before[1:2], self.control, 2,
                                times=self.times, positions=self.positions)
            stage4 = model.step(self.before[3:4], self.control, 4,
                                times=self.times, positions=self.positions)
        self.assertEqual(tuple(stage2['field'].shape),
                         (1, 2, len(self.times), len(self.positions)))
        self.assertEqual(tuple(stage4['field'].shape),
                         (1, 2, len(self.times), len(self.positions)))
        with self.assertRaises(ValueError):
            model.decoder(stage2['latent'], model.initial_fields(self.before[1:2], 2),
                          self.times, self.positions)

    def test_fluid_stage_residual_heads_start_at_shared_path(self):
        base = HistoricalModel.load(ROOT/'checkpoints/historical-rollout-r1/s20260910/model.pt')
        config = OperatorConfig(width=32, attention_heads=4, latent_tokens=4,
                                attention_layers=1, memory_size=48,
                                query_chunk=7, decoder_fluid_stage_residual_head=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(43)
            model = HierarchicalStateOperator(base, config)
        model.eval()
        for head in model.decoder.fluid_stage_residual_outputs:
            self.assertTrue(torch.equal(head[-1].weight, torch.zeros_like(head[-1].weight)))
            self.assertTrue(torch.equal(head[-1].bias, torch.zeros_like(head[-1].bias)))
        with torch.no_grad():
            result = model.step(self.before[1:2], self.control, 2,
                                times=self.times, positions=self.positions)
        self.assertEqual(tuple(result['field'].shape),
                         (1, 2, len(self.times), len(self.positions)))

    def test_material_fluid_stage_residual_heads_require_material_and_start_at_shared_path(self):
        base = HistoricalModel.load(ROOT/'checkpoints/historical-rollout-r1/s20260910/model.pt')
        config = OperatorConfig(width=32, attention_heads=4, latent_tokens=4,
                                attention_layers=1, memory_size=48,
                                query_chunk=7, decoder_material_fluid_stage_residual_head=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(44)
            model = HierarchicalStateOperator(base, config)
        model.eval()
        for head in model.decoder.material_fluid_stage_residual_outputs:
            self.assertTrue(torch.equal(head[-1].weight, torch.zeros_like(head[-1].weight)))
            self.assertTrue(torch.equal(head[-1].bias, torch.zeros_like(head[-1].bias)))
        material_features = torch.tensor([[1., 0.]], dtype=torch.float64)
        with self.assertRaises(ValueError):
            model.step(self.before[3:4], self.control, 4,
                       times=self.times, positions=self.positions)
        with torch.no_grad():
            result = model.step(self.before[3:4], self.control, 4,
                                times=self.times, positions=self.positions,
                                material_features=material_features)
        self.assertEqual(tuple(result['field'].shape),
                         (1, 2, len(self.times), len(self.positions)))

    def test_material_expert_stage_residual_heads_require_material_and_start_at_shared_path(self):
        base = HistoricalModel.load(ROOT/'checkpoints/historical-rollout-r1/s20260910/model.pt')
        config = OperatorConfig(width=32, attention_heads=4, latent_tokens=4,
                                attention_layers=1, memory_size=48,
                                query_chunk=7, decoder_material_fluid_stage_expert_residual_head=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(45)
            model = HierarchicalStateOperator(base, config)
        model.eval()
        for stage_heads in model.decoder.material_fluid_stage_expert_residual_outputs:
            for head in stage_heads:
                self.assertTrue(torch.equal(head[-1].weight, torch.zeros_like(head[-1].weight)))
                self.assertTrue(torch.equal(head[-1].bias, torch.zeros_like(head[-1].bias)))
        material_features = torch.tensor([[1., 0.]], dtype=torch.float64)
        with self.assertRaises(ValueError):
            model.step(self.before[3:4], self.control, 4,
                       times=self.times, positions=self.positions)
        with torch.no_grad():
            result = model.step(self.before[3:4], self.control, 4,
                                times=self.times, positions=self.positions,
                                material_features=material_features)
        self.assertEqual(tuple(result['field'].shape),
                         (1, 2, len(self.times), len(self.positions)))

    def test_material_solid_expert_stage_residual_head_isolated_and_zero_initialized(self):
        base = HistoricalModel.load(ROOT/'checkpoints/historical-rollout-r1/s20260910/model.pt')
        config = OperatorConfig(width=32, attention_heads=4, latent_tokens=4,
                                attention_layers=1, memory_size=48,
                                query_chunk=7, decoder_material_solid_stage_expert_residual_head=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(46)
            model = HierarchicalStateOperator(base, config)
        model.eval()
        for stage_heads in model.decoder.material_solid_stage_expert_residual_outputs:
            for head in stage_heads:
                self.assertTrue(torch.equal(head[-1].weight, torch.zeros_like(head[-1].weight)))
                self.assertTrue(torch.equal(head[-1].bias, torch.zeros_like(head[-1].bias)))
        parameter_1 = torch.tensor([[1., 0.]], dtype=torch.float64)
        parameter_2 = torch.tensor([[0., 1.]], dtype=torch.float64)
        with self.assertRaises(ValueError):
            model.step(self.before[3:4], self.control, 4,
                       times=self.times, positions=self.positions)
        with torch.no_grad():
            first = model.step(self.before[3:4], self.control, 4,
                               times=self.times, positions=self.positions,
                               material_features=parameter_1)
            second = model.step(self.before[3:4], self.control, 4,
                                times=self.times, positions=self.positions,
                                material_features=parameter_2)
        self.assertEqual(tuple(first['field'].shape),
                         (1, 2, len(self.times), len(self.positions)))
        torch.testing.assert_close(first['field'][:, 1], second['field'][:, 1], rtol=0, atol=0)

    def test_material_solid_experts_support_a_third_parameter_set(self):
        base = HistoricalModel.load(ROOT/'checkpoints/historical-rollout-r1/s20260910/model.pt')
        config = OperatorConfig(width=32, attention_heads=4, latent_tokens=4,
                                attention_layers=1, memory_size=48,
                                query_chunk=7, material_context_dim=3,
                                decoder_material_solid_stage_expert_residual_head=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(47)
            model = HierarchicalStateOperator(base, config)
        model.eval()
        self.assertEqual(len(model.decoder.material_solid_stage_expert_residual_outputs[1]), 3)
        parameter_3 = torch.tensor([[0., 0., 1.]], dtype=torch.float64)
        with torch.no_grad():
            result = model.step(self.before[3:4], self.control, 4,
                                times=self.times, positions=self.positions,
                                material_features=parameter_3)
        self.assertEqual(tuple(result['field'].shape),
                         (1, 2, len(self.times), len(self.positions)))
        self.assertTrue(torch.isfinite(result['field']).all())

    def test_fluid_time_residual_head_is_zero_at_entry_and_replayable(self):
        base = HistoricalModel.load(ROOT/'checkpoints/historical-rollout-r1/s20260910/model.pt')
        config = OperatorConfig(width=32, attention_heads=4, latent_tokens=4,
                                attention_layers=1, memory_size=48,
                                query_chunk=7, decoder_fluid_time_residual_head=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(53)
            model = HierarchicalStateOperator(base, config)
        model.eval()
        self.assertTrue(torch.equal(model.decoder.fluid_time_residual_output[-1].weight,
                                    torch.zeros_like(model.decoder.fluid_time_residual_output[-1].weight)))
        with torch.no_grad():
            result = model.step(self.before[1:2], self.control, 2,
                                times=self.times, positions=self.positions)
        torch.testing.assert_close(result['field'][:, 1, 0],
                                   model.initial_fields(self.before[1:2], 2)[:, 1].index_select(-1, torch.tensor([0, 10, 40, 80, 100])),
                                   rtol=0, atol=1e-12)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'time_residual.pt'
            model.save(path, metadata={'status':'unit_contract_only'})
            loaded = HierarchicalStateOperator.load(path)
            with torch.no_grad():
                replay = loaded.step(self.before[1:2], self.control, 2,
                                     times=self.times, positions=self.positions)
            torch.testing.assert_close(result['field'], replay['field'], rtol=0, atol=0)

    def test_decoder_phase_context_is_decoder_only_and_replayable(self):
        base = HistoricalModel.load(ROOT/'checkpoints/historical-rollout-r1/s20260910/model.pt')
        config = OperatorConfig(width=32, attention_heads=4, latent_tokens=4,
                                attention_layers=1, memory_size=48,
                                query_chunk=7, decoder_phase_context=True,
                                decoder_phase_context_zero_init=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(47)
            model = HierarchicalStateOperator(base, config)
        model.eval()
        self.assertTrue(hasattr(model, 'decoder_phase_context_projection'))
        self.assertTrue(torch.equal(model.decoder_phase_context_projection[-1].weight,
                                    torch.zeros_like(model.decoder_phase_context_projection[-1].weight)))
        features = model.decoder_phase_features(self.before[1:2])
        self.assertEqual(tuple(features.shape), (1, 6))
        with torch.no_grad():
            result = model.step(self.before[1:2], self.control, 2,
                                times=self.times, positions=self.positions)
            state_only = model.step(self.before[1:2], self.control, 2)['state']
        self.assertEqual(tuple(result['field'].shape),
                         (1, 2, len(self.times), len(self.positions)))
        self.assertTrue(torch.isfinite(result['field']).all())
        torch.testing.assert_close(result['state'], state_only, rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'phase_context.pt'
            model.save(path, metadata={'status':'unit_contract_only'})
            loaded = HierarchicalStateOperator.load(path)
            with torch.no_grad():
                replay = loaded.step(self.before[1:2], self.control, 2,
                                     times=self.times, positions=self.positions)
            for key in ('state', 'memory', 'field'):
                torch.testing.assert_close(result[key], replay[key], rtol=0, atol=0)

    def test_rejects_future_label_inputs_bad_queries_and_partial_coordinates(self):
        with self.assertRaises(TypeError):self.model(self.initial,self.control,2,future_truth=self.truth)
        with self.assertRaises(ValueError):self.model(self.initial,self.control,2,times=self.times)
        with self.assertRaises(ValueError):self.model.step(self.initial,self.control,2,times=torch.tensor([-1.]),positions=self.positions)
        with self.assertRaises(ValueError):self.model.step(self.initial,self.control,1,times=self.times,positions=self.positions)

    def test_joint_loss_backpropagates_into_all_major_modules(self):
        self.model.zero_grad(set_to_none=True)
        out=self.model(self.initial,self.control,2,times=self.times,positions=self.positions)
        # Synthetic perturbation tests gradients only, not scientific accuracy.
        truth=out['fields'].detach()+.5
        loss=joint_loss(out,self.truth,self.model.feature_scale,field_truth=truth,
                        field_scale=torch.ones(2),positions=self.positions)['total']
        loss.backward()
        for name,module in self.model.named_children():
            self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max()>0 for p in module.parameters()),name)
        self.assertFalse(any(b.requires_grad for b in self.model.buffers()))

    def test_curvature_loss_is_optional_and_supervised(self):
        out=self.model(self.initial,self.control,2,times=self.times,positions=self.positions)
        perturbation=.25*self.positions.view(1,1,1,1,-1).square()
        truth=out['fields'].detach()+perturbation
        base=joint_loss(out,self.truth,self.model.feature_scale,field_truth=truth,
                        field_scale=torch.ones(2),positions=self.positions)
        curved=joint_loss(out,self.truth,self.model.feature_scale,field_truth=truth,
                          field_scale=torch.ones(2),positions=self.positions,curvature_weight=.001,
                          curvature_channel_weights=[1.,0.],field_channel_weights=[1.,2.],
                          times=self.times,entry_time_weight=1.)
        self.assertNotIn('spatial_curvature',base)
        self.assertIn('spatial_curvature',curved)
        self.assertTrue(torch.isfinite(curved['spatial_curvature']))
        self.assertGreater(float(curved['spatial_curvature'].detach()),0.)

    def test_entry_field_loss_is_optional_and_supervised(self):
        out=self.model(self.initial,self.control,2,times=self.times,positions=self.positions)
        truth=out['fields'].detach()+.25
        base=joint_loss(out,self.truth,self.model.feature_scale,field_truth=truth,
                        field_scale=torch.ones(2),positions=self.positions)
        weighted=joint_loss(out,self.truth,self.model.feature_scale,field_truth=truth,
                            field_scale=torch.ones(2),positions=self.positions,
                            field_channel_weights=[1.,2.],entry_field_weight=1.)
        self.assertNotIn('entry_field',base)
        self.assertIn('entry_field',weighted)
        self.assertTrue(torch.isfinite(weighted['entry_field']))
        self.assertGreater(float(weighted['entry_field'].detach()),0.)
        self.assertGreater(float(weighted['total'].detach()),float(base['total'].detach()))

    def test_state_block_and_stage_weights_are_optional(self):
        out=self.model(self.initial,self.control,2,times=self.times,positions=self.positions)
        base=joint_loss(out,self.truth,self.model.feature_scale)
        weighted=joint_loss(out,self.truth,self.model.feature_scale,
                            state_block_weights=[1.,1.,1.,1.,1.,3.,3.,1.],
                            state_stage_weights=[1.,1.,1.,1.,1.,1.,1.25,1.5,1.75])
        self.assertTrue(torch.isfinite(weighted['state']))
        self.assertGreater(float((weighted['state']-base['state']).abs().detach()),0.)

    def test_field_stage_weights_are_optional_and_normalized(self):
        out=self.model(self.initial,self.control,2,times=self.times,positions=self.positions)
        stage_offset=torch.tensor([.1,.2,.3,.4],dtype=torch.float64).view(1,4,1,1,1)
        truth=out['fields'].detach()+stage_offset
        base=joint_loss(out,self.truth,self.model.feature_scale,field_truth=truth,
                        field_scale=torch.ones(2),positions=self.positions)
        weighted=joint_loss(out,self.truth,self.model.feature_scale,field_truth=truth,
                            field_scale=torch.ones(2),positions=self.positions,
                            field_stage_weights=[1.,1.5,1.,1.5])
        self.assertTrue(torch.isfinite(weighted['field']))
        self.assertGreater(float((weighted['field']-base['field']).abs().detach()),0.)

    def test_per_sample_field_stage_weights_are_optional(self):
        out=self.model(self.initial,self.control,2,times=self.times,positions=self.positions)
        offsets=torch.tensor([.1,.2,.3,.4],dtype=torch.float64).view(1,4,1,1,1)
        truth=out['fields'].detach()+offsets
        weighted=joint_loss(out,self.truth,self.model.feature_scale,field_truth=truth,
                            field_scale=torch.ones(2),positions=self.positions,
                            field_sample_stage_weights=[[1.,1.,1.,2.]])
        self.assertTrue(torch.isfinite(weighted['field']))

    def test_sample_material_field_weights_are_optional(self):
        out=self.model(self.initial,self.control,2,times=self.times,positions=self.positions)
        truth=out['fields'].detach()+.25
        base=joint_loss(out,self.truth,self.model.feature_scale,field_truth=truth,
                        field_scale=torch.ones(2),positions=self.positions)
        weighted=joint_loss(out,self.truth,self.model.feature_scale,field_truth=truth,
                            field_scale=torch.ones(2),positions=self.positions,
                            field_sample_channel_weights=[[1.,2.]])
        self.assertTrue(torch.isfinite(weighted['field']))
        self.assertGreater(float((weighted['field']-base['field']).abs().detach()),0.)

    def test_late_time_weight_is_optional_and_normalized(self):
        out=self.model(self.initial,self.control,2,times=self.times,positions=self.positions)
        truth=out['fields'].detach()+.25*self.times.view(1,1,1,-1,1)
        base=joint_loss(out,self.truth,self.model.feature_scale,field_truth=truth,
                        field_scale=torch.ones(2),positions=self.positions)
        weighted=joint_loss(out,self.truth,self.model.feature_scale,field_truth=truth,
                            field_scale=torch.ones(2),positions=self.positions,
                            times=self.times,late_time_weight=.5)
        self.assertTrue(torch.isfinite(weighted['field']))
        self.assertGreater(float((weighted['field']-base['field']).abs().detach()),0.)

    def test_late_time_channel_weights_can_restrict_profile(self):
        out=self.model(self.initial,self.control,2,times=self.times,positions=self.positions)
        truth=out['fields'].detach()+.25*self.times.view(1,1,1,-1,1)
        weighted=joint_loss(out,self.truth,self.model.feature_scale,field_truth=truth,
                            field_scale=torch.ones(2),positions=self.positions,
                            times=self.times,late_time_weight=.5,
                            late_time_channel_weights=[1.,0.])
        self.assertTrue(torch.isfinite(weighted['field']))

    def test_late_time_start_preserves_default_and_gates_early_profile(self):
        out=self.model(self.initial,self.control,2,times=self.times,positions=self.positions)
        truth=out['fields'].detach()+.25*self.times.view(1,1,1,-1,1)
        common=dict(field_truth=truth,field_scale=torch.ones(2),positions=self.positions,
                    times=self.times,late_time_weight=.5)
        default=joint_loss(out,self.truth,self.model.feature_scale,**common)
        explicit_zero=joint_loss(out,self.truth,self.model.feature_scale,**common,late_time_start=0.)
        torch.testing.assert_close(default['field'],explicit_zero['field'],rtol=0,atol=0)
        gated=joint_loss(out,self.truth,self.model.feature_scale,**common,late_time_start=.5)
        self.assertTrue(torch.isfinite(gated['field']))
        self.assertGreater(float((gated['field']-default['field']).abs().detach()),0.)

    def test_late_time_start_rejects_invalid_values(self):
        out=self.model(self.initial,self.control,2,times=self.times,positions=self.positions)
        with self.assertRaises(ValueError):
            joint_loss(out,self.truth,self.model.feature_scale,field_truth=out['fields'].detach(),
                       field_scale=torch.ones(2),positions=self.positions,times=self.times,
                       late_time_weight=.5,late_time_start=1.)

    def test_late_time_sample_weights_are_optional_and_finite(self):
        out=self.model(self.initial,self.control,2,times=self.times,positions=self.positions)
        truth=out['fields'].detach()+.25*self.times.view(1,1,1,-1,1)
        common=dict(field_truth=truth,field_scale=torch.ones(2),positions=self.positions,
                    times=self.times,late_time_weight=.5,late_time_start=.5)
        base=joint_loss(out,self.truth,self.model.feature_scale,**common)
        weighted=joint_loss(out,self.truth,self.model.feature_scale,**common,
                            late_time_sample_weights=[0.])
        self.assertTrue(torch.isfinite(weighted['field']))
        self.assertGreater(float((weighted['field']-base['field']).abs().detach()),0.)

    def test_late_time_sample_weights_reject_negative_values(self):
        out=self.model(self.initial,self.control,2,times=self.times,positions=self.positions)
        with self.assertRaises(ValueError):
            joint_loss(out,self.truth,self.model.feature_scale,field_truth=out['fields'].detach(),
                       field_scale=torch.ones(2),positions=self.positions,times=self.times,
                       late_time_weight=.5,late_time_sample_weights=[-1.])

    def test_additive_late_loss_preserves_base_objective_and_targets_rec_as_sma(self):
        initial=self.initial.repeat(2,1)
        control=self.control.repeat(2,1)
        out=self.model(initial,control,2,times=self.times,positions=self.positions)
        truth=out['fields'].detach().clone()
        truth[0,0,0,2,:]+=.5
        truth[1,0,0,1,:]+=.5
        truth[1,0,0,2,:]+=.25
        truth[1,0,1,2,:]+=.75
        common=dict(field_truth=truth,field_scale=torch.ones(2),positions=self.positions,times=self.times)
        base=joint_loss(out,self.truth.repeat(2,1,1),self.model.feature_scale,**common)
        weighted=joint_loss(
            out,self.truth.repeat(2,1,1),self.model.feature_scale,**common,
            late_time_additive_weight=.1,late_time_additive_start=.5,
            late_time_additive_channel_weights=[1.,0.],
            late_time_additive_sample_weights=[0.,1.])
        torch.testing.assert_close(weighted['field'],base['field'],rtol=0,atol=0)
        torch.testing.assert_close(weighted['spatial_gradient'],base['spatial_gradient'],rtol=0,atol=0)
        expected=.25**2/out['fields'].shape[1]
        torch.testing.assert_close(weighted['late_time_additive'],torch.tensor(expected,dtype=torch.float64))
        torch.testing.assert_close(weighted['total'],base['total']+.1*weighted['late_time_additive'],rtol=1e-12,atol=1e-12)

    def test_additive_late_loss_zero_weight_preserves_total_exactly(self):
        out=self.model(self.initial,self.control,2,times=self.times,positions=self.positions)
        truth=out['fields'].detach()+.2
        common=dict(field_truth=truth,field_scale=torch.ones(2),positions=self.positions,times=self.times)
        base=joint_loss(out,self.truth,self.model.feature_scale,**common)
        disabled=joint_loss(out,self.truth,self.model.feature_scale,**common,late_time_additive_weight=0.)
        torch.testing.assert_close(disabled['total'],base['total'],rtol=0,atol=0)
        self.assertNotIn('late_time_additive',disabled)

    def test_additive_late_loss_rejects_invalid_weights(self):
        out=self.model(self.initial,self.control,2,times=self.times,positions=self.positions)
        common=dict(field_truth=out['fields'].detach(),field_scale=torch.ones(2),positions=self.positions,times=self.times)
        with self.assertRaises(ValueError):
            joint_loss(out,self.truth,self.model.feature_scale,**common,late_time_additive_weight=-.1)
        with self.assertRaises(ValueError):
            joint_loss(out,self.truth,self.model.feature_scale,**common,late_time_additive_weight=.1,
                       late_time_additive_sample_weights=[0.,1.])

    def test_entry_time_channel_weights_can_restrict_profile(self):
        out=self.model(self.initial,self.control,2,times=self.times,positions=self.positions)
        truth=out['fields'].detach()+.25*self.times.view(1,1,1,-1,1)
        weighted=joint_loss(out,self.truth,self.model.feature_scale,field_truth=truth,
                            field_scale=torch.ones(2),positions=self.positions,
                            times=self.times,entry_time_weight=.5,
                            entry_time_channel_weights=[0.,1.])
        self.assertTrue(torch.isfinite(weighted['field']))


if __name__=='__main__':unittest.main()
