"""Spatial encoders, latent attention, recurrent dynamics and a coordinate decoder.

Inference accepts initial state, known controls and requested horizon only.
This architecture is implemented and differentiable; no accuracy claim is made.
"""
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from SciML.models.v12.learning_historical_rollout import HistoricalModel, mask, BLOCKS
from SciML.models.v12.multistep_historical import project_tensor
from SciML.models.v12.learning_coordinate_operator import interpolate


@dataclass(frozen=True)
class OperatorConfig:
    width: int = 128
    attention_heads: int = 8
    latent_tokens: int = 16
    attention_layers: int = 3
    memory_size: int = 256
    conv_dilations: tuple = (1, 2, 4)
    fourier_bands: int = 4
    query_chunk: int = 1024
    correction_scale: float = 0.1
    decoder_channel_heads: bool = False
    decoder_fluid_head: bool = False
    decoder_fluid_residual_head: bool = False
    decoder_fluid_residual_scale: float = 0.25
    decoder_solid_residual_scale: float | None = None
    decoder_fluid_stage_heads: bool = False
    decoder_fluid_stage_residual_head: bool = False
    decoder_material_fluid_stage_residual_head: bool = False
    decoder_material_fluid_stage_expert_residual_head: bool = False
    decoder_material_solid_stage_expert_residual_head: bool = False
    decoder_fluid_time_residual_head: bool = False
    material_context: bool = False
    material_context_dim: int = 2
    material_context_scale: float = 1.0
    material_context_zero_init: bool = False
    material_stage4_residual_head: bool = False
    material_stage4_residual_scale: float = 0.25
    material_stage4_gate_index: int = 1
    decoder_phase_context: bool = False
    decoder_phase_context_dim: int = 6
    decoder_phase_context_scale: float = 1.0
    decoder_phase_context_zero_init: bool = False

    def __post_init__(self):
        if self.width < 8 or self.width % self.attention_heads or self.width % 8:
            raise ValueError('width must be divisible by heads and group-norm groups')
        if min(self.latent_tokens,self.attention_layers,self.memory_size,self.fourier_bands,self.query_chunk)<1:
            raise ValueError('Model dimensions must be positive')
        if not self.conv_dilations or any(d<1 for d in self.conv_dilations) or self.correction_scale<=0:
            raise ValueError('Invalid dilation or residual scale')
        decoder_head_modes = sum((self.decoder_channel_heads, self.decoder_fluid_head,
                                  self.decoder_fluid_residual_head, self.decoder_fluid_stage_heads,
                                  self.decoder_fluid_stage_residual_head,
                                  self.decoder_material_fluid_stage_residual_head,
                                  self.decoder_material_fluid_stage_expert_residual_head,
                                  self.decoder_material_solid_stage_expert_residual_head,
                                  self.decoder_fluid_time_residual_head))
        if decoder_head_modes > 1 or self.decoder_fluid_residual_scale <= 0:
            raise ValueError('Choose at most one decoder head mode with a positive residual scale')
        if self.decoder_solid_residual_scale is None:
            object.__setattr__(self, 'decoder_solid_residual_scale', self.decoder_fluid_residual_scale)
        if self.decoder_solid_residual_scale <= 0:
            raise ValueError('decoder_solid_residual_scale must be positive')
        if self.material_context_dim < 1:
            raise ValueError('material_context_dim must be positive')
        if self.material_context_scale <= 0:
            raise ValueError('material_context_scale must be positive')
        if self.material_stage4_residual_scale <= 0:
            raise ValueError('material_stage4_residual_scale must be positive')
        if self.material_stage4_gate_index < 0 or self.material_stage4_gate_index >= self.material_context_dim:
            raise ValueError('material_stage4_gate_index must select a material feature')
        if self.decoder_phase_context_dim < 1:
            raise ValueError('decoder_phase_context_dim must be positive')
        if self.decoder_phase_context_scale <= 0:
            raise ValueError('decoder_phase_context_scale must be positive')


def fourier_features(coordinates, bands):
    frequency=2.**torch.arange(bands,device=coordinates.device,dtype=coordinates.dtype)*torch.pi
    phase=coordinates[...,None]*frequency
    return torch.cat((coordinates,phase.sin().flatten(-2),phase.cos().flatten(-2)),dim=-1)


class SpatialResidual(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.block=nn.Sequential(nn.GroupNorm(8,width),nn.GELU(),
            nn.Conv1d(width,width,3,padding=dilation,dilation=dilation),
            nn.GroupNorm(8,width),nn.GELU(),nn.Conv1d(width,width,1))

    def forward(self,x):
        return x+self.block(x)


class SpatialEncoder(nn.Module):
    def __init__(self,channels,config):
        super().__init__()
        self.lift=nn.Conv1d(channels,config.width,1)
        self.blocks=nn.Sequential(*[SpatialResidual(config.width,d) for d in config.conv_dilations])
        self.position=nn.Linear(1+2*config.fourier_bands,config.width)
        self.kind=nn.Parameter(torch.zeros(1,1,config.width))
        self.bands=config.fourier_bands

    def forward(self,x):
        tokens=self.blocks(self.lift(x)).transpose(1,2)
        coordinate=torch.linspace(0,1,x.shape[-1],device=x.device,dtype=x.dtype)[:,None]
        return tokens+self.position(fourier_features(coordinate,self.bands))[None]+self.kind


class LatentEncoder(nn.Module):
    def __init__(self,config):
        super().__init__()
        w=config.width
        self.queries=nn.Parameter(torch.randn(config.latent_tokens,w)*.02)
        self.cross=nn.MultiheadAttention(w,config.attention_heads,batch_first=True,dropout=0.)
        self.cross_norm=nn.LayerNorm(w)
        self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(w,config.attention_heads,4*w,
            dropout=0.,activation='gelu',batch_first=True,norm_first=True) for _ in range(config.attention_layers)])
        self.norm=nn.LayerNorm(w)

    def forward(self,tokens,condition):
        query=self.queries[None].expand(len(tokens),-1,-1)+condition[:,None]
        attended,_=self.cross(query,tokens,tokens,need_weights=False)
        latent=self.cross_norm(query+attended)
        for block in self.blocks:latent=block(latent)
        return self.norm(latent)


class TransitionHead(nn.Module):
    def __init__(self,width,output):
        super().__init__()
        self.input=nn.Linear(2*width,2*width)
        self.film=nn.Linear(width,4*width)
        self.refine=nn.Sequential(nn.GELU(),nn.Linear(2*width,2*width),nn.GELU())
        self.output=nn.Linear(2*width,output)
        nn.init.normal_(self.output.weight,std=1e-3);nn.init.zeros_(self.output.bias)

    def forward(self,context,condition):
        scale,shift=self.film(condition).chunk(2,dim=-1)
        return self.output(self.refine(self.input(context)*(1+scale)+shift))


class CoordinateDecoder(nn.Module):
    """Coordinate cross-attention followed by a hard initial-value construction."""
    def __init__(self,config):
        super().__init__()
        w=config.width;self.config=config
        self.query=nn.Sequential(nn.Linear(2+4*config.fourier_bands,w),nn.GELU(),nn.Linear(w,w))
        self.attention=nn.MultiheadAttention(w,config.attention_heads,batch_first=True,dropout=0.)
        self.norm=nn.LayerNorm(w)
        if config.decoder_channel_heads:
            self.output_heads=nn.ModuleList([
                nn.Sequential(nn.Linear(w,w),nn.GELU(),nn.Linear(w,1))
                for _ in range(2)
            ])
        else:
            self.output=nn.Sequential(nn.Linear(w,w),nn.GELU(),nn.Linear(w,2))
            if config.decoder_fluid_head:
                self.fluid_output=nn.Sequential(nn.Linear(w,w),nn.GELU(),nn.Linear(w,1))
            elif config.decoder_fluid_residual_head:
                self.fluid_residual_output=nn.Sequential(nn.Linear(w,w),nn.GELU(),nn.Linear(w,1))
                nn.init.zeros_(self.fluid_residual_output[-1].weight)
                nn.init.zeros_(self.fluid_residual_output[-1].bias)
            elif config.decoder_fluid_stage_heads:
                self.fluid_stage_outputs=nn.ModuleList([
                    nn.Sequential(nn.Linear(w,w),nn.GELU(),nn.Linear(w,1))
                    for _ in range(2)
                ])
            elif config.decoder_fluid_stage_residual_head:
                self.fluid_stage_residual_outputs=nn.ModuleList([
                    nn.Sequential(nn.Linear(w,w),nn.GELU(),nn.Linear(w,1))
                    for _ in range(2)
                ])
                for head in self.fluid_stage_residual_outputs:
                    nn.init.zeros_(head[-1].weight)
                    nn.init.zeros_(head[-1].bias)
            elif config.decoder_material_fluid_stage_residual_head:
                self.material_fluid_stage_residual_outputs=nn.ModuleList([
                    nn.Sequential(nn.Linear(w + config.material_context_dim,w),nn.GELU(),nn.Linear(w,1))
                    for _ in range(2)
                ])
                for head in self.material_fluid_stage_residual_outputs:
                    nn.init.zeros_(head[-1].weight)
                    nn.init.zeros_(head[-1].bias)
            elif config.decoder_material_fluid_stage_expert_residual_head:
                self.material_fluid_stage_expert_residual_outputs=nn.ModuleList([
                    nn.ModuleList([
                        nn.Sequential(nn.Linear(w,w),nn.GELU(),nn.Linear(w,1))
                        for _ in range(config.material_context_dim)
                    ])
                    for _ in range(2)
                ])
                for stage_heads in self.material_fluid_stage_expert_residual_outputs:
                    for head in stage_heads:
                        nn.init.zeros_(head[-1].weight)
                        nn.init.zeros_(head[-1].bias)
            elif config.decoder_material_solid_stage_expert_residual_head:
                self.material_solid_stage_expert_residual_outputs=nn.ModuleList([
                    nn.ModuleList([
                        nn.Sequential(nn.Linear(w,w),nn.GELU(),nn.Linear(w,1))
                        for _ in range(config.material_context_dim)
                    ])
                    for _ in range(2)
                ])
                for stage_heads in self.material_solid_stage_expert_residual_outputs:
                    for head in stage_heads:
                        nn.init.zeros_(head[-1].weight)
                        nn.init.zeros_(head[-1].bias)
            elif config.decoder_fluid_time_residual_head:
                self.fluid_time_residual_output=nn.Sequential(nn.Linear(w,w),nn.GELU(),nn.Linear(w,1))
                nn.init.zeros_(self.fluid_time_residual_output[-1].weight)
                nn.init.zeros_(self.fluid_time_residual_output[-1].bias)
        self.register_buffer('grid',torch.linspace(0,1,101,dtype=torch.float64))
        self.register_buffer('field_scale',torch.ones(2,dtype=torch.float64))

    def forward(self,latent,initial,times,positions,stage=None,material_features=None):
        for q in (times,positions):
            if q.ndim!=1 or len(q)==0 or not torch.isfinite(q).all() or torch.any((q<0)|(q>1)):
                raise ValueError('Coordinates must be nonempty one-dimensional values in [0,1]')
        if initial.shape!=(len(latent),2,101):raise ValueError('Invalid initial field')
        if (self.config.decoder_material_fluid_stage_residual_head or
                self.config.decoder_material_fluid_stage_expert_residual_head or
                self.config.decoder_material_solid_stage_expert_residual_head):
            if material_features is None or material_features.shape != (len(latent), self.config.material_context_dim):
                raise ValueError('Material-conditioned decoder requires a B x material_context_dim feature tensor')
            if not torch.isfinite(material_features).all():
                raise ValueError('Nonfinite material features')
        tt,xx=torch.meshgrid(times,positions,indexing='ij')
        coords=torch.stack((xx,tt),dim=-1).reshape(-1,2)
        outputs=[]
        for chunk in coords.split(self.config.query_chunk):
            query=self.query(fourier_features(chunk,self.config.fourier_bands))[None].expand(len(latent),-1,-1)
            attended,_=self.attention(query,latent,latent,need_weights=False)
            features=self.norm(query+attended)
            if self.config.decoder_channel_heads:
                outputs.append(torch.cat([head(features) for head in self.output_heads],dim=-1))
            else:
                shared=self.output(features)
                if self.config.decoder_fluid_head:
                    outputs.append(torch.cat((shared[...,:1],self.fluid_output(features)),dim=-1))
                elif self.config.decoder_fluid_residual_head:
                    residual=self.fluid_residual_output(features)*self.config.decoder_fluid_residual_scale
                    outputs.append(torch.cat((shared[...,:1],shared[...,1:2]+residual),dim=-1))
                elif self.config.decoder_fluid_stage_heads:
                    if stage not in (2,4):
                        raise ValueError('Stage-specific fluid decoder requires exchange stage 2 or 4')
                    fluid=self.fluid_stage_outputs[0 if stage == 2 else 1](features)
                    outputs.append(torch.cat((shared[...,:1],fluid),dim=-1))
                elif self.config.decoder_fluid_stage_residual_head:
                    if stage not in (2,4):
                        raise ValueError('Stage-specific fluid residual decoder requires exchange stage 2 or 4')
                    residual=self.fluid_stage_residual_outputs[0 if stage == 2 else 1](features)
                    outputs.append(torch.cat((shared[...,:1],shared[...,1:2]+self.config.decoder_fluid_residual_scale*residual),dim=-1))
                elif self.config.decoder_material_fluid_stage_residual_head:
                    if stage not in (2,4):
                        raise ValueError('Material-conditioned stage residual decoder requires exchange stage 2 or 4')
                    material = material_features.to(features)
                    material = material[:, None, :].expand(-1, features.shape[1], -1)
                    residual_input = torch.cat((features, material), dim=-1)
                    residual = self.material_fluid_stage_residual_outputs[0 if stage == 2 else 1](residual_input)
                    outputs.append(torch.cat((shared[...,:1],shared[...,1:2]+self.config.decoder_fluid_residual_scale*residual),dim=-1))
                elif self.config.decoder_material_fluid_stage_expert_residual_head:
                    if stage not in (2,4):
                        raise ValueError('Material expert stage residual decoder requires exchange stage 2 or 4')
                    stage_heads = self.material_fluid_stage_expert_residual_outputs[0 if stage == 2 else 1]
                    expert_outputs = torch.stack([head(features) for head in stage_heads], dim=-1)
                    weights = material_features.to(features)[:, None, None, :]
                    residual = (expert_outputs * weights).sum(dim=-1)
                    outputs.append(torch.cat((shared[...,:1],shared[...,1:2]+self.config.decoder_fluid_residual_scale*residual),dim=-1))
                elif self.config.decoder_material_solid_stage_expert_residual_head:
                    if stage not in (2,4):
                        raise ValueError('Material expert stage residual decoder requires exchange stage 2 or 4')
                    stage_heads = self.material_solid_stage_expert_residual_outputs[0 if stage == 2 else 1]
                    expert_outputs = torch.stack([head(features) for head in stage_heads], dim=-1)
                    weights = material_features.to(features)[:, None, None, :]
                    residual = (expert_outputs * weights).sum(dim=-1)
                    outputs.append(torch.cat((shared[...,:1]+self.config.decoder_solid_residual_scale*residual,shared[...,1:2]),dim=-1))
                elif self.config.decoder_fluid_time_residual_head:
                    residual=self.fluid_time_residual_output(features)
                    time_gate=chunk[:,1:2].square()
                    outputs.append(torch.cat((shared[...,:1],shared[...,1:2]+self.config.decoder_fluid_residual_scale*residual*time_gate[None]),dim=-1))
                else:
                    outputs.append(shared)
        residual=torch.cat(outputs,dim=1).transpose(1,2).reshape(len(latent),2,len(times),len(positions))
        start=interpolate(initial,self.grid,positions)
        gate=-torch.expm1(-4*times)
        return start[:,:,None]+self.field_scale[None,:,None,None]*gate[None,None,:,None]*residual


class HierarchicalStateOperator(nn.Module):
    """One causal step updates both the explicit 515-state and recurrent memory."""
    def __init__(self,base,config=None):
        super().__init__()
        self.config=config or OperatorConfig();c=self.config;w=c.width
        self.training_ids=list(base.training_ids)
        self.register_buffer('feature_mean',torch.tensor(base.mean))
        self.register_buffer('feature_scale',torch.tensor(base.scale))
        for s in range(1,6):
            self.register_buffer(f'indices_{s}',torch.tensor(np.flatnonzero(mask(s))))
            self.register_buffer(f'coef_{s}',torch.tensor(base.linear[s].coef_))
            self.register_buffer(f'intercept_{s}',torch.tensor(base.linear[s].intercept_))
        self.mechanical=SpatialEncoder(4,c)
        self.transport=SpatialEncoder(3,c)
        self.condition=nn.Sequential(nn.Linear(22,w),nn.GELU(),nn.Linear(w,w))
        self.material_context_projection = (
            nn.Sequential(nn.Linear(c.material_context_dim, w), nn.GELU(), nn.Linear(w, w))
            if c.material_context else None
        )
        if c.material_context and c.material_context_zero_init:
            nn.init.zeros_(self.material_context_projection[-1].weight)
            nn.init.zeros_(self.material_context_projection[-1].bias)
        self.material_stage4_material_projection = (
            nn.Linear(c.material_context_dim, w)
            if c.material_stage4_residual_head else None
        )
        self.material_stage4_residual_projection = (
            nn.Sequential(nn.Linear(2*w, w), nn.GELU(), nn.Linear(w, 101))
            if c.material_stage4_residual_head else None
        )
        if c.material_stage4_residual_head:
            nn.init.zeros_(self.material_stage4_residual_projection[-1].weight)
            nn.init.zeros_(self.material_stage4_residual_projection[-1].bias)
        self.decoder_phase_context_projection = (
            nn.Sequential(nn.Linear(c.decoder_phase_context_dim, w), nn.GELU(), nn.Linear(w, w))
            if c.decoder_phase_context else None
        )
        if c.decoder_phase_context and c.decoder_phase_context_zero_init:
            nn.init.zeros_(self.decoder_phase_context_projection[-1].weight)
            nn.init.zeros_(self.decoder_phase_context_projection[-1].bias)
        self.encoder=LatentEncoder(c)
        self.recurrence=nn.GRUCell(2*w,c.memory_size)
        self.memory_projection=nn.Linear(c.memory_size,w)
        self.memory_film=nn.Linear(c.memory_size,2*w)
        self.transitions=nn.ModuleDict({str(s):TransitionHead(w,int(mask(s).sum())) for s in range(1,6)})
        self.decoder=CoordinateDecoder(c)
        self.double()

    def _validate(self,state,control,stage,memory,material_features):
        if state.ndim!=2 or state.shape[1]!=515 or control.shape!=(len(state),9) or stage not in range(1,6):
            raise ValueError('Expected state Bx515, control Bx9, stage in 1..5')
        if memory is not None and memory.shape!=(len(state),self.config.memory_size):raise ValueError('Memory shape mismatch')
        if not all(torch.isfinite(x).all() for x in (state,control) if x is not None):raise ValueError('Nonfinite inputs')
        if memory is not None and not torch.isfinite(memory).all():raise ValueError('Nonfinite memory')
        if (self.config.material_context or self.config.material_stage4_residual_head or
                self.config.decoder_material_fluid_stage_residual_head or
                self.config.decoder_material_fluid_stage_expert_residual_head or
                self.config.decoder_material_solid_stage_expert_residual_head):
            if material_features is None or material_features.shape != (len(state), self.config.material_context_dim):
                raise ValueError('Material-conditioned operator requires a B x material_context_dim feature tensor')
            if not torch.isfinite(material_features).all():raise ValueError('Nonfinite material context')

    @staticmethod
    def initial_fields(state,stage):
        if stage not in (2,4):raise ValueError('Field decoder is defined for exchange stages 2 and 4')
        radial=state[:,102:153]
        solid=torch.cat((radial[:,1:].flip(-1),radial),dim=-1)+state[:,414:]
        fluid=state[:,204:305] if stage==2 else state[:,305:406]
        return torch.stack((solid,fluid),dim=1)

    @staticmethod
    def decoder_phase_features(state):
        phase = state[:, 153:204]
        return torch.stack((
            phase.mean(dim=-1),
            phase.std(dim=-1, unbiased=False),
            phase[:, 0],
            phase[:, -1],
            phase.amin(dim=-1),
            phase.amax(dim=-1),
        ), dim=-1)

    def step(self,state,control,stage,memory=None,*,times=None,positions=None,material_features=None):
        self._validate(state,control,stage,memory,material_features)
        if (times is None)!=(positions is None):raise ValueError('Supply both time and position coordinates')
        if times is not None and stage not in (2,4):raise ValueError('Only exchange stages have field outputs')
        if memory is None:memory=state.new_zeros(len(state),self.config.memory_size)
        onehot=F.one_hot(torch.full((len(state),),stage-1,device=state.device),5).to(state.dtype)
        z=(torch.cat((state,control,onehot),dim=-1)-self.feature_mean)/self.feature_scale
        mechanical=torch.stack([z[:,i:i+51] for i in (0,51,102,153)],dim=1)
        transport=torch.stack((z[:,204:305],z[:,305:406],z[:,414:515]),dim=1)
        condition=self.condition(torch.cat((z[:,406:414],z[:,515:]),dim=-1))
        if self.config.material_context:
            condition = condition + self.config.material_context_scale * self.material_context_projection(material_features.to(condition))
        tokens=torch.cat((self.mechanical(mechanical),self.transport(transport)),dim=1)
        latent=self.encoder(tokens,condition)
        hidden=self.recurrence(torch.cat((latent.mean(1),condition),dim=-1),memory)
        gain,shift=self.memory_film(hidden).chunk(2,dim=-1)
        conditioned=latent*(1+gain[:,None])+shift[:,None]
        context=torch.cat((conditioned.mean(1),self.memory_projection(hidden)),dim=-1)
        active=getattr(self,f'indices_{stage}')
        prior=F.linear(z,getattr(self,f'coef_{stage}'),getattr(self,f'intercept_{stage}'))
        correction=self.transitions[str(stage)](context,condition)*self.feature_scale[active]*self.config.correction_scale
        predicted=state.index_add(-1,active,prior+correction)
        if self.config.material_stage4_residual_head and stage == 4:
            material = material_features.to(condition)
            material_context = context.clone()
            material_context[:, :self.config.width] = (
                material_context[:, :self.config.width] +
                self.material_stage4_material_projection(material)
            )
            residual = self.material_stage4_residual_projection(material_context)
            gate = material[:, self.config.material_stage4_gate_index:self.config.material_stage4_gate_index + 1]
            predicted[:, 305:406] = predicted[:, 305:406] + (
                gate * self.config.material_stage4_residual_scale * residual *
                self.feature_scale[305:406][None, :] * self.config.correction_scale
            )
        predicted=project_tensor(predicted)
        if not torch.isfinite(predicted).all():raise RuntimeError('Nonfinite forecast; no clipping or fallback')
        result={'state':predicted,'memory':hidden,'latent':conditioned}
        if times is not None:
            decoder_latent = conditioned
            if self.config.decoder_phase_context:
                phase_bias = self.decoder_phase_context_projection(self.decoder_phase_features(state))
                decoder_latent = conditioned + self.config.decoder_phase_context_scale * phase_bias[:, None, :]
            result['latent'] = decoder_latent
            if (self.config.decoder_fluid_stage_heads or self.config.decoder_fluid_stage_residual_head or
                    self.config.decoder_material_fluid_stage_residual_head or
                    self.config.decoder_material_fluid_stage_expert_residual_head or
                    self.config.decoder_material_solid_stage_expert_residual_head):
                result['field']=self.decoder(
                    decoder_latent, self.initial_fields(state,stage), times, positions,
                    stage=stage, material_features=material_features,
                )
            else:
                result['field']=self.decoder(decoder_latent,self.initial_fields(state,stage),times,positions)
        return result

    def forward(self,initial,control,cycles,*,memory=None,times=None,positions=None,material_features=None):
        if type(cycles) is not int or cycles<1:raise ValueError('cycles must be a positive integer')
        if (times is None)!=(positions is None):raise ValueError('Supply both query coordinate vectors')
        state=initial;states=[];memories=[];fields=[];keys=[];field_keys=[]
        for cycle in range(1,cycles+1):
            stages=([5] if cycle>1 else [])+[1,2,3,4]
            for stage in stages:
                decode=times is not None and stage in (2,4)
                if (getattr(getattr(self, 'config', None), 'material_context', False) or
                        getattr(getattr(self, 'config', None), 'material_stage4_residual_head', False) or
                        getattr(getattr(self, 'config', None), 'decoder_material_fluid_stage_residual_head', False) or
                        getattr(getattr(self, 'config', None), 'decoder_material_fluid_stage_expert_residual_head', False) or
                        getattr(getattr(self, 'config', None), 'decoder_material_solid_stage_expert_residual_head', False)):
                    out=self.step(state,control,stage,memory,times=times if decode else None,positions=positions if decode else None,material_features=material_features)
                else:
                    out=self.step(state,control,stage,memory,times=times if decode else None,positions=positions if decode else None)
                state,memory=out['state'],out['memory'];states.append(state);memories.append(memory)
                keys.append((cycle-1 if stage==5 else cycle,stage))
                if decode:fields.append(out['field']);field_keys.append((cycle,stage))
        result={'states':torch.stack(states,1),'memories':torch.stack(memories,1),'keys':keys,'final_memory':memory}
        if fields:result.update(fields=torch.stack(fields,1),field_keys=field_keys)
        return result

    def parameter_report(self):
        modules={name:sum(p.numel() for p in module.parameters()) for name,module in self.named_children()}
        return {'trainable':sum(p.numel() for p in self.parameters()),'by_module':modules,
                'frozen_buffer_values':sum(v.numel() for v in self.buffers())}

    def save(self,path,*,metadata=None):
        with Path(path).open('xb') as f:
            torch.save({'schema':'hierarchical_state_operator_v1','config':asdict(self.config),'training_ids':self.training_ids,
                        'weights':self.state_dict(),'metadata':metadata or {}},f)

    @classmethod
    def load(cls,path):
        p=torch.load(path,weights_only=True)
        if p['schema']!='hierarchical_state_operator_v1':raise ValueError('Unknown checkpoint schema')
        # Allocate the frozen linear prior from stored tensors; no external file dependency.
        from sklearn.linear_model import Ridge
        base=HistoricalModel();base.training_ids=p['training_ids']
        base.mean=p['weights']['feature_mean'].numpy();base.scale=p['weights']['feature_scale'].numpy()
        for stage in range(1,6):
            reg=Ridge();reg.coef_=p['weights'][f'coef_{stage}'].numpy();reg.intercept_=p['weights'][f'intercept_{stage}'].numpy()
            base.linear[stage]=reg
        with torch.random.fork_rng(devices=[]):model=cls(base,OperatorConfig(**p['config']))
        model.load_state_dict(p['weights']);model.eval()
        return model


def joint_loss(prediction,state_truth,state_scale,*,field_truth=None,field_scale=None,positions=None,
               field_weight=1.,gradient_weight=.01,curvature_weight=0.,curvature_scale=None,
               curvature_channel_weights=None,field_channel_weights=None,times=None,
               entry_time_weight=0.,entry_time_channel_weights=None,late_time_weight=0.,late_time_channel_weights=None,late_time_start=0.,late_time_sample_weights=None,
               late_time_additive_weight=0.,late_time_additive_start=0.,late_time_additive_channel_weights=None,
               late_time_additive_sample_weights=None,entry_field_weight=0.,state_block_weights=None,
               state_stage_weights=None,field_sample_channel_weights=None,field_stage_weights=None,
               field_sample_stage_weights=None):
    """Supervised state + field + spatial derivative losses; no claimed PDE residual.

    ``curvature_weight`` is an optional supervised second-spatial-derivative term.
    It compares the predicted and observed curvature instead of penalizing field
    curvature itself, so a sharp transformation front remains representable. The
    error is normalized by the training-batch truth-curvature RMS unless an
    explicit ``curvature_scale`` is supplied. ``curvature_channel_weights`` can
    focus the term on the solid or fluid field while preserving a normalized
    two-channel mean. ``field_channel_weights`` applies the same normalized
    weighting to field-value and spatial-gradient supervision. ``entry_time_weight``
    emphasizes early nonzero field times with a normalized exponential weight.
    ``entry_time_channel_weights`` optionally restricts that early profile to
    selected field channels.
    ``late_time_weight`` emphasizes late nonzero field times with a quadratic
    time profile. ``late_time_start`` can gate that profile to a final time
    interval while preserving the original profile when it is zero.
    ``late_time_sample_weights`` optionally applies that profile per sample,
    which allows a material-conditional temporal objective without changing
    the base field loss for other samples.
    ``late_time_channel_weights`` optionally restricts that late profile to
    selected field channels.
    ``late_time_additive_weight`` adds a separately normalized late-field MSE
    without reweighting the base field or spatial-gradient objectives. Its
    start, channel, and sample weights can be restricted independently.
    ``entry_field_weight`` adds a supervised loss on the time-zero field
    reconstructed from the predicted stage-entry state.
    ``state_block_weights`` and ``state_stage_weights`` optionally reweight
    normalized state errors by state block and transition stage.
    ``field_sample_channel_weights`` supplies optional per-sample channel weights
    for known material-conditional objectives.
    ``field_stage_weights`` supplies optional normalized weights for the decoded
    exchange fields in their causal order.
    ``field_sample_stage_weights`` supplies optional per-sample stage weights
    for material-conditional objectives.
    The default is zero to preserve the original HRO objective exactly.
    """
    if field_weight < 0 or gradient_weight < 0 or curvature_weight < 0:
        raise ValueError('Loss weights must be nonnegative')
    if entry_time_weight < 0:
        raise ValueError('Entry time weight must be nonnegative')
    if entry_time_channel_weights is not None:
        entry_channel_weights=torch.as_tensor(entry_time_channel_weights,dtype=torch.float64)
        if entry_channel_weights.shape!=(2,) or not torch.isfinite(entry_channel_weights).all() or torch.any(entry_channel_weights<0) or not torch.any(entry_channel_weights>0):
            raise ValueError('Entry time channel weights must be two finite nonnegative values with one positive value')
    if late_time_weight < 0:
        raise ValueError('Late time weight must be nonnegative')
    if not torch.isfinite(torch.as_tensor(late_time_start, dtype=torch.float64)) or not 0. <= float(late_time_start) < 1.:
        raise ValueError('Late time start must be finite and in [0,1)')
    if late_time_channel_weights is not None:
        late_channel_weights=torch.as_tensor(late_time_channel_weights,dtype=torch.float64)
        if late_channel_weights.shape!=(2,) or not torch.isfinite(late_channel_weights).all() or torch.any(late_channel_weights<0) or not torch.any(late_channel_weights>0):
            raise ValueError('Late time channel weights must be two finite nonnegative values with one positive value')
    if late_time_additive_weight < 0:
        raise ValueError('Additive late-time weight must be nonnegative')
    if not torch.isfinite(torch.as_tensor(late_time_additive_start, dtype=torch.float64)) or not 0. <= float(late_time_additive_start) < 1.:
        raise ValueError('Additive late-time start must be finite and in [0,1)')
    if late_time_additive_channel_weights is not None:
        additive_channel_weights=torch.as_tensor(late_time_additive_channel_weights,dtype=torch.float64)
        if additive_channel_weights.shape!=(2,) or not torch.isfinite(additive_channel_weights).all() or torch.any(additive_channel_weights<0) or not torch.any(additive_channel_weights>0):
            raise ValueError('Additive late-time channel weights must be two finite nonnegative values with one positive value')
    if entry_field_weight < 0:
        raise ValueError('Entry field weight must be nonnegative')
    if state_block_weights is not None:
        block_weights=torch.as_tensor(state_block_weights,dtype=torch.float64)
        if block_weights.shape!=(len(BLOCKS),) or not torch.isfinite(block_weights).all() or torch.any(block_weights<0) or not torch.any(block_weights>0):
            raise ValueError('State block weights must match the eight finite nonnegative blocks with one positive value')
    if state_stage_weights is not None:
        stage_weights=torch.as_tensor(state_stage_weights,dtype=torch.float64)
        if stage_weights.ndim!=1 or stage_weights.shape[0]!=prediction['states'].shape[1] or not torch.isfinite(stage_weights).all() or torch.any(stage_weights<0) or not torch.any(stage_weights>0):
            raise ValueError('State stage weights must match the state transition count with one positive value')
    if curvature_scale is not None and curvature_scale <= 0:
        raise ValueError('Curvature scale must be positive')
    if curvature_channel_weights is not None:
        channel_weights=torch.as_tensor(curvature_channel_weights,dtype=torch.float64)
        if channel_weights.shape!=(2,) or not torch.isfinite(channel_weights).all() or torch.any(channel_weights<0) or not torch.any(channel_weights>0):
            raise ValueError('Curvature channel weights must be two finite nonnegative values with one positive value')
    if field_channel_weights is not None:
        field_weights=torch.as_tensor(field_channel_weights,dtype=torch.float64)
        if field_weights.shape!=(2,) or not torch.isfinite(field_weights).all() or torch.any(field_weights<0) or not torch.any(field_weights>0):
            raise ValueError('Field channel weights must be two finite nonnegative values with one positive value')
    if field_sample_channel_weights is not None:
        sample_field_weights=torch.as_tensor(field_sample_channel_weights,dtype=torch.float64)
        if sample_field_weights.shape!=(prediction['states'].shape[0],2) or not torch.isfinite(sample_field_weights).all() or torch.any(sample_field_weights<0) or not torch.all(torch.any(sample_field_weights>0,dim=1)):
            raise ValueError('Per-sample field weights must have shape [batch,2] with one positive value per sample')
    if late_time_sample_weights is not None:
        sample_late_weights=torch.as_tensor(late_time_sample_weights,dtype=torch.float64)
        if sample_late_weights.shape != (prediction['states'].shape[0],) or not torch.isfinite(sample_late_weights).all() or torch.any(sample_late_weights < 0):
            raise ValueError('Per-sample late-time weights must have shape [batch] with finite nonnegative values')
    if late_time_additive_sample_weights is not None:
        sample_additive_weights=torch.as_tensor(late_time_additive_sample_weights,dtype=torch.float64)
        if sample_additive_weights.shape != (prediction['states'].shape[0],) or not torch.isfinite(sample_additive_weights).all() or torch.any(sample_additive_weights < 0):
            raise ValueError('Per-sample additive late-time weights must have shape [batch] with finite nonnegative values')
    if field_stage_weights is not None:
        stage_field_weights=torch.as_tensor(field_stage_weights,dtype=torch.float64)
        expected_field_count = prediction['fields'].shape[1] if 'fields' in prediction else 0
        if stage_field_weights.shape != (expected_field_count,) or not torch.isfinite(stage_field_weights).all() or torch.any(stage_field_weights<0) or not torch.any(stage_field_weights>0):
            raise ValueError('Field stage weights must match the decoded field count with one positive value')
    if field_sample_stage_weights is not None:
        sample_stage_weights=torch.as_tensor(field_sample_stage_weights,dtype=torch.float64)
        expected_field_count = prediction['fields'].shape[1] if 'fields' in prediction else 0
        if sample_stage_weights.shape != (prediction['states'].shape[0], expected_field_count) or not torch.isfinite(sample_stage_weights).all() or torch.any(sample_stage_weights<0) or not torch.all(torch.any(sample_stage_weights>0,dim=1)):
            raise ValueError('Per-sample field stage weights must match [batch, field count] with one positive value per sample')
    if prediction['states'].shape!=state_truth.shape:raise ValueError('State supervision shape mismatch')
    error=(prediction['states']-state_truth)/state_scale[:515]
    block_stage_losses=torch.stack([error[...,sl].square().mean(dim=-1) for sl in BLOCKS.values()],dim=-1)
    if state_block_weights is None:
        block_weight_tensor=1.
    else:
        block_weight_tensor=(block_weights*len(BLOCKS)/block_weights.sum()).to(error).view(1,1,-1)
    if state_stage_weights is None:
        stage_weight_tensor=1.
    else:
        stage_weight_tensor=(stage_weights*stage_weights.shape[0]/stage_weights.sum()).to(error).view(1,-1,1)
    state_loss=(block_stage_losses*block_weight_tensor*stage_weight_tensor).mean()
    result={'state':state_loss}
    if field_truth is not None:
        if 'fields' not in prediction or prediction['fields'].shape!=field_truth.shape:raise ValueError('Field supervision shape mismatch')
        if field_scale is None or field_scale.shape!=(2,) or torch.any(field_scale<=0):raise ValueError('Train-only field scale required')
        scaled=(prediction['fields']-field_truth)/field_scale[None,None,:,None,None]
        if field_channel_weights is not None:
            normalized_field_weights=field_weights.to(scaled)*2/field_weights.sum()
            field_weight_tensor=normalized_field_weights.view(1,1,2,1,1)
        else:
            field_weight_tensor=1.
        if field_sample_channel_weights is not None:
            normalized_sample_weights=sample_field_weights.to(scaled)*2/sample_field_weights.sum(dim=1,keepdim=True)
            field_weight_tensor=field_weight_tensor*normalized_sample_weights.view(-1,1,2,1,1)
        if field_stage_weights is not None:
            normalized_stage_weights=stage_field_weights.to(scaled)*scaled.shape[1]/stage_field_weights.sum()
            field_weight_tensor=field_weight_tensor*normalized_stage_weights.view(1,-1,1,1,1)
        if field_sample_stage_weights is not None:
            normalized_sample_stage_weights=sample_stage_weights.to(scaled)*scaled.shape[1]/sample_stage_weights.sum(dim=1,keepdim=True)
            field_weight_tensor=field_weight_tensor*normalized_sample_stage_weights.view(-1,scaled.shape[1],1,1,1)
        if entry_time_weight or late_time_weight or late_time_additive_weight:
            if times is None or times.ndim != 1 or len(times) != scaled.shape[3] or not torch.isfinite(times).all():
                raise ValueError('Increasing field times are required for entry weighting')
            if torch.any(times < 0) or torch.any(times > 1) or not torch.all(torch.diff(times) > 0):
                raise ValueError('Field times must increase within [0,1]')
            time_points=times[1:]
            if entry_time_channel_weights is None:
                entry_component=entry_time_weight*torch.exp(-4.*time_points).view(1,-1)
            else:
                normalized_entry_weights=entry_channel_weights*2/entry_channel_weights.sum()
                entry_component=entry_time_weight*normalized_entry_weights.view(-1,1)*torch.exp(-4.*time_points).view(1,-1)
            if float(late_time_start) == 0.:
                late_profile=time_points.square()
            else:
                late_profile=((time_points-float(late_time_start))/(1.-float(late_time_start))).clamp_min(0.).clamp_max(1.).square()
            if late_time_channel_weights is None:
                late_component=late_time_weight*late_profile.view(1,-1)
            else:
                normalized_late_weights=late_channel_weights*2/late_channel_weights.sum()
                late_component=late_time_weight*normalized_late_weights.view(-1,1)*late_profile.view(1,-1)
            if late_time_sample_weights is None:
                temporal_weights=1.+entry_component+late_component
                temporal_weights=temporal_weights*temporal_weights.numel()/temporal_weights.sum()
                temporal_weight_tensor=temporal_weights.to(scaled).view(1,1,temporal_weights.shape[0],-1,1)
            else:
                temporal_weights=(1.+entry_component.unsqueeze(0)+
                                  late_component.unsqueeze(0)*sample_late_weights.to(scaled).view(-1,1,1))
                temporal_weights=temporal_weights*temporal_weights.shape[-2]/temporal_weights.sum(dim=(-2,-1),keepdim=True)*temporal_weights.shape[-1]
                temporal_weight_tensor=temporal_weights.to(scaled).view(temporal_weights.shape[0],1,temporal_weights.shape[1],temporal_weights.shape[2],1)
        else:
            temporal_weight_tensor=1.
        if entry_field_weight:
            result['entry_field']=(scaled[:,:,:,0].square()*field_weight_tensor[...,0]).mean()
        # Time zero is an input constraint; omit it from supervised future error.
        result['field']=(scaled[:,:,:,1:].square()*field_weight_tensor*temporal_weight_tensor).mean()
        if positions is None or len(positions)<2 or not torch.all(torch.diff(positions)>0):raise ValueError('Increasing spatial grid required')
        result['spatial_gradient']=(torch.diff(scaled[:,:,:,1:],dim=-1).div(torch.diff(positions)).square()*field_weight_tensor*temporal_weight_tensor).mean()
        if late_time_additive_weight:
            additive_times=times[1:]
            additive_profile=((additive_times-float(late_time_additive_start))/(1.-float(late_time_additive_start))).clamp_min(0.).clamp_max(1.).square()
            if late_time_additive_channel_weights is None:
                additive_channel_weights=torch.ones(2,dtype=scaled.dtype,device=scaled.device)
            else:
                additive_channel_weights=additive_channel_weights.to(scaled)
            if late_time_additive_sample_weights is None:
                additive_sample_weights=torch.ones(scaled.shape[0],dtype=scaled.dtype,device=scaled.device)
            else:
                additive_sample_weights=sample_additive_weights.to(scaled)
            additive_weights=(additive_sample_weights.view(-1,1,1,1,1)*
                              additive_channel_weights.view(1,1,2,1,1)*
                              additive_profile.to(scaled).view(1,1,1,-1,1))
            additive_error=scaled[:,:,:,1:].square()
            additive_denominator=(additive_sample_weights.sum()*additive_channel_weights.sum()*
                                  additive_profile.to(scaled).sum()*additive_error.shape[1]*additive_error.shape[-1])
            result['late_time_additive']=(additive_error*additive_weights).sum()/additive_denominator.clamp_min(torch.finfo(scaled.dtype).tiny)
        if curvature_weight:
            if len(positions)<3:
                raise ValueError('At least three spatial points are required for curvature loss')
            spacing=torch.diff(positions)
            predicted_gradient=torch.diff(scaled[:,:,:,1:],dim=-1)/spacing
            truth_scaled=field_truth/field_scale[None,None,:,None,None]
            truth_gradient=torch.diff(truth_scaled[:,:,:,1:],dim=-1)/spacing
            denominator=(spacing[:-1]+spacing[1:])/2
            predicted_curvature=torch.diff(predicted_gradient,dim=-1)/denominator
            truth_curvature=torch.diff(truth_gradient,dim=-1)/denominator
            scale=(truth_curvature.detach().square().mean().sqrt().clamp_min(1.)
                   if curvature_scale is None else
                   torch.as_tensor(curvature_scale,dtype=truth_curvature.dtype,device=truth_curvature.device))
            curvature_error=((predicted_curvature-truth_curvature)/scale).square()
            if curvature_channel_weights is not None:
                weights=channel_weights.to(curvature_error).view(1,1,2,1,1)
                weights=weights*2/weights.sum()
                curvature_error=curvature_error*weights
            curvature_error=curvature_error*temporal_weight_tensor
            result['spatial_curvature']=curvature_error.mean()
    total=(state_loss+field_weight*result.get('field',0.)+
           gradient_weight*result.get('spatial_gradient',0.)+
           curvature_weight*result.get('spatial_curvature',0.)+
           late_time_additive_weight*result.get('late_time_additive',0.)+
           entry_field_weight*result.get('entry_field',0.))
    if not torch.isfinite(total):raise RuntimeError('Nonfinite joint loss')
    result['total']=total
    return result
