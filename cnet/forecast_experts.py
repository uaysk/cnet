"""Adopted physical traffic and conditional quantile expert operators."""

import torch
from torch import nn
from torch.nn import functional as F


DILATIONS = (1, 3, 9, 17)
QUANTILES = (.1, .5, .9)


class PhysicalMedian(nn.Module):
    def __init__(self, features, summary):
        super().__init__()
        width = 24
        self.start = nn.Conv1d(features, width, 1)
        self.dilated = nn.ModuleList(nn.Conv1d(width, width, 3, dilation=d) for d in DILATIONS)
        self.node = nn.Embedding(3, 4)
        self.readout = nn.Sequential(nn.Linear(width + summary + 4, 48), nn.SiLU(), nn.Linear(48, 6))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, minute, summary, center):
        batch, nodes, steps, channels = minute.shape
        h = self.start(minute.reshape(batch * nodes, steps, channels).transpose(1, 2).contiguous())
        for layer, dilation in zip(self.dilated, DILATIONS, strict=True):
            h = h[..., 2 * dilation:] + torch.nn.functional.silu(layer(h))
        encoding = h[..., -1].reshape(batch, nodes, -1)
        emb = self.node.weight.expand(batch, -1, -1)
        change = .8 * self.readout(torch.cat((encoding, summary, emb), dim=-1)).tanh()
        return (center + change).clamp(0., 14.).expm1()


def interpolate(level, knots):
    # Fixed points [0, .1, .5, .9, 1]. Each segment can be evaluated without sorting.
    levels = level.new_tensor([0.,.1,.5,.9,1.])
    scale = ((level[...,None]-levels[:-1])/(levels[1:]-levels[:-1])).clamp(0.,1.)
    return knots[...,0]+((knots[...,1:]-knots[...,:-1])*scale).sum(-1)


class TrafficHorizonHead(nn.Module):
    def __init__(self, width, entities):
        super().__init__()
        self.entity = nn.Embedding(entities,6)
        self.target = nn.Embedding(6,4)
        self.network = nn.Sequential(nn.Linear(width+10,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,11))
        with torch.no_grad():
            self.network[-1].weight.mul_(.05)
            self.network[-1].bias.copy_(torch.tensor([0.,-2.,-2.,-2.,0.,0.,0.,0.,-1.3,-1.3,-1.3]))

    def forward(self, design, basis, boundary):
        n,e,t = basis.shape
        entity = self.entity.weight[None,:,None,:].expand(n,e,t,-1)
        target = self.target.weight[None,None,:,:].expand(n,e,t,-1)
        output = self.network(torch.cat((design,entity,target),axis=-1))
        low = (basis+output[...,0]).clamp(0.,14.)
        upper = (low+F.softplus(output[...,1])).clamp(max=14.)
        logit, zero = output[...,2],output[...,3]
        hot, zero_probability = logit.sigmoid(),zero.sigmoid()
        body_gaps = F.softplus(output[...,4:8])
        edge = boundary.expand_as(low)[...,None]
        body_points = body_gaps.cumsum(-1)[...,:3]/body_gaps.sum(-1,keepdim=True)*edge
        body = torch.cat((torch.zeros_like(edge),body_points,edge),axis=-1)
        growth = .25+(basis-boundary).clamp(0.,5.)
        steps = F.softplus(output[...,8:11])*growth[...,None]
        tail_points = edge+steps.cumsum(-1)
        tail = torch.cat((edge,tail_points,tail_points[...,-1:]+steps[...,-1:]*.6),axis=-1).clamp(max=14.)
        def lower(q):
            rel = ((q-zero_probability)/(1.-zero_probability).clamp_min(1.e-6)).clamp(0.,1.)
            return interpolate(rel,body)
        def mixture(q):
            under = 1.-hot
            a = lower((q/under.clamp_min(1.e-6)).clamp(0.,1.))
            b = interpolate(((q-under)/hot.clamp_min(1.e-6)).clamp(0.,1.),tail)
            return torch.where(q>under,b,a)
        return (low,upper),(mixture(.5),mixture(.9)),logit,zero,tuple(lower(q) for q in QUANTILES),tuple(
            interpolate(torch.full_like(low,q),tail) for q in QUANTILES)
