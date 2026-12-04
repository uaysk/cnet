from dataclasses import dataclass

import torch


@dataclass
class ExpertKernels:
    physical: dict
    physical_scale: torch.Tensor
    drop: tuple
    neighbors: int
    longhorn: torch.nn.Module
    local: dict
    local_scale: torch.Tensor

    def infer(self, packet):
        physical = []
        for name,model in self.physical.items():
            window,summary = packet[f'experts/physical-{name}']
            physical.append(model(window.transpose(1,2),summary,packet['experts/physical-basis'])*self.physical_scale)
        matched = []
        for index,(train,square,tie) in enumerate(self.drop):
            query = packet[f'experts/drop-{index}']
            distance = (query.square().sum(-1)[:,None]+square-2.*(query @ train.T)).clamp_min(0.)
            chosen = (distance+tie).topk(min(self.neighbors,len(train)),largest=False,sorted=True).indices
            matched.extend((distance.gather(-1,chosen).float(),chosen))
        occurrence = self.longhorn(packet['experts/longhorn'])[...,3].sigmoid()
        level = []
        for name,model in self.local.items():
            t,s,unit = packet[f'experts/local-{name}']
            level.append(model(t,s,packet['experts/local-anchor'],unit)*self.local_scale)
        outputs = (torch.stack(physical),tuple(matched),occurrence)
        return (*outputs,torch.stack(level)) if level else outputs
