"""Deployment reconstruction from supplied NoCO notebook cell 6.
Only input projection changed to checkpoint config input_dim (28).
Original server B_drug train.py equivalence must be checked with compare_original.py.
"""
import math
import torch
from torch import nn

class RolloutModel(nn.Module):
    def __init__(self,cfg):
        super().__init__(); d=cfg['d_model']; z=cfg['latent_dim']; self.k=cfg['horizon']
        self.projection=nn.Linear(cfg['input_dim'],d)
        pos=torch.arange(cfg['steps']+self.k,dtype=torch.float32)[:,None]; div=torch.exp(torch.arange(0,d,2)*(-math.log(10000.)/d))
        pe=torch.zeros(len(pos),d); pe[:,0::2]=torch.sin(pos*div); pe[:,1::2]=torch.cos(pos*div[:pe[:,1::2].shape[1]])
        self.register_buffer('position',pe[None])
        layer=nn.TransformerEncoderLayer(d,cfg['heads'],dim_feedforward=4*d,dropout=cfg['dropout'],activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,cfg['layers'],norm=nn.LayerNorm(d),enable_nested_tensor=False)
        self.to_latent=nn.Sequential(nn.Linear(d,z),nn.LayerNorm(z))
        self.transition=nn.Sequential(nn.Linear(z,2*z),nn.GELU(),nn.Linear(2*z,z))
        nn.init.normal_(self.transition[-1].weight,std=.01); nn.init.zeros_(self.transition[-1].bias)
        self.decoder=nn.Sequential(nn.Linear(z,z),nn.GELU(),nn.Linear(z,1))
    def encode(self,x):
        t=x.shape[1]; mask=torch.ones(t,t,dtype=torch.bool,device=x.device).triu(1)
        return self.to_latent(self.encoder(self.projection(x)+self.position[:,:t],mask=mask))
    def forward(self,history):
        z=self.encode(history)[:,-1]; current=self.decoder(z).squeeze(-1); states=[]
        for _ in range(self.k):
            z=z+self.transition(z); states.append(z)
        states=torch.stack(states,dim=1)
        return self.decoder(states).squeeze(-1),states,current
    @torch.no_grad()
    def teacher(self,history,future):
        # Causal encoded future states. Stop gradient; teacher sees training future inputs only.
        return self.encode(torch.cat([history,future],dim=1))[:,history.shape[1]:].detach()
