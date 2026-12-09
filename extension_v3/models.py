"""Adapters around pinned official DeepHalo and capacity-controlled own model."""
import importlib.util
from pathlib import Path
import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('v2models',ROOT.parent/'extension_v2/models.py')
v2=importlib.util.module_from_spec(spec);spec.loader.exec_module(v2)
spec=importlib.util.spec_from_file_location('official_halo',ROOT.parent/'deephalo_upstream/DeepHalo-Code/Model/FeatureBased.py')
upstream=importlib.util.module_from_spec(spec);spec.loader.exec_module(upstream)
persistence=v2.persistence

class Net(nn.Module):
    def __init__(self,attributes,kind):
        super().__init__();self.kind=kind
        if kind.startswith('deephalo'):
            self.net=upstream.DeepHalo(n=1,input_dim=attributes,H=4,L=int(kind[-1]),embed=32,dropout=0)
        else:
            self.net=v2.OffsetSetNet(attributes,context=False,residual=True)
            self.net.head=nn.Sequential(nn.Linear(32,63),nn.ReLU(),nn.Linear(63,1))
            nn.init.zeros_(self.net.head[-1].weight);nn.init.zeros_(self.net.head[-1].bias)
    def forward(self,x,past,mask=None):
        if not self.kind.startswith('deephalo'):return self.net(x,past,mask)
        if mask is not None and not mask.all():raise ValueError('Physically remove masked alternatives first')
        lengths=torch.full((len(x),),x.shape[1],device=x.device,dtype=torch.long)
        return self.net(x,lengths)[1]

class Fit(v2.Fit):
    def __init__(self,kind,**kwargs):
        super().__init__(**kwargs);self.kind=kind
    def fit(self,*args):
        # Reuse exactly the audited v2 training loop with a scoped factory substitution.
        original=v2.OffsetSetNet
        def factory(attributes,*unused):
            v2.OffsetSetNet=original
            try:return Net(attributes,self.kind)
            finally:v2.OffsetSetNet=factory
        v2.OffsetSetNet=factory
        try:return super().fit(*args)
        finally:v2.OffsetSetNet=original
    def predict(self,X,mask=None):
        if mask is None or mask.all():return super().predict(X)
        if not mask.any(1).all():raise ValueError('Empty competitive set')
        out=np.zeros((len(X),X.shape[2]))
        for pattern in np.unique(mask,axis=0):
            rows=np.flatnonzero((mask==pattern).all(1));cols=np.flatnonzero(pattern)
            xx=X[rows][:,:,cols].copy()
            pp=persistence(xx);xx[:,0,:]=pp
            out[np.ix_(rows,cols)]=super().predict(xx)
        return out
    def save(self,path):
        torch.save(dict(state=self.model.state_dict(),mean=self.mean,scale=self.scale,config=self.config,kind=self.kind,best_epoch=self.best_epoch,attributes=self.mean.shape[-1]),path)
