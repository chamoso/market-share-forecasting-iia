"""Temporal-offset share networks with genuine masked set operations."""
import copy
import numpy as np
import torch
from torch import nn

class OffsetSetNet(nn.Module):
    def __init__(self, attributes, context=True, residual=True, epsilon=1e-4, width=32):
        super().__init__()
        self.context=context; self.residual=residual; self.epsilon=epsilon
        self.encoder=nn.Sequential(nn.Linear(attributes,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(width*(2 if context else 1),width),nn.ReLU(),nn.Linear(width,1))
        if residual:
            nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
    def forward(self,x,past,mask=None):
        if mask is None: mask=torch.ones_like(past,dtype=torch.bool)
        if not mask.any(1).all(): raise ValueError('Empty competitive set')
        # Mask before encoding too: arbitrary padding must never contaminate features.
        z=self.encoder(x.masked_fill(~mask[...,None],0))
        if self.context:
            pool=(z*mask[...,None]).sum(1,keepdim=True)/mask.sum(1)[:,None,None]
            z=torch.cat([z,pool.expand_as(z)],-1)
        logits=self.head(z).squeeze(-1)
        if self.residual:
            p=masked_persistence_torch(past,mask)
            logits=logits+torch.log(p+self.epsilon)
        return logits.masked_fill(~mask,-torch.inf)

def masked_persistence_torch(p,mask):
    p=p*mask; den=p.sum(1,keepdim=True)
    return torch.where(den>0,p/den.clamp(min=1e-30),mask/mask.sum(1,keepdim=True))

def persistence(X,mask=None):
    p=X[:,0,:].copy()
    if mask is None: mask=np.ones_like(p,dtype=bool)
    if not mask.any(1).all(): raise ValueError('Empty competitive set')
    p*=mask; den=p.sum(1,keepdims=True)
    return np.divide(p,den,out=mask.astype(float)/mask.sum(1,keepdims=True),where=den>0)

class Fit:
    def __init__(self,context=True,residual=True,epsilon=1e-4,augment=False,lr=.001,seed=0,max_epochs=180,patience=20):
        self.config=dict(context=context,residual=residual,epsilon=epsilon,augment=augment,lr=lr,seed=seed,max_epochs=max_epochs,patience=patience)
    def tensors(self,X,mask=None):
        raw=np.array(X.transpose(0,2,1),copy=True)
        if mask is None: mask=np.ones((len(X),X.shape[2]),bool)
        past=persistence(X,mask)
        # Keep the share feature consistent with the provided competitive set.
        raw[:,:,0]=past
        z=torch.as_tensor((raw-self.mean)/self.scale,dtype=torch.float32,device=self.device)
        return z,torch.as_tensor(past,dtype=torch.float32,device=self.device),torch.as_tensor(mask,device=self.device)
    def fit(self,X,y,Xv,yv):
        c=self.config; torch.manual_seed(c['seed']); self.device='cuda' if torch.cuda.is_available() else 'cpu'
        torch.use_deterministic_algorithms(True)
        self.mean=X.transpose(0,2,1).mean((0,1),keepdims=True)
        self.scale=X.transpose(0,2,1).std((0,1),keepdims=True).clip(min=1e-6)
        x,p,m=self.tensors(X); v,pv,mv=self.tensors(Xv)
        target=torch.tensor(y,dtype=torch.float32,device=self.device)
        valid=torch.tensor(yv,dtype=torch.float32,device=self.device)
        self.model=OffsetSetNet(X.shape[1],c['context'],c['residual'],c['epsilon']).to(self.device)
        opt=torch.optim.AdamW(self.model.parameters(),lr=c['lr'],weight_decay=1e-4)
        def score():
            with torch.no_grad(): return (self.model(v,pv,mv).softmax(1)-valid).abs().sum(1).mean().item()/2
        best=score(); state=copy.deepcopy(self.model.state_dict()); self.best_epoch=0; stale=0
        for epoch in range(c['max_epochs']):
            self.model.train()
            for ix in torch.randperm(len(x),device=self.device).split(512):
                xx=x[ix]; pp=p[ix]; mm=m[ix]; yy=target[ix]
                if c['augment'] and torch.rand((),device=self.device)<.5:
                    k=int(torch.randint(2,X.shape[2]+1,(),device=self.device).item())
                    cols=torch.randperm(X.shape[2],device=self.device)[:k]
                    xx=xx[:,cols].clone(); pp=pp[:,cols]; mm=mm[:,cols]; yy=yy[:,cols]
                    mass=yy.sum(1); good=mass>0
                    if not good.any(): continue
                    xx=xx[good]; pp=pp[good]; mm=mm[good]; yy=yy[good]/mass[good,None]
                    pp=masked_persistence_torch(pp,mm)
                    xx[:,:,0]=(pp-float(self.mean[0,0,0]))/float(self.scale[0,0,0])
                opt.zero_grad(set_to_none=True)
                loss=-(yy*self.model(xx,pp,mm).log_softmax(1)).sum(1).mean()
                if not torch.isfinite(loss): raise FloatingPointError('Non-finite loss')
                loss.backward(); nn.utils.clip_grad_norm_(self.model.parameters(),5); opt.step()
            self.model.eval(); value=score()
            if value<best-1e-6:
                best=value; state=copy.deepcopy(self.model.state_dict()); self.best_epoch=epoch+1; stale=0
            else: stale+=1
            if stale>=c['patience']: break
        self.model.load_state_dict(state); self.model.eval(); self.validation_tv=best
        return self
    def predict(self,X,mask=None):
        with torch.no_grad():
            x,p,m=self.tensors(X,mask)
            return self.model(x,p,m).softmax(1).cpu().numpy().astype(float)
    def save(self,path):
        torch.save(dict(state=self.model.state_dict(),mean=self.mean,scale=self.scale,config=self.config,best_epoch=self.best_epoch,attributes=self.mean.shape[-1]),path)
