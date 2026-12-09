"""Established neural/compositional comparators, not claimed as new methods."""
import copy
import numpy as np
import torch
from torch import nn

class ShareNet(nn.Module):
    def __init__(self,a,b,kind,width=32):
        super().__init__();self.kind=kind
        if kind=='mnl':self.head=nn.Linear(a,1)
        elif kind=='dirichlet':self.head=nn.Linear(a*b,b)
        elif kind=='shared_mlp':self.head=nn.Sequential(nn.Linear(a,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU(),nn.Linear(width,1))
        elif kind in ('deepsets','attention'):
            self.encoder=nn.Sequential(nn.Linear(a,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU())
            if kind=='attention':
                self.attention=nn.MultiheadAttention(width,4,batch_first=True,dropout=0)
                self.norm=nn.LayerNorm(width)
            self.head=nn.Sequential(nn.Linear(width*2,width),nn.ReLU(),nn.Linear(width,1))
        else:raise ValueError(kind)
    def forward(self,x):
        if self.kind=='dirichlet':return torch.nn.functional.softplus(self.head(x.flatten(1)))+1e-3
        if self.kind in ('mnl','shared_mlp'):return self.head(x).squeeze(-1)
        z=self.encoder(x)
        if self.kind=='attention':
            attended,_=self.attention(z,z,z,need_weights=False)
            z=self.norm(z+attended)
        pooled=z.mean(1,keepdim=True).expand_as(z)
        return self.head(torch.cat([z,pooled],dim=-1)).squeeze(-1)
    def probability(self,x):
        z=self(x)
        return z/z.sum(1,keepdim=True) if self.kind=='dirichlet' else z.softmax(1)

class NeuralFit:
    def __init__(self,kind,width=32,lr=.001,seed=0,max_epochs=180,patience=20):
        self.kind=kind;self.width=width;self.lr=lr;self.seed=seed;self.max_epochs=max_epochs;self.patience=patience
    def _tensor(self,X):
        z=X.transpose(0,2,1)
        return torch.tensor((z-self.mean)/self.scale,dtype=torch.float32,device=self.device)
    def fit(self,X,y,Xv,yv):
        torch.manual_seed(self.seed);np.random.seed(self.seed)
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        self.mean=X.transpose(0,2,1).mean(axis=(0,1),keepdims=True)
        self.scale=X.transpose(0,2,1).std(axis=(0,1),keepdims=True).clip(min=1e-6)
        x=self._tensor(X);v=self._tensor(Xv)
        target=torch.tensor(y,dtype=torch.float32,device=self.device)
        valid=torch.tensor(yv,dtype=torch.float32,device=self.device)
        if self.kind=='dirichlet':
            target=target.clamp(min=1e-5);target=target/target.sum(1,keepdim=True)
        self.model=ShareNet(X.shape[1],X.shape[2],self.kind,self.width).to(self.device)
        optimizer=torch.optim.AdamW(self.model.parameters(),lr=self.lr,weight_decay=1e-4)
        best=float('inf');stale=0;state=None
        for epoch in range(self.max_epochs):
            self.model.train()
            order=torch.randperm(len(x),device=self.device)
            for ix in order.split(512):
                optimizer.zero_grad(set_to_none=True);z=self.model(x[ix]);yy=target[ix]
                if self.kind=='dirichlet':
                    objective=-(torch.lgamma(z.sum(1))-torch.lgamma(z).sum(1)+((z-1)*yy.log()).sum(1)).mean()
                else:objective=-(yy*z.log_softmax(1)).sum(1).mean()
                if not torch.isfinite(objective):raise FloatingPointError('Non-finite training loss')
                objective.backward();nn.utils.clip_grad_norm_(self.model.parameters(),5);optimizer.step()
            self.model.eval()
            with torch.no_grad():score=(self.model.probability(v)-valid).abs().sum(1).mean().item()/2
            if score<best-1e-6:
                best=score;state=copy.deepcopy(self.model.state_dict());stale=0;self.best_epoch=epoch+1
            else:stale+=1
            if stale>=self.patience:break
        self.model.load_state_dict(state);self.model.eval();self.validation_tv=best
        self.parameters=sum(p.numel() for p in self.model.parameters())
        return self
    def predict(self,X):
        with torch.no_grad():return self.model.probability(self._tensor(X)).cpu().numpy().astype(float)
