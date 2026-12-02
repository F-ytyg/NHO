import argparse, random, time
import torch
from torch import nn

def seed_all(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1=nn.Linear(20,64); self.act=nn.Tanh(); self.fc2=nn.Linear(64,1)
    def forward(self,x):
        h=self.act(self.fc1(x)); return self.fc2(h),h

class NeuroHomeoAdamW(torch.optim.AdamW):
    def __init__(self, params, **kw):
        super().__init__(params, **kw); self.gains={}
    @torch.no_grad()
    def set_gain(self,p,g): self.gains[p]=g.detach().to(p).clamp(.5,2.)
    @torch.no_grad()
    def step(self,closure=None):
        old={p:p.detach().clone() for group in self.param_groups for p in group["params"] if p.grad is not None and p in self.gains}
        loss=super().step(closure)
        for p,prev in old.items():
            g=self.gains[p]
            if p.ndim>1: g=g.reshape([-1]+[1]*(p.ndim-1))
            p.copy_(prev+(p-prev)*g)
        self.gains.clear()
        return loss

def data(n=2048, seed=7):
    gen=torch.Generator().manual_seed(seed); x=torch.randn(n,20,generator=gen)
    y=.7*x[:,0:1]-.4*x[:,1:2]+torch.sin(1.5*x[:,2:3])+.25*x[:,3:4]*x[:,4:5]+.05*torch.randn(n,1,generator=gen)
    return x,y

def run(method,seed,steps,device,lam,alpha):
    seed_all(seed); x,y=data(); x=x.to(device); y=y.to(device)
    model=MLP().to(device)
    opt=(torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4) if method=="adamw"
         else NeuroHomeoAdamW(model.parameters(),lr=1e-3,weight_decay=1e-4))
    tx,ty=x[:1792],y[:1792]; vx,vy=x[1792:],y[1792:]
    ema=target=None; losses=[]; start=time.time()
    for step in range(steps):
        ids=torch.randint(len(tx),(128,),device=device); xb,yb=tx[ids],ty[ids]
        pred,h=model(xb); loss=nn.functional.mse_loss(pred,yb)
        if method=="neurohomeo":
            a=h.detach().mean(0)
            if ema is None: ema=a.clone(); target=a.mean().expand_as(a).clone()
            else: ema.mul_(1-alpha).add_(a,alpha=alpha)
            sig=torch.tanh((target-ema)/(ema.std(unbiased=False)+1e-3))
            gain=torch.exp(lam*sig).clamp(.5,2.)
            opt.set_gain(model.fc1.weight,gain); opt.set_gain(model.fc1.bias,gain)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        losses.append(loss.item())
    model.eval()
    with torch.no_grad(): mse=nn.functional.mse_loss(model(vx)[0],vy).item()
    return mse, sum(losses[-50:])/min(50,len(losses)),time.time()-start

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--steps",type=int,default=500); ap.add_argument("--seeds",type=int,default=3)
    ap.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--lambda-homeo",type=float,default=.2); ap.add_argument("--alpha",type=float,default=.01)
    a=ap.parse_args(); print(f"device={a.device}, steps={a.steps}, seeds={a.seeds}")
    for method in ("adamw","neurohomeo"):
        rows=[]
        for s in range(a.seeds):
            r=run(method,s+1,a.steps,a.device,a.lambda_homeo,a.alpha); rows.append(r)
            print(f"{method:12s} seed={s+1} test_mse={r[0]:.6f} train_last50={r[1]:.6f} time={r[2]:.1f}s")
        print(f"{method:12s} mean_test_mse={sum(r[0] for r in rows)/len(rows):.6f}\n")
if __name__=="__main__":
    main()
