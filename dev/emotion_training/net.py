"""The emotion network, how photos are varied while training, and the training loop."""
import os
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, time, sys, math, copy
D=os.environ.get("EMOTION_DATA","emotion_data")+"/"
dev="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
class Block(nn.Module):
    def __init__(s,i,o,st):
        super().__init__(); s.c1=nn.Conv2d(i,o,3,st,1,bias=False); s.b1=nn.BatchNorm2d(o); s.c2=nn.Conv2d(o,o,3,1,1,bias=False); s.b2=nn.BatchNorm2d(o)
        s.f1=nn.Linear(o,o//8); s.f2=nn.Linear(o//8,o); s.sk=nn.Sequential(nn.Conv2d(i,o,1,st,bias=False),nn.BatchNorm2d(o)) if st>1 or i!=o else None
    def forward(s,x):
        y=s.b2(s.c2(F.relu(s.b1(s.c1(x))))); y=y*torch.sigmoid(s.f2(F.relu(s.f1(y.mean((2,3))))))[:,:,None,None]
        return F.relu(y+(s.sk(x) if s.sk is not None else x))
class Net(nn.Module):
    def __init__(s,ch,depth,drop=.3):
        super().__init__(); s.cfg=(ch,depth); s.c=nn.Conv2d(1,ch[0],3,1,1,bias=False); s.b=nn.BatchNorm2d(ch[0]); L=[];i=ch[0]
        for o in ch:
            for k in range(depth): L.append(Block(i,o,2 if k==0 else 1)); i=o
        s.L=nn.ModuleList(L); s.d=nn.Dropout(drop); s.f=nn.Linear(i,7)
    def forward(s,x):
        x=F.relu(s.b(s.c(x)))
        for l in s.L: x=l(x)
        return s.f(s.d(x.mean((2,3))))
def load(n): z=np.load(D+n+"96.npz"); return torch.tensor(z["x"]).to(dev),torch.tensor(z["y"]).long().to(dev)
def repair(x):   # the app's contrast repair, on 0..255
    q=torch.sort(x.flatten(1),1)[0]; n=q.shape[1]; lo=q[:,int(.01*n)][:,None,None,None]; hi=q[:,int(.99*n)][:,None,None,None]; r=hi-lo
    return torch.where(r<120,((x-lo)*255/r.clamp(min=20)).clamp(0,255),x)
def norm(x): return x/127.5-1
def center(x): return norm(repair(x[:,None,16:80,16:80].float()))
def aug(x):
    n=len(x); r=lambda a,b:torch.rand(n,device=dev)*(b-a)+a
    an=r(-.22,.22); sc=r(.85,1.2)*(64/96); fl=torch.sign(torch.rand(n,device=dev)-.5); asp=r(.93,1.07)
    th=torch.stack([torch.stack([sc*asp*an.cos()*fl,-sc*an.sin(),r(-.09,.09)],1),torch.stack([sc*an.sin()*fl,sc*an.cos(),r(-.09,.09)],1)],1)
    y=F.grid_sample(x[:,None].float(),F.affine_grid(th,(n,1,64,64),align_corners=False),align_corners=False,padding_mode="border")
    bl=F.avg_pool2d(F.pad(y,(1,1,1,1),mode="replicate"),3,1); a=r(-.8,1.6)[:,None,None,None]; y=(bl+(1-a.clamp(max=0)*0+a)*(y-bl)).clamp(0,255) if torch.rand(1)<.6 else y
    m=y.mean((1,2,3),keepdim=True); y=((y/255).clamp(1e-3,1)**torch.exp(r(-.45,.45))[:,None,None,None])*255
    y=(y-m)*r(.35,1.3)[:,None,None,None]+m*r(.5,1.25)[:,None,None,None]; y=y+torch.randn_like(y)*r(0,7)[:,None,None,None]
    y=repair(y.clamp(0,255)); 
    cx,cy,w=torch.randint(0,64,(n,),device=dev),torch.randint(0,64,(n,),device=dev),torch.randint(0,12,(n,),device=dev); g=torch.arange(64,device=dev)
    k=((g[None]-cx[:,None]).abs()<w[:,None])[:,None,None,:]&((g[None]-cy[:,None]).abs()<w[:,None])[:,None,:,None]; return norm(torch.where(k,y.mean((1,2,3),keepdim=True),y))
@torch.no_grad()
def probs(m,x): m.eval(); return torch.cat([(m(c).softmax(1)+m(c.flip(3)).softmax(1))/2 for c in (center(b) for b in x.split(512))])
def acc(p,y): h=p.argmax(1); return (h==y).float().mean().item(),np.mean([(h[y==c]==c).float().mean().item() for c in range(7)])
def train(m,X,Y,V,W,epochs,name,lr=2e-3,bs=192,soft=None,log=5):
    m.to(dev); ema=copy.deepcopy(m); opt=torch.optim.AdamW(m.parameters(),lr,weight_decay=.03); n=len(X); steps=n//bs; T=epochs*steps; it=0; t0=time.time()
    cw=(1/torch.bincount(Y,minlength=7).float()).sqrt(); cw=cw/(cw[Y].mean())
    for e in range(epochs):
        m.train(); pm=torch.randperm(n,device=dev)
        for i in range(steps):
            for g in opt.param_groups: g["lr"]=lr*min(1,it/(3*steps))*.5*(1+math.cos(math.pi*it/T))+1e-6
            b=pm[i*bs:(i+1)*bs]; x=aug(X[b]); t=F.one_hot(Y[b],7).float()*.9+.1/7; 
            if soft is not None: t=.3*t+.7*soft[b]
            w=cw[Y[b]]; lam=float(np.random.beta(.3,.3)); j=torch.randperm(bs,device=dev); x=lam*x+(1-lam)*x[j]; t=lam*t+(1-lam)*t[j]; w=lam*w+(1-lam)*w[j]
            loss=(-(t*F.log_softmax(m(x),1)).sum(1)*w).mean(); opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),2.); opt.step(); it+=1
            d=min(.998,it/(it+50))
            with torch.no_grad():
                for a,c in zip(ema.state_dict().values(),m.state_dict().values()): a.lerp_(c,1-d) if a.dtype.is_floating_point else a.copy_(c)
        if e%log==log-1 or e==epochs-1: print(f"{name} epoch {e+1} tuning acc %.3f balanced %.3f"%acc(probs(ema,V),W),f"{time.time()-t0:.0f}s",flush=True)
    torch.save({"cfg":m.cfg,"state":{k:v.cpu() for k,v in ema.state_dict().items()}},D+name+".pt"); return ema
