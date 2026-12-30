"""python src/lenet/train.py LR STEPS TOTAL OUT   (STEPS < TOTAL: pilot run)"""
import sys,time,numpy as np,torch;sys.path.insert(0,"src/lenet");from net import LENet
lr,S,TOT,OUT=float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4];torch.manual_seed(3)
z=np.load("train.npz");X,T=z["x"],z["c"];N=len(X)-256;m=LENet(1);o=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=1e-4);r=np.random.default_rng(0);t0=time.time();run=0
f=lambda a:torch.from_numpy(np.ascontiguousarray(a)[:,None]).float()/255
def val():
    with torch.no_grad():return np.mean([(m(f(X[j:j+32]))-f(T[j:j+32])).abs().mean().item() for j in range(N,N+256,32)])
for n in range(S):
    for g in o.param_groups:g["lr"]=lr*min(1,(n+1)/200)*(.5+.5*np.cos(np.pi*n/TOT))+1e-6
    j=np.sort(r.integers(0,N,16));x=X[j];y=T[j];k=r.integers(4);x=np.rot90(x,k,(1,2));y=np.rot90(y,k,(1,2))
    if r.random()<.5:x=x[:,::-1];y=y[:,::-1]
    l=(m(f(x))-f(y)).abs().mean();o.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);o.step();run=.98*run+.02*l.item()
    if (n+1)%500==0:print(n+1,round(run,4),round(val(),4),round(time.time()-t0),flush=True)
print("lr",lr,"steps",S,"val",val(),"s",round(time.time()-t0));torch.save(m.state_dict(),OUT)
