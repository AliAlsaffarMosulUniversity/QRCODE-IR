from common import *; from multiprocessing import Pool; import time
NP=8;P_=160
def one(s):
    r=np.random.default_rng([1001,s]);t,x,w,k,P=scene(r)
    if r.random()<.3: # stronger perspective, applied to target too
        d=r.uniform(40,260);x=persp(x,d,r);w=255-persp(255-w[...,None].repeat(3,2),d,r)[...,0]
    c=gray(x);a=[];b=[];e=[]
    ys,xs=np.where(w<128);
    for h in range(2):
        g=gray(train_degrade(x,r))
        for _ in range(NP//2):
            j=r.integers(len(ys));y0=int(np.clip(ys[j]-r.integers(20,P_-20),0,S-P_));x0=int(np.clip(xs[j]-r.integers(20,P_-20),0,S-P_));s_=np.s_[y0:y0+P_,x0:x0+P_]
            a.append(g[s_]);b.append(w[s_]);e.append(c[s_])
    return np.array(a),np.array(b),np.array(e)
if __name__=="__main__":
    t=time.time()
    with Pool(2) as p:o=p.map(one,range(3000),chunksize=50)
    np.savez("train.npz",x=np.concatenate([i[0] for i in o]),m=np.concatenate([i[1] for i in o]),c=np.concatenate([i[2] for i in o]));print(time.time()-t)
    r=np.random.default_rng(5);t_,x,w,k,P=scene(r);cv2.imwrite("sheet.jpg",np.vstack([np.hstack([cv2.resize(degrade(x,c,r),(320,320)) for c in CONDS[i:i+3]]) for i in (0,3,6)]))
