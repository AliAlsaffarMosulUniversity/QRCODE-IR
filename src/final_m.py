import json,numpy as np;from casc import load;from scipy.stats import binomtest
rng=np.random.default_rng(11);rows,ok,b,ms,cd=load("test");n=len(rows);M={k:np.zeros(n,bool) for k in("ms1","mg1.5","ms1.5")};bad=0
for p in range(5):
    for i,v,a,w,t in json.load(open(f"results/test_m{p}/jsqr.json")):M[v][p*270+i]=a;bad+=w
raw=ok["jsqr|raw"];new=raw|M["ms1"]|M["mg1.5"]|M["ms1.5"];old=np.any([ok["jsqr|"+k] for k in("raw","gray","struct_x15","struct")],0);g=np.array([r["id"] for r in rows])
def ci(v):s=np.array([v[g==i].mean() for i in np.unique(g)]);return np.percentile(100*s[rng.integers(0,len(s),(10000,len(s)))].mean(1),[2.5,97.5]).round(1)
print("raw %.1f old %.1f new %.1f"%(100*raw.mean(),100*old.mean(),100*new.mean()),ci(new.astype(float)),"diff",round(100*(new.mean()-old.mean()),1),ci(new.astype(float)-old),(new&~old).sum(),(old&~new).sum(),binomtest(int((new&~old).sum()),int((new^old).sum())).pvalue,"ms1 alone %.1f"%(100*M["ms1"].mean()),"bad",bad)
print({c:(round(100*old[cd==c].mean(),1),round(100*new[cd==c].mean(),1)) for c in dict.fromkeys(cd)})
