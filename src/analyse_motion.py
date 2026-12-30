"""Reading rates, 95% bootstrap intervals and paired exact tests for bench2.py output."""
import json,sys,numpy as np
from scipy.stats import binomtest
R=[json.loads(l) for l in open(sys.argv[1],encoding="utf8")];n=len(R);rng=np.random.default_rng(5);I=rng.integers(0,n,(10000,n))
f=lambda q,ks:np.array([any(r["d"][q+"|"+k][0] for k in ks) for r in R])
S={"original":["raw"],"networks G and S":["raw","gray","struct_x15","struct"],"network M":["raw","ms1","mg1.5","ms1.5"]}
M={(q,s):f(q,k) for q in ("jsqr","zxing","zbar","opencv","wechat") for s,k in S.items()}
M["jsqr","classical cascade"]=f("jsqr",["raw","rl","sauvola","clahe","unsharp"]);M["jsqr","application policy"]=f("jsqr",["raw","app600","app400"])
ci=lambda v:np.percentile(100*v.astype(float)[I].mean(1),[2.5,97.5]).round(1)
for k,v in M.items():print(*k,int(v.sum()),f"{100*v.mean():.1f}",ci(v))
for a,b in [(("jsqr","network M"),k) for k in M if k!=("jsqr","network M") and (k[0]=="jsqr" or k[1]=="original")]:
    x,y=M[a],M[b];g,l=int((x&~y).sum()),int((~x&y).sum());print(a,"vs",b,f"{100*(x.mean()-y.mean()):.1f}",ci(x.astype(float)-y),g,l,"unadjusted p=%.2g"%(binomtest(g,g+l).pvalue if g+l else 1))
print("wrong payloads:",[(r["id"],k,v[1]) for r in R for k,v in r["d"].items() if v[1]])
