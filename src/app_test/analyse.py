"""python src/app_test/analyse.py app_test/out.jsonl"""
import sys,json,collections as C,numpy as np;sys.path.insert(0,"src")
from boofcv_analyse import public,T,nz
from scipy.stats import binomtest
rows=[json.loads(l) for l in open(sys.argv[1],encoding="utf8")];acc=C.defaultdict(set)
try:
    for l in open("data_lists/boofcv/single.jsonl",encoding="utf8"):
        r=json.loads(l)
        for o in r["d"].values():
            for x in o:
                if {public(x),public(x.strip())}&T[r["id"][0]]:acc[r["id"][0]].add(nz(x))
except FileNotFoundError:pass
ok=lambda f,a:a is not None and (nz(a[0]) in acc[f] or bool({public(a[0]),public(a[0].strip())}&T[f]))
def after(r,K):
    if r["app"]:return ok(r["file"],r["app"])
    return ok(r["file"],next((r[k] for k in K if r.get(k)),None))
N=["gray","struct_x15","struct"];Q=["rl","sauvola","clahe","unsharp"];n=len(rows)
V={k:np.array([after(r,K) for r in rows]) for k,K in dict(application=[],networks=N,classical=Q,both=N+Q).items()}
rng=np.random.default_rng(7);I=rng.integers(0,n,(10000,n));ci=lambda v:np.percentile(100*v.astype(float)[I].mean(1),[2.5,97.5]).round(1)
for k,v in V.items():print(k,v.sum(),n,round(100*v.mean(),1),ci(v),"gain",round(100*(v.mean()-V["application"].mean()),1),ci(v.astype(float)-V["application"]),"added",int((v&~V["application"]).sum()))
g,l=int((V["networks"]&~V["classical"]).sum()),int((V["classical"]&~V["networks"]).sum());print("networks vs classical",g,l,"p=%.2g"%binomtest(g,g+l).pvalue)
print("stage",C.Counter(str(r["stage"])[:4] for r in rows));un=[(r["file"],r["app"]) for r in rows if r["app"] and not ok(r["file"],r["app"])]
print("application output outside the list",len(un),C.Counter(a[1] for _,a in un),"without reference",sum(not T[f] for f,_ in un))
u2=[(r["file"],k,r[k],bool(T[r["file"]])) for r in rows if not r["app"] for k in N+Q if r.get(k) and not ok(r["file"],r[k])];print("later stages outside the list",len(u2))
if "-v" in sys.argv:print(un,u2)
