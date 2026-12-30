import os,json,numpy as np,collections as C
def load(m):
    if not os.path.isdir(m):m="results/"+m  # published outputs when the set was not re-run
    rows=json.load(open(m+"/rows.json"));js=json.load(open(m+"/jsqr.json"));n=len(rows)
    ok={};bad={};ms={}
    for r_i,r in enumerate(rows):
        for k,(a,b) in r["d"].items():ok.setdefault(k,np.zeros(n,bool))[r_i]=a;bad.setdefault(k,np.zeros(n,bool))[r_i]=b
    for i,v,a,b,t in js:
        k="jsqr|"+v;ok.setdefault(k,np.zeros(n,bool))[i]=a;bad.setdefault(k,np.zeros(n,bool))[i]=b;ms.setdefault(k,np.zeros(n))[i]=t
    return rows,ok,bad,ms,np.array([r["cond"] for r in rows])
def greedy(ok,d,cands,K):
    o=["raw"];cov=ok[d+"|raw"].copy()
    while len(o)<K:
        g=[(int((ok[d+"|"+c]&~cov).sum()),c) for c in cands if c not in o]+[(0,"")];g=max(g)
        if g[0]==0:break
        o.append(g[1]);cov|=ok[d+"|"+g[1]]
        yield list(o),cov.mean()
if __name__=="__main__":
    rows,ok,bad,ms,cd=load("val")
    print(ok["jsqr|raw"].mean(),(ok["jsqr|raw"]|ok["jsqr|app600"]|ok["jsqr|app400"]).mean())
    cl=["clahe","unsharp","sauvola","rl"]
    for nm,cs in(("classic",cl),("deep",["gray","struct","struct_half","struct_x15"]),("all",cl+["srcnn","gray","struct","struct_half","struct_x15","app600","app400"])):
        print(nm)
        for o,c in greedy(ok,"jsqr",cs,9):print("  ",o[-1],round(100*c,1))
    for d in("zxing","wechat","zbar","opencv"):
        print(d);
        for o,c in greedy(ok,d,["gray","struct","struct_half","struct_x15"],6):print("  ",o[-1],round(100*c,1))
    print({k:round(v.mean()) for k,v in ms.items()},{k:round(v[ok[k]].mean()) for k,v in ms.items()})
