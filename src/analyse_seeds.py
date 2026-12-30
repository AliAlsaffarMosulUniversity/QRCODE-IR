"""python src/analyse_seeds.py DATA_DIR MOTION_TEST.jsonl
As in boofcv_analyse.py, a payload that differs from an accepted one only by white space is accepted (needs boofcv/single.jsonl)."""
import json,sys,csv,numpy as np;np.set_printoptions(legacy='1.25')
from boofcv_analyse import public,T,nz
D=sys.argv[1];K=["raw","rl","sauvola","clahe","unsharp"];norm=lambda t:t.strip().replace("\r\n","\n")
cl={}
for s,m in(("synthetic","test"),("zxing","real")):
    R=json.load(open(f"results/{m}/rows.json"));J=json.load(open(f"results/{m}/jsqr.json"));n=len(R);v=np.zeros(n,bool)
    for j in J:
        if j[1] in K and j[2]:v[j[0]]=1
    ids=[r["file"] for r in csv.DictReader(open(D+"/synthetic/test.csv",encoding="utf8"))] if s=="synthetic" else [r["id"] for r in R]
    cl[s]=dict(zip(ids,v))
cl["motion"]={}
mt={json.loads(l)["id"]:json.loads(l)["d"] for l in open(sys.argv[2],encoding="utf8")}
cl["motion"]={k:any((d.get("jsqr|"+q) or [0])[0] for q in K) for k,d in mt.items()}
cl["boofcv"]={r["file"]:bool(int(r["jsqr|classical cascade"])) for r in csv.DictReader(open(D+"/boofcv/outcomes_single.csv"))}
runs={};wrong={}
acc={}
for l in open("data_lists/boofcv/single.jsonl",encoding="utf8"):
    r=json.loads(l)
    for o in r["d"].values():
        for x in o:
            if {public(x),public(x.strip())}&T[r["id"][0]]:acc.setdefault(r["id"][0],set()).add(nz(x))
for e in("orig","101","102","103"):
    for a,f,t,st,x in json.load(open(f"tmp/out_{e}.json")):
        if a=="boofcv" and x and {public(x),public(x.strip())}&T[f]:acc.setdefault(f,set()).add(nz(x))
for e in("orig","101","102","103"):
    for a,f,t,st,x in json.load(open(f"tmp/out_{e}.json")):
        g=(nz(x) in acc.get(f,())) if a=="boofcv" else x!="" and norm(x)==norm(t)
        runs.setdefault(a,{}).setdefault(e,{})[f]=g
        if x and not g:wrong.setdefault(a,{}).setdefault(e,[]).append(f)
key=lambda a,f:f.split("/")[-1][:-4] if a=="motion" else f
rows=[["set","images","classical","original","seed_101","seed_102","seed_103","mean","sd","min","max"]]
for a,E in runs.items():
    F=list(E["orig"]);c=np.array([cl[a][key(a,f)] for f in F]);M={e:np.array([E[e][f] for f in F]) for e in E};r=[100*v.mean() for v in M.values()]
    print(a,len(F),"classical %.1f"%(100*c.mean()),{e:(int(v.sum()),round(100*v.mean(),1)) for e,v in M.items()},"mean %.2f sd %.2f"%(np.mean(r),np.std(r,ddof=1)))
    print("   minus classical",{e:(round(100*(v.mean()-c.mean()),1),int((v&~c).sum()),int((c&~v).sum())) for e,v in M.items()},"unlisted",{e:len(v) for e,v in wrong.get(a,{}).items()})
    rows.append([a,len(F),round(100*c.mean(),1)]+[round(x,1) for x in r]+[round(np.mean(r),2),round(np.std(r,ddof=1),2),round(min(r),1),round(max(r),1)])
csv.writer(open("results/seeds_summary.csv","w",newline="")).writerows(rows)
