"""python src/lenet/analyse.py DATA_DIR MOTION_TEST.jsonl lenet/tmp_out_pub.json [lenet/tmp_out_re.json]"""
import sys,json,csv,os,collections as C,numpy as np;sys.path.insert(0,"src")
from boofcv_analyse import public,T,nz
from scipy.stats import binomtest
D,MO=sys.argv[1:3];norm=lambda t:t.strip().replace("\r\n","\n");rng=np.random.default_rng(7)
acc=C.defaultdict(set);G=C.defaultdict(dict);MM={}
for l in open("data_lists/boofcv/single.jsonl",encoding="utf8"):
    r=json.loads(l);f=r["id"][0]
    for o in r["d"].values():
        for x in o:
            if {public(x),public(x.strip())}&T[f]:acc[f].add(nz(x))
    G["boofcv"][f]={q:(r["d"].get(q+"|raw",[]),r["d"].get(q+"|gray",[])) for q in("jsqr","zxing")}
def good(s,f,t,o):return any((nz(x) in acc[f] or bool({public(x),public(x.strip())}&T[f])) if s=="boofcv" else norm(x)==norm(t) for x in o)
for l in open(MO,encoding="utf8"):
    r=json.loads(l);d=r["d"];G["motion"][r["id"]]={q:(bool(d[q+"|raw"][0]),bool(d[q+"|gray"][0])) for q in("jsqr","zxing")};MM[r["id"]]={q:bool(d[q+"|raw"][0] or d[q+"|ms1"][0]) for q in("jsqr","zxing")}
for s,m in(("synthetic","test"),("zxing","real")):
    R=json.load(open(f"results/{m}/rows.json"));J={(j[0],j[1]):bool(j[2]) for j in json.load(open(f"results/{m}/jsqr.json"))}
    ids=[r["file"] for r in csv.DictReader(open(D+"/synthetic/test.csv",encoding="utf8"))] if s=="synthetic" else [r["id"] for r in R]
    for i,(f,r) in enumerate(zip(ids,R)):G[s][f]=dict(jsqr=(J[i,"raw"],J[i,"gray"]),zxing=(bool(r["d"]["zxing|raw"][0]),bool(r["d"]["zxing|gray"][0])))
def ci(v,cl):
    u,i=np.unique(cl,return_inverse=True);a=np.bincount(i,v.astype(float));b=np.bincount(i);J=rng.integers(0,len(u),(10000,len(u)));return np.percentile(100*a[J].sum(1)/b[J].sum(1),[2.5,97.5]).round(1)
P=[];rows=[["set","decoder","images","original","network G","version","LENet","G minus LENet","low","high","G only","LENet only","p"]]
for name,p in zip(("published","retrained"),sys.argv[3:]):
    O=json.load(open(p))
    for s in("synthetic","boofcv","zxing","motion"):
        E=[o for o in O if o["set"]==s]
        for q in("jsqr","zxing"):
            raw,net,g,mm,cl=[],[],[],[],[]
            for o in E:
                f=o["file"].split("/")[-1][:-4] if s=="motion" else o["file"];a=G[s][f][q]
                if s=="boofcv":
                    ra=good(s,f,"",a[0]);gg=ra if a[0] else good(s,f,"",a[1]);r2=good(s,f,"",o[q+"_raw"]);nn=r2 if o[q+"_raw"] else good(s,f,"",o[q+"_net"])
                else:ra=a[0];gg=a[0] or a[1];r2=good(s,f,o["truth"],o[q+"_raw"]);nn=r2 or good(s,f,o["truth"],o[q+"_net"])
                assert ra==r2 or q=="zxing" or s=="zxing",(s,f,q,ra,r2);raw.append(ra);net.append(nn);g.append(gg);cl.append(f.split("/")[-1] if s=="synthetic" else f);mm.append(MM[f][q] if s=="motion" else 0)
            raw,net,g,mm=map(np.array,(raw,net,g,mm));w,l=int((g&~net).sum()),int((net&~g).sum());pv=binomtest(w,w+l).pvalue if w+l else 1;d=ci(g.astype(float)-net,np.array(cl))
            print(name,s,q,len(E),"raw",round(100*raw.mean(),1),"G",round(100*g.mean(),1),"LENet",round(100*net.mean(),1),ci(net,np.array(cl)),"G-LENet",round(100*(g.mean()-net.mean()),1),d,w,"/",l,"p=%.2g"%pv,*(("M map",round(100*mm.mean(),1)) if s=="motion" else ()))
            rows.append([s,q,len(E),round(100*raw.mean(),1),round(100*g.mean(),1),name,round(100*net.mean(),1),round(100*(g.mean()-net.mean()),1),*d,w,l,"%.2g"%pv])
            if q=="jsqr":P.append((pv,name,s))
m=0
for i,(p,*k) in enumerate(sorted(P)):m=max(m,min(1,p*(8-i)));print("holm",*k,"%.2g"%m)
csv.writer(open("results/lenet_summary.csv","w",newline="")).writerows(rows)
