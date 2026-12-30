import json,numpy as np;from casc import load;from scipy.stats import binomtest
CO=["raw","gray","struct_x15","struct"];CL=["raw","rl","sauvola","clahe","unsharp"]
rng=np.random.default_rng(11);out={}
def cas(ok,d,o):return np.any([ok[d+"|"+k] for k in o],0)
def build(ok):
    M={d:ok[d+"|raw"] for d in("jsqr","zxing","zbar","opencv","wechat")}
    M["app"]=cas(ok,"jsqr",["raw","app600","app400"])
    for k in("clahe","unsharp","sauvola","rl","srcnn","gray","struct","struct_x15"):M["jsqr+"+k]=ok["jsqr|"+k]
    M["classic"]=cas(ok,"jsqr",CL);M["raw+G"]=cas(ok,"jsqr",CO[:2]);M["raw+S"]=cas(ok,"jsqr",["raw","struct"]);M["raw+G+S"]=cas(ok,"jsqr",["raw","gray","struct"])
    for d in("jsqr","zxing","zbar","opencv","wechat"):M["prop_"+d]=cas(ok,d,CO)
    return M
def ci(v,g,B=10000):
    u=np.unique(g);s=np.array([v[g==i].mean() for i in u]);b=s[rng.integers(0,len(u),(B,len(u)))].mean(1);return np.percentile(b,[2.5,97.5])*100
rows,ok,bad,ms,cd=load("test");g=np.array([r["id"] for r in rows]);M=build(ok);cs=list(dict.fromkeys(cd))
print("%-16s"%"",*["%7s"%c[:7] for c in cs],"   ALL   CI")
for k,v in M.items():
    l=ci(v.astype(float),g);out[k]=dict(all=100*v.mean(),ci=list(l),by={c:100*v[cd==c].mean() for c in cs});print("%-16s"%k,*["%7.1f"%out[k]["by"][c] for c in cs],"%6.1f [%.1f %.1f]"%(100*v.mean(),*l))
pairs=[("prop_jsqr",b) for b in("jsqr","app","classic","jsqr+srcnn","zxing","wechat","raw+G","raw+S")]+[("prop_"+d,d) for d in("zxing","zbar","opencv","wechat")]+[("jsqr+gray","jsqr+struct")]
P=[]
for a,b in pairs:
    x,y=M[a],M[b];n1=int((x&~y).sum());n2=int((~x&y).sum());P.append(binomtest(n1,n1+n2,.5).pvalue if n1+n2 else 1)
o=np.argsort(P);adj=np.zeros(len(P));mx=0
for r,i in enumerate(o):mx=max(mx,min(1,P[i]*(len(P)-r)));adj[i]=mx
out["pairs"]=[]
for (a,b),p in zip(pairs,adj):
    x,y=M[a],M[b];d=x.astype(float)-y;l=ci(d,g);out["pairs"].append([a,b,100*d.mean(),*l,int((x&~y).sum()),int((~x&y).sum()),p]);print(a,"vs",b,"%.1f [%.1f %.1f] gain %d loss %d pH=%.2g"%(100*d.mean(),*l,(x&~y).sum(),(~x&y).sum(),p))
# stage at which cascade stops, wrong payloads
done=np.zeros(len(rows),bool);st=[]
for k in CO:v=ok["jsqr|"+k]&~done;st.append(int(v.sum()));done|=v
print("stage",st,"unread",int((~done).sum()));out["stage"]=st+[int((~done).sum())]
print("wrong",{k:int(v.sum()) for k,v in bad.items() if v.sum()})
R,okr,badr,_,cr=load("real");gr=np.arange(len(R));MR=build(okr);print("REAL");out["real"]={}
def wil(k,n):
    z=1.96;p=k/n;c=(p+z*z/2/n)/(1+z*z/n);h=z*np.sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n);return 100*(c-h),100*(c+h)
for k,v in MR.items():
    out["real"][k]=[int(v.sum()),100*v.mean(),*wil(v.sum(),len(v))];print("%-16s %d %.1f [%.1f %.1f]"%(k,*out["real"][k]))
def stepbad(ok,bad,d,o):
    n=0
    for i in range(len(ok[d+"|raw"])):
        for k in o:
            if ok[d+"|"+k][i]:break
            if bad[d+"|"+k][i]:n+=1;break
    return n
print("real wrong first payload: raw/casc",{d:(stepbad(okr,badr,d,["raw"]),stepbad(okr,badr,d,CO)) for d in("jsqr","zxing","zbar","opencv","wechat")})
for d in("jsqr","zxing","zbar","opencv","wechat"):
    x,y=MR["prop_"+d],MR[d];n1=int((x&~y).sum());print(d,"real gain",n1,"p=%.3g"%(binomtest(n1,n1,.5).pvalue if n1 else 1))
json.dump(out,open("results/final.json","w"),default=float)
