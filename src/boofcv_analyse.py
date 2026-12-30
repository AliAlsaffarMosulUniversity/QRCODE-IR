"""python src/boofcv_analyse.py single.jsonl codes.jsonl"""
import json,sys,csv,hashlib,re,collections as C,numpy as np
from scipy.stats import binomtest
CTRL='NUL SOH STX ETX EOT ENQ ACK BEL BS HT LF VT FF CR SO SI DLE DC1 DC2 DC3 DC4 NAK SYN ETB CAN EM SUB ESC FS GS RS US'.split()
LINK=re.compile(r'(https?://|www\.)[^\s?]+$',re.I);PRIV=re.compile(r'@|%40|passw|token|secret|sign(ature)?=|sig=|wa\.me|whatsapp|phone|tel=|mail|weixin|wechat|qq\.com|line\.me|vcard|t\.me|ticket|pay',re.I)
def public(c):  # form used by the published reference list
    for n in CTRL:c=c.replace(f'<{n}>',' ')
    c=''.join(' ' if ord(k)<32 else k for k in c);return c if LINK.match(c) and not PRIV.search(c) else 'sha256:'+hashlib.sha256(c.encode('utf-8','surrogatepass')).hexdigest()
T=C.defaultdict(set)
for r in csv.DictReader(open("data_lists/boofcv/truth.csv",encoding="utf8"),delimiter=";"):T[r["file"]].add(r["code"])
nz=lambda t:" ".join(t.split());ld=lambda f:[json.loads(l) for l in open(f,encoding="utf8")]
FIRST=["raw","gray","struct_x15","struct"];S={"original":["raw"],"first cascade":FIRST,"classical cascade":["raw","rl","sauvola","clahe","unsharp"],"application policy":["raw","app600","app400"],"motion cascade":["raw","ms1","mg1.5","ms1.5"]}
def table(rows,single):
    acc=C.defaultdict(set)
    for r in rows:
        for o in r["d"].values():
            for t in o:
                if {public(t),public(t.strip())}&T[r["id"][0]]:acc[r["id"][0]].add(nz(t))
    M={};U=[]
    for q in ("jsqr","zxing","zbar","opencv","wechat"):
        for s,ks in S.items():
            if q!="jsqr" and s not in("original","first cascade") or not single and s=="motion cascade":continue
            v=[]
            for r in rows:
                o=next((r["d"][q+"|"+k] for k in ks if r["d"][q+"|"+k]),[]);g=any(nz(t) in acc[r["id"][0]] for t in o);v.append(g)
                if o and not g:U.append((r["id"],q,s,o))
            M[q,s]=np.array(v)
    return M,U
rng=np.random.default_rng(7)
def ci(v,cl):
    u,i=np.unique(cl,return_inverse=True);a=np.bincount(i,v.astype(float));b=np.bincount(i);J=rng.integers(0,len(u),(10000,len(u)));return np.percentile(100*a[J].sum(1)/b[J].sum(1),[2.5,97.5]).round(1)
if __name__=="__main__":
    for f,single in((sys.argv[1],1),(sys.argv[2],0)):
        rows=ld(f);M,U=table(rows,single);cl=np.array([r["id"][0] for r in rows]);cat=np.array([c.rsplit("_image",1)[0] for c in cl]);print("\n==",f,len(rows),"in",len(set(cl)),"photographs; with a reference payload",sum(bool(T[c]) for c in cl))
        for k,v in M.items():print(*k,int(v.sum()),round(100*v.mean(),1),ci(v,cl))
        P=[]
        for a,b in [(("jsqr","first cascade"),("jsqr",s)) for s in S if s!="first cascade" and ("jsqr",s) in M]+[((q,"first cascade"),(q,"original")) for q in("zxing","zbar","opencv","wechat")]:
            x,y=M[a],M[b];g,l=int((x&~y).sum()),int((y&~x).sum());P.append([binomtest(g,g+l).pvalue if g+l else 1,a,b,round(100*(x.mean()-y.mean()),1),ci(x.astype(float)-y,cl),g,l])
        P.sort(key=lambda p:p[0]);m=0
        for i,p in enumerate(P):m=max(m,min(1,p[0]*(len(P)-i)));print(p[1],"vs",p[2],p[3],p[4],p[5],"/",p[6],"p=%.2g adj=%.2g"%(p[0],m))
        for c in sorted(set(cat)):print(f"{c:14}",int((cat==c).sum()),*[f"{s}:{int(M['jsqr',s][cat==c].sum())}" for s in S if ("jsqr",s) in M])
        print("payloads outside the list:",C.Counter((u[1],u[2]) for u in U))
