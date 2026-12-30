"""Render held-out images, apply every restoration operator, run every decoder."""
import os,sys,json,glob,time;os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
from common import *
import zxingcpp;from pyzbar.pyzbar import decode as zb
import importlib.util
mode=sys.argv[1]  # val | test | sweep | real
os.makedirs(mode,exist_ok=True)
def nets():
    import tensorflow as tf;src=open("src/train.py").read().split("m=srcnn()")[0].replace("kind,mins=sys.argv[1],float(sys.argv[2])","pass")
    ns={};exec(src,ns);out={}
    for k in("struct","gray","srcnn"):
        m=ns["srcnn"]() if k=="srcnn" else ns["unet"]();m.load_weights("weights/"+k+".weights.h5");f=tf.function(lambda t,m=m:m(t,training=False),input_signature=[tf.TensorSpec((1,None,None,1))]);out[k]=f
    return out
N=nets();TM={}
def run(k,g):
    h,w=g.shape;H,W=-(-h//16)*16,-(-w//16)*16;p=cv2.copyMakeBorder(g,0,H-h,0,W-w,cv2.BORDER_REPLICATE)
    s=time.perf_counter();o=N[k](p[None,...,None].astype(np.float32)/255).numpy()[0,:h,:w,0];TM.setdefault(k,[]).append(1000*(time.perf_counter()-s))
    if k=="struct":o=1/(1+np.exp(-o))
    return np.clip(o*255,0,255).astype(np.uint8)
def rs(g,f):return cv2.resize(g,None,fx=f,fy=f,interpolation=cv2.INTER_AREA if f<1 else cv2.INTER_CUBIC)
def sauvola(g,w=41,k=.12):
    x=g.astype(np.float32);m=cv2.blur(x,(w,w));s=np.sqrt(np.maximum(cv2.blur(x*x,(w,w))-m*m,0));return np.where(x>m*(1+k*(s/128-1)),255,0).astype(np.uint8)
def rl(g,sg=2.5,n=12):
    x=g.astype(np.float32)+1;u=x.copy()
    for _ in range(n):u*=cv2.GaussianBlur(x/(cv2.GaussianBlur(u,(0,0),sg)+1e-3),(0,0),sg)
    return np.clip(u,0,255).astype(np.uint8)
clahe=cv2.createCLAHE(3,(8,8))
def ops(g):
    if mode=="sweep":return {"raw":g,"gray":run("gray",g),"struct":run("struct",g)}
    return {"raw":g,"clahe":clahe.apply(g),"unsharp":cv2.addWeighted(g,3,cv2.GaussianBlur(g,(0,0),3),-2,0),"sauvola":sauvola(cv2.GaussianBlur(g,(0,0),1)),"rl":rl(g),
      "srcnn":run("srcnn",g),"gray":run("gray",g),"struct":run("struct",g),"struct_half":run("struct",rs(g,.5)),"struct_x15":run("struct",rs(g,1.5))}
W=cv2.wechat_qrcode_WeChatQRCode("third_party/detect.prototxt","third_party/detect.caffemodel","third_party/sr.prototxt","third_party/sr.caffemodel");O=cv2.QRCodeDetector()
DEC={"zxing":lambda g:[r.text for r in zxingcpp.read_barcodes(g,formats=zxingcpp.BarcodeFormat.QRCode)],"zbar":lambda g:[r.data.decode("utf8","replace") for r in zb(g)],"opencv":lambda g:[O.detectAndDecode(g)[0]],"wechat":lambda g:list(W.detectAndDecode(cv2.cvtColor(g,cv2.COLOR_GRAY2BGR))[0])}
def feats(g):
    l=cv2.Laplacian(g,cv2.CV_32F);x=g.astype(np.float32);hp=x-cv2.GaussianBlur(x,(0,0),1.5);a=np.percentile(g,(2,50,98));gx=cv2.Sobel(x,cv2.CV_32F,1,0);gy=cv2.Sobel(x,cv2.CV_32F,0,1);e=cv2.GaussianBlur(gx*gx+gy*gy,(0,0),12)
    J=np.array([[np.mean(gx*gx),np.mean(gx*gy)],[np.mean(gx*gy),np.mean(gy*gy)]]);ev=np.linalg.eigvalsh(J)
    return [float(v) for v in(np.log1p(l.var()),np.log1p(e.max()),x.mean(),x.std(),*a,(g>250).mean(),(g<20).mean(),np.median(abs(hp)),ev[0]/(ev[1]+1e-6),np.percentile(abs(l),99))]
rows=[];jobs=[];fb=open(mode+"/im.bin","wb")
def add(id,cond,truth,bgr,sev=None):
    g=gray(bgr);o=ops(g);rec=dict(id=id,cond=cond,truth=truth,sev=sev,f=feats(g),d={})
    for k,h in o.items():
        for d,fn in DEC.items():
            if k in("clahe","unsharp","sauvola","rl","srcnn") or (mode=="sweep" and d!="zxing"):continue
            s=time.perf_counter()
            try:r=[t for t in fn(h) if t]
            except Exception:r=[]
            rec["d"][d+"|"+k]=[norm(truth) in map(norm,r),any(norm(t)!=norm(truth) for t in r)]
            TM.setdefault("dec_"+d,[]).append(1000*(time.perf_counter()-s))
        jobs.append([len(rows),k,h.shape[1],h.shape[0]]);fb.write(h.tobytes())
    if mode!="sweep":  # the application's own multi-scale policy
        M=max(g.shape)
        for mx in(600,400):
            h=rs(g,mx/M) if M>mx else g;jobs.append([len(rows),"app%d"%mx,h.shape[1],h.shape[0]]);fb.write(h.tobytes())
    rows.append(rec)
norm=lambda t:t.strip().replace("\r\n","\n")
if mode in("val","test"):
    n,base=(90,2001) if mode=="val" else (150,3001)
    for i in range(n):
        r=np.random.default_rng([base,i]);t,x,*_=scene(r)
        for j,c in enumerate(CONDS):add(i,c,t,degrade(x,c,np.random.default_rng([base,i,j])))
        if i%20==0:print(i,flush=True)
elif mode=="sweep":
    G={"defocus":[1,2,3,4,5,6,7],"motion":[4,8,12,16,20,24,28],"glare":[20,30,40,50,60,70,80],"lowres":[.4,.34,.28,.24,.2,.16,.13]}
    for i in range(40):
        r=np.random.default_rng([4001,i]);t,x,*_=scene(r)
        for c,vs in G.items():
            for v in vs:add(i,c,t,degrade(x,c,np.random.default_rng([4001,i,int(v*100)]),v),v)
else:
    B=os.path.join(os.environ.get("ZXING_DIR","zxing"),"core/src/test/resources/blackbox/")
    for d in range(1,7):
        for p in sorted(glob.glob(B+f"qrcode-{d}/*.*")):
            q=p.rsplit(".",1)[0]
            if p.lower().endswith((".png",".jpg",".jpeg",".gif")) and os.path.exists(q+".txt"):
                x=cv2.imread(p)
                if x is None:print("skip",p);continue
                k=min(1,1000/max(x.shape[:2]));x=x if k==1 else cv2.resize(x,None,fx=k,fy=k,interpolation=cv2.INTER_AREA)
                add(p[len(B):],f"qrcode-{d}",open(q+".txt",encoding="utf8",errors="replace").read(),x)
fb.close();json.dump(rows,open(mode+"/rows.json","w"));json.dump(jobs,open(mode+"/jobs.json","w"));json.dump({k:[float(np.median(v)),float(np.mean(v)),len(v)] for k,v in TM.items()},open(mode+"/time.json","w"))
print(len(rows),len(jobs),{k:round(float(np.median(v)),1) for k,v in TM.items()})
