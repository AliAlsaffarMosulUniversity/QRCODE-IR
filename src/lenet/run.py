"""python src/lenet/run.py WEIGHTS IN_CHANNELS DATA_DIR BOOFCV_ZIP OUT.json [SCALE]   One pass of LENet for images that jsQR or ZXing-C++ does not decode directly."""
import sys,json,csv,zipfile,subprocess,os,time,cv2,numpy as np,torch,zxingcpp;sys.path.insert(0,"src/lenet");from net import LENet
W,ch,DATA,Z,OUT=sys.argv[1],int(sys.argv[2]),*sys.argv[3:6];SC=float(sys.argv[6]) if len(sys.argv)>6 else 1;TMP="tmp_lenet%g"%SC;os.makedirs(TMP,exist_ok=True)
c=torch.load(W,map_location="cpu",weights_only=True);m=LENet(ch);m.load_state_dict(c.get("params",c));m.eval()
gray=lambda x:cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
def small(x):k=min(1,1000/max(x.shape[:2]));return gray(x if k==1 else cv2.resize(x,None,fx=k,fy=k,interpolation=cv2.INTER_AREA))
def net(g):
    if SC!=1:g=cv2.resize(g,None,fx=SC,fy=SC,interpolation=cv2.INTER_CUBIC)
    h,w=g.shape;p=cv2.copyMakeBorder(g,0,-h%8,0,-w%8,cv2.BORDER_REPLICATE);x=torch.from_numpy(p)[None,None].float()/255
    with torch.no_grad():o=m(x.expand(1,ch,-1,-1)).mean(1)[0,:h,:w]
    return (o.clamp(0,1)*255).round().byte().numpy()
def jsqr(ims):
    with open(TMP+"/im.bin","wb") as f:
        for h in ims:f.write(h.tobytes())
    json.dump([dict(truth="") for _ in ims],open(TMP+"/rows.json","w"));json.dump([[i,"v",h.shape[1],h.shape[0]] for i,h in enumerate(ims)],open(TMP+"/jobs.json","w"))
    subprocess.run(["node","src/jsqr_bench.cjs",TMP],check=True,stdout=subprocess.DEVNULL);o=[""]*len(ims)
    for r in json.load(open(TMP+"/jsqr.json")):o[r[0]]=r[5]
    return o
zx=lambda g:[r.text for r in zxingcpp.read_barcodes(g,formats=zxingcpp.BarcodeFormat.QRCode) if r.text]
R=lambda f,**k:list(csv.DictReader(open(f,encoding="utf-8-sig"),**k))
S=[("synthetic",r["file"],r["payload"],lambda f:cv2.imread(DATA+"/synthetic/"+f,0)) for r in R(DATA+"/synthetic/test.csv")]
S+=[("motion",r["file"],r["payload"],lambda f:cv2.imread(DATA+"/motion_blur/"+f,0)) for r in R(DATA+"/motion_blur/index.csv") if r["part"]=="test"]
S+=[("zxing",r["id"],r["truth"],lambda f:small(cv2.imread(DATA+"/zxing/"+f))) for r in json.load(open("results/real/rows.json"))]
z=zipfile.ZipFile(Z);B={r["file"]:r["source"].replace("qrcodes_v4/","qrcodes/") for r in R("data_lists/boofcv/list.csv",delimiter=";")}
S+=[("boofcv",r["file"],"",lambda f:small(cv2.imdecode(np.frombuffer(z.read(B[f]),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION))) for r in R("data_lists/boofcv/counts.csv",delimiter=";") if r["codes"]=="1"]
out=[];t0=time.time();n=0
for c in range(0,len(S),32):
    g=[l(f) for _,f,_,l in S[c:c+32]];j=jsqr(g);q=[zx(h) for h in g];o=[net(h) if not a or not b else None for h,a,b in zip(g,j,q)];k=[i for i,h in enumerate(o) if h is not None];J=dict(zip(k,jsqr([o[i] for i in k]))) if k else {};n+=len(k)
    for i,(s,f,t,_) in enumerate(S[c:c+32]):out.append(dict(set=s,file=f,truth=t,jsqr_raw=[j[i]] if j[i] else [],zxing_raw=q[i],jsqr_net=[J[i]] if J.get(i) else [],zxing_net=zx(o[i]) if o[i] is not None else []))
    if c%320==0:print(c,n,round(time.time()-t0),flush=True)
json.dump(out,open(OUT,"w"));print("done",len(out),n,round(time.time()-t0))
