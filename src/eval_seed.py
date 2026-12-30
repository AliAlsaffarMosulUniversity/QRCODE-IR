"""python src/eval_seed.py SEED|orig DATA_DIR BOOFCV_ZIP   Later stages of the first cascade (jsQR) for images that jsQR does not decode directly."""
import sys,os,json,csv,zipfile,subprocess
os.makedirs("tmp",exist_ok=True)
seed,DATA,Z=sys.argv[1],sys.argv[2],sys.argv[3];TMP="tmp_seed";sys.argv=["x",TMP];src=open("src/evalset.py").read().split("def ops(g):")[0]
for k in("struct","gray"):
    if seed!="orig":src=src.replace('m.load_weights("weights/"+k+".weights.h5")','m.load_weights("weights/"+k+".weights.h5" if k=="srcnn" else "weights/seeds/"+k+"_'+seed+'.weights.h5")')
exec(src);R=lambda f,**k:list(csv.DictReader(open(f,encoding="utf-8-sig"),**k))
def small(x):k=min(1,1000/max(x.shape[:2]));return gray(x if k==1 else cv2.resize(x,None,fx=k,fy=k,interpolation=cv2.INTER_AREA))
S=[("synthetic",r["file"],r["payload"],lambda f:cv2.imread(DATA+"/synthetic/"+f,0)) for r in R(DATA+"/synthetic/test.csv")]
S+=[("motion",r["file"],r["payload"],lambda f:cv2.imread(DATA+"/motion_blur/"+f,0)) for r in R(DATA+"/motion_blur/index.csv") if r["part"]=="test"]
S+=[("zxing",r["id"],r["truth"],lambda f:small(cv2.imread(DATA+"/zxing/"+f))) for r in json.load(open("results/real/rows.json"))]
z=zipfile.ZipFile(Z);B={r["file"]:r["source"].replace("qrcodes_v4/","qrcodes/") for r in R("data_lists/boofcv/list.csv",delimiter=";")}
S+=[("boofcv",r["file"],"",lambda f:small(cv2.imdecode(np.frombuffer(z.read(B[f]),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION))) for r in R("data_lists/boofcv/counts.csv",delimiter=";") if r["codes"]=="1"]
def jsqr(ims):
    with open(TMP+"/im.bin","wb") as f:
        for h in ims:f.write(h.tobytes())
    json.dump([dict(truth="") for _ in ims],open(TMP+"/rows.json","w"));json.dump([[i,"v",h.shape[1],h.shape[0]] for i,h in enumerate(ims)],open(TMP+"/jobs.json","w"))
    subprocess.run(["node","src/jsqr_bench.cjs",TMP],check=True,stdout=subprocess.DEVNULL);o=[""]*len(ims)
    for r in json.load(open(TMP+"/jsqr.json")):o[r[0]]=r[5]
    return o
RAW="tmp/raw.json"
if not os.path.exists(RAW):
    o=[]
    for c in range(0,len(S),64):o+=jsqr([l(f) for _,f,_,l in S[c:c+64]])
    json.dump(o,open(RAW,"w"))
raw=json.load(open(RAW));out=[[a,f,t,x and "raw",x] for (a,f,t,_),x in zip(S,raw)];todo=[i for i,x in enumerate(raw) if not x]
for c in range(0,len(todo),24):
    ims=[]
    for i in todo[c:c+24]:g=S[i][3](S[i][1]);ims+=[run("gray",g),run("struct",rs(g,1.5)),run("struct",g)]
    o=jsqr(ims)
    for q,i in enumerate(todo[c:c+24]):
        for n,x in zip(("gray","struct_x15","struct"),o[3*q:3*q+3]):
            if x:out[i][3:]=[n,x];break
json.dump(out,open(f"tmp/out_{seed}.json","w"));print(seed,len(out),len(todo))
