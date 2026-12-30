"""Run every candidate operator, old and new, on benchmark photos. Resumable.
Usage: python src/bench2.py DATA_ROOT OUT.jsonl minutes [dev|test]
dev = the 228 photos listed in data_lists/motion_design_ids.txt (used to design the cascade); test = all other photos."""
import os,sys,csv,json,subprocess,time,zipfile,glob
root=os.path.abspath(sys.argv[1]);OUT=os.path.abspath(sys.argv[2]);limit=60*float(sys.argv[3]);part=sys.argv[4];zips=sys.argv[5:];t0=time.time()
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));TMP="tmp_"+part
sys.argv=["x",TMP];exec(open("src/evalset.py").read().split("def feats(g):")[0])
import csv,json
src=open("src/train_motion.py").read().split('if __name__')[0];ns={};exec(src,ns);MM=ns["netm"]();MM.load_weights("weights/motion.weights.h5");import tensorflow as tf
FM=tf.function(lambda t:MM(t,training=False),input_signature=[tf.TensorSpec((1,None,None,1))])
def runm(g):
    h,w=g.shape;H,W_=-(-h//32)*32,-(-w//32)*32;p=cv2.copyMakeBorder(g,0,H-h,0,W_-w,cv2.BORDER_REPLICATE);o=FM(p[None,...,None].astype(np.float32)/255).numpy()[0,:h,:w]
    return np.clip(o[...,0]*255,0,255).astype(np.uint8),(255/(1+np.exp(-o[...,1]))).astype(np.uint8)
norm=lambda t:t.strip().replace("\r\n","\n")
dev=set(open("data_lists/motion_design_ids.txt").read().split());Z={}
for z in [q for p in zips for q in sorted(glob.glob(p))]:
    f=zipfile.ZipFile(z)
    for n in f.namelist():Z[os.path.basename(n)]=(f,n)
def load(r):
    p=os.path.join(root,r["relative_path"]);b=os.path.basename(p)
    if os.path.exists(p):return cv2.imread(p)
    if b in Z:return cv2.imdecode(np.frombuffer(Z[b][0].read(Z[b][1]),np.uint8),1)
def have(r):return os.path.exists(os.path.join(root,r["relative_path"])) or os.path.basename(r["relative_path"]) in Z
meta=[r for r in csv.DictReader(open(os.path.join(root,"capture_metadata.csv"),encoding="utf-8-sig")) if r["role"]=="observation" and r["included_in_eval"].lower()=="true" and (r["pair_id"] in dev)==(part=="dev")]
done={json.loads(l)["id"] for l in open(OUT,encoding="utf8")} if os.path.exists(OUT) else set()
todo=[r for r in meta if r["pair_id"] not in done and have(r)];print(part,len(meta),"total",len(done),"done",len(todo),"available to do",flush=True)
def one(r,i,fb,jobs):
    x=load(r);k=1000/max(x.shape[:2]);g=gray(cv2.resize(x,None,fx=k,fy=k,interpolation=cv2.INTER_AREA));im={"raw":g,"gray":run("gray",g),"struct_x15":run("struct",rs(g,1.5)),"struct":run("struct",g)}
    for s in(1,.7,1.5):im[f"mg{s}"],im[f"ms{s}"]=runm(rs(g,s) if s!=1 else g)
    d={}
    for n,h in im.items():
        for q,f in DEC.items():
            try:o=[t for t in f(h) if t]
            except Exception:o=[]
            d[q+"|"+n]=[norm(r["payload"]) in map(norm,o),[t for t in o if norm(t)!=norm(r["payload"])]]
    im.update(rl=rl(g),sauvola=sauvola(cv2.GaussianBlur(g,(0,0),1)),clahe=clahe.apply(g),unsharp=cv2.addWeighted(g,3,cv2.GaussianBlur(g,(0,0),3),-2,0),app600=rs(g,.6),app400=rs(g,.4))
    for n,h in im.items():jobs.append([i,n,h.shape[1],h.shape[0]]);fb.write(h.tobytes())
    return dict(id=r["pair_id"],session=r["session"],cond=r["category"],truth=r["payload"],d=d)
for c in range(0,len(todo),8):
    if time.time()-t0>limit:break
    jobs=[]
    with open(TMP+"/im.bin","wb") as fb:rows=[one(r,i,fb,jobs) for i,r in enumerate(todo[c:c+8])]
    json.dump(rows,open(TMP+"/rows.json","w"));json.dump(jobs,open(TMP+"/jobs.json","w"));subprocess.run(["node","src/jsqr_bench.cjs",TMP],check=True,stdout=subprocess.DEVNULL)
    for i,v,a,b,t,s in json.load(open(TMP+"/jsqr.json")):rows[i]["d"]["jsqr|"+v]=[a,[s] if b else []]
    with open(OUT,"a",encoding="utf8") as f:f.writelines(json.dumps(r,ensure_ascii=False)+"\n" for r in rows)
print("finished",sum(1 for _ in open(OUT,encoding="utf8")),"left",max(0,len(todo)-c-8) if todo else 0)
