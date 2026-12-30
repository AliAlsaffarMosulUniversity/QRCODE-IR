"""python src/app_test/run.py APP_DIR BOOFCV_ZIP OUT.jsonl   Still-image scanning of QR-IRAQ (commit 9930524), then networks or classical operators."""
import sys,os,json,csv,zipfile,subprocess;sys.path.insert(0,"src")
APP,Z,OUT=sys.argv[1:4];TMP="tmp_app";sys.argv=["x",TMP];exec(open("src/evalset.py").read().split("def feats(g):")[0]);z=zipfile.ZipFile(Z)
R=lambda f:list(csv.DictReader(open("data_lists/boofcv/"+f,encoding="utf8"),delimiter=";"));B={r["file"]:r["source"].replace("qrcodes_v4/","qrcodes/") for r in R("list.csv")}
def dec(ims):
    with open(TMP+"/im.bin","wb") as f:
        for h in ims:f.write(np.ascontiguousarray(h).tobytes())
    json.dump([[h.shape[1],h.shape[0],1 if h.ndim==2 else 3] for h in ims],open(TMP+"/jobs.json","w"));subprocess.run(["node","src/app_test/dec.cjs",APP,TMP],check=True);return json.load(open(TMP+"/out.json"))
pad=lambda h:cv2.copyMakeBorder(h,24,24,24,24,cv2.BORDER_CONSTANT,value=(255,)*3)
rz=lambda x,k:x if k==1 else cv2.resize(x,(max(1,int(x.shape[1]*k)),max(1,int(x.shape[0]*k))),interpolation=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR)
done={json.loads(l)["file"] for l in open(OUT,encoding="utf8")} if os.path.exists(OUT) else set()
for f in sorted(r["file"] for r in R("counts.csv") if r["codes"]=="1"):
    if f in done:continue
    x=cv2.imdecode(np.frombuffer(z.read(B[f]),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION);H,W_=x.shape[:2];rgb=x[...,::-1];r=dict(file=f,app=None,stage=None)
    n=[m for i,m in enumerate((1000,1800,600,400)) if not(m==1800 and max(H,W_)<=1000)];o=dec([pad(rz(rgb,min(1,m/max(H,W_)))) for m in n])
    for m,a in zip(n,o):
        if a:r.update(app=a[0],stage=m);break
    if not r["app"]:
        t=[]
        for p in(.6,.45,.35):
            w,h=W_*p,H*p;k=min(2,1000/max(w,h))
            for yy in range(4):
                for xx in range(4):a,b=int((W_-w)*xx/3),int((H-h)*yy/3);t.append(rz(rgb[b:b+int(h),a:a+int(w)],k))
        for i,a in enumerate(dec(t)):
            if a:r.update(app=a[0],stage="part%d"%i);break
    if not r["app"]:
        k=min(1,1000/max(H,W_));g=gray(x if k==1 else cv2.resize(x,None,fx=k,fy=k,interpolation=cv2.INTER_AREA));clip=lambda v:np.clip(v,0,255).astype(np.uint8)
        I=dict(gray=run("gray",g),struct_x15=run("struct",rs(g,1.5)),struct=run("struct",g),rl=rl(g),sauvola=sauvola(cv2.GaussianBlur(g,(0,0),1)),clahe=clahe.apply(g),unsharp=cv2.addWeighted(g,3,cv2.GaussianBlur(g,(0,0),3),-2,0))
        for q,a in zip(I,dec([pad(clip(v)) for v in I.values()])):r[q]=a[0] if a else None
    open(OUT,"a",encoding="utf8").write(json.dumps(r,ensure_ascii=False)+"\n")
print("rows",sum(1 for _ in open(OUT,encoding="utf8")))
