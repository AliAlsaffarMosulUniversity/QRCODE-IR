"""Evaluate the frozen cascade on the 955-photo benchmark of Zeng et al. (CC BY 4.0).
Usage: python eval_motion.py QR_DEB_TRL_DATASET [output.csv]
The photo is reduced so that its longer side is 1000 px, as in the paper's real-photo test."""
import os,sys,csv,json,subprocess,tempfile
root=sys.argv[1];dst=sys.argv[2] if len(sys.argv)>2 else "motion_results.csv"
here=os.path.dirname(os.path.abspath(__file__));os.chdir(here) if not os.path.isabs(root) and os.path.exists(os.path.join(here,root)) else None
sys.argv=["x","motion_tmp"];src=open("evalset.py").read().split("def feats(g):")[0];exec(src)
import json,csv
meta=[r for r in csv.DictReader(open(os.path.join(root,"capture_metadata.csv"),encoding="utf-8-sig")) if r["role"]=="observation" and r["included_in_eval"].lower()=="true"]
meta=[r for r in meta if os.path.exists(os.path.join(root,r["relative_path"]))];print(len(meta),"photos")
KS=("raw","gray","struct_x15","struct");jobs=[];rows=[];fb=open("motion_tmp/im.bin","wb")
for i,r in enumerate(meta):
    x=cv2.imread(os.path.join(root,r["relative_path"]));k=1000/max(x.shape[:2]);g=gray(cv2.resize(x,None,fx=k,fy=k,interpolation=cv2.INTER_AREA))
    im={"raw":g,"gray":run("gray",g),"struct_x15":run("struct",rs(g,1.5)),"struct":run("struct",g)};d={}
    for n in KS:
        for q,f in DEC.items():
            try:o=[t for t in f(im[n]) if t]
            except Exception:o=[]
            d[q+"|"+n]=[r["payload"] in o,any(t!=r["payload"] for t in o)]
        jobs.append([i,n,im[n].shape[1],im[n].shape[0]]);fb.write(im[n].tobytes())
    rows.append(dict(id=r["pair_id"],cond=r["category"],truth=r["payload"],d=d))
    if i%50==0:print(i,flush=True)
fb.close();json.dump(rows,open("motion_tmp/rows.json","w"));json.dump(jobs,open("motion_tmp/jobs.json","w"));subprocess.run(["node","jsqr_run.cjs","motion_tmp"],check=True)
for i,v,a,b,t in json.load(open("motion_tmp/jsqr.json")):rows[i]["d"]["jsqr|"+v]=[a,b]
w=csv.writer(open(dst,"w",newline="",encoding="utf-8"));w.writerow(["photo","category"]+[f"{q}_{m}" for q in("jsqr",*DEC) for m in("original","cascade")])
T={}
for r in rows:
    z=[]
    for q in("jsqr",*DEC):z+=[int(r["d"][q+"|raw"][0]),int(any(r["d"][q+"|"+k][0] for k in KS))]
    w.writerow([r["id"],r["cond"],*z]);[T.setdefault(j,[]).append(v) for j,v in enumerate(z)]
for j,q in enumerate(("jsqr",*DEC)):print(q,"original %.1f%%  cascade %.1f%%"%(100*np.mean(T[2*j]),100*np.mean(T[2*j+1])))
