import sys,os,json,subprocess
base=open("src/evalset.py").read();SRC=sys.argv[1];BASE={"test":3001}.get(SRC);PART=int(sys.argv[2]);sys.argv=["x",SRC+"_m%d"%PART];exec(base.split("def ops(g):")[0])
import json,tensorflow as tf
ns={};exec(open("src/train_motion.py").read().split('if __name__')[0],ns);MM=ns["netm"]();MM.load_weights("weights/motion.weights.h5");FM=tf.function(lambda t:MM(t,training=False),input_signature=[tf.TensorSpec((1,None,None,1))])
def runm(g):
    h,w=g.shape;H,W_=-(-h//32)*32,-(-w//32)*32;p=cv2.copyMakeBorder(g,0,H-h,0,W_-w,cv2.BORDER_REPLICATE);s=time.perf_counter();o=FM(p[None,...,None].astype(np.float32)/255).numpy()[0,:h,:w];TM.setdefault(str(h),[]).append(1e3*(time.perf_counter()-s))
    return np.clip(o[...,0]*255,0,255).astype(np.uint8),(255/(1+np.exp(-o[...,1]))).astype(np.uint8)
D="wechat"
rows=json.load(open(SRC+"/rows.json"))[PART*270:(PART+1)*270];jobs=[];fb=open(mode+"/im.bin","wb")
for i,r in enumerate(rows):
    if SRC=="test":
        q=np.random.default_rng([BASE,r["id"]]);t,x,*_=scene(q);x=degrade(x,r["cond"],np.random.default_rng([BASE,r["id"],CONDS.index(r["cond"])]));assert t==r["truth"]
    else:
        x=cv2.imread(os.path.join(os.environ.get("ZXING_DIR","zxing"),"core/src/test/resources/blackbox/")+r["id"]);k=min(1,1000/max(x.shape[:2]));x=x if k==1 else cv2.resize(x,None,fx=k,fy=k,interpolation=cv2.INTER_AREA)
    g=gray(x);a,b=runm(g);c,d=runm(rs(g,1.5))
    for n,h in(("ms1",b),("mg1.5",c),("ms1.5",d)):jobs.append([i,n,h.shape[1],h.shape[0]]);fb.write(h.tobytes())
fb.close();json.dump(jobs,open(mode+"/jobs.json","w"));json.dump(rows,open(mode+"/rows.json","w"));print({k:round(float(np.median(v))) for k,v in TM.items() if len(v)>20})
subprocess.run(["node","src/jsqr_run.cjs",SRC+"_m%d"%PART],check=True)
