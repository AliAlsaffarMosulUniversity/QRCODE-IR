"""Training patches with camera-trajectory blur (translation, zoom, rotation, perspective and acceleration)."""
from common import *;from multiprocessing import Pool;import time,sys
P_=192;NP=6
def payload2(r):
    k=r.random()
    if k<.5:return "".join(r.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-|"),r.integers(6,60)))
    return payload(r)
def scene2(r):
    """grey clean scene and module map; version and module size vary independently"""
    q=qrcode.QRCode(version=None if r.random()<.4 else int(r.integers(1,9)),error_correction=int(r.choice([0,1,2,3])),box_size=8,border=4);q.add_data(payload2(r));q.make(fit=True)
    m=np.array(q.make_image().convert("L"));n=q.modules_count+8;mod=min(float(np.exp(r.uniform(np.log(3.6),np.log(12)))),560/n);side=mod*n
    a=np.deg2rad(r.uniform(-45,45));f=S/2-side/2;c0=np.array([S/2,S/2])+r.uniform(-1,1,2)*max(5,min(80,f));R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    Pq=(np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*side/2)@R.T+c0+r.uniform(-.05,.05,(4,2))*side
    H=np.diag([2.,2,1])@cv2.getPerspectiveTransform(np.float32([[0,0],[m.shape[0],0],[m.shape[0]]*2,[0,m.shape[0]]]),np.float32(Pq))
    w=cv2.resize(cv2.warpPerspective(m,H,(2*S,2*S),flags=cv2.INTER_AREA,borderValue=255),(S,S),interpolation=cv2.INTER_AREA)
    k=cv2.resize(cv2.warpPerspective(np.full_like(m,255),H,(2*S,2*S)),(S,S),interpolation=cv2.INTER_AREA)
    bg=cv2.resize(r.integers(20,230,(int(r.integers(2,12)),)*2,dtype=np.uint8),(S,S),interpolation=cv2.INTER_CUBIC)
    for _ in range(r.integers(0,6)):
        p=r.integers(0,S,4);cv2.rectangle(bg,(int(p[0]),int(p[1])),(int(p[2]),int(p[3])),int(r.integers(0,255)),int(r.choice([-1,2,5])))
    d,l=r.uniform(5,75),r.uniform(170,255);x=(d+(w/255.)*(l-d))*(k/255.)+bg*(1-k/255.);return np.clip(x,0,255).astype(np.uint8),w,Pq,side/n
def trajectory(x,L,Pq,r,kind=None,K=None):
    """average of the scene along a smooth camera path; the scene pose at mid-exposure is unchanged. L = mean corner path in px"""
    kind=kind or r.choice(["translation","zoom","rotation","free"]);c=Pq.mean(0)+(r.uniform(-1.2,1.2,2)*np.ptp(Pq,0) if kind!="translation" else 0);v=np.zeros(6)
    th=r.uniform(0,2*np.pi);rad=np.linalg.norm(Pq-c,axis=1).mean()+1
    if kind in("translation","free"):v[:2]=[np.cos(th),np.sin(th)]
    if kind in("zoom","free"):v[2]=r.choice([-1,1])*r.uniform(.4,1)/rad
    if kind in("rotation","free"):v[3]=r.choice([-1,1])*r.uniform(.4,1)/rad
    v[4:]=r.normal(0,.12,2)/rad/S*8 if kind=="free" else 0
    v+=r.normal(0,.06,6)*np.array([1,1,1/rad,1/rad,0,0]);acc=v*r.uniform(-.8,.8)+r.normal(0,.35,6)*np.array([1,1,1/rad,1/rad,0,0])
    def H(t,s):
        q=s*(v*t+acc*(t*t));e=np.exp(q[2]);A=np.array([[e*np.cos(q[3]),-e*np.sin(q[3]),q[0]],[e*np.sin(q[3]),e*np.cos(q[3]),q[1]],[q[4],q[5],1]]);T=np.array([[1,0,c[0]],[0,1,c[1]],[0,0,1.]]);return T@A@np.linalg.inv(T)
    def path(s):
        p=np.array([cv2.perspectiveTransform(Pq[None].astype(np.float64),H(t,s))[0] for t in np.linspace(-.5,.5,9)]);return np.linalg.norm(np.diff(p,axis=0),axis=2).sum(0).mean()
    s=L
    for _ in range(3):s*=L/max(path(s),1e-3)
    K=K or int(np.clip(L*1.3,6,48));g=r.choice([1.,2.2]);lut=((np.arange(256)/255.)**g*65535).astype(np.uint16);y=lut[x];o=np.zeros(x.shape,np.float32)
    for t in np.linspace(-.5,.5,K):cv2.accumulate(cv2.warpPerspective(y,H(t,s),(S,S),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE),o)
    return (np.clip(o/K/65535,0,1)**(1/g)*255).astype(np.float32)
def finish(y,r):
    if r.random()<.35:y=cv2.GaussianBlur(y,(0,0),r.uniform(.4,1.5))
    if r.random()<.3:y=y*r.uniform(.15,.8)+r.uniform(0,20)
    y=np.clip(y+r.normal(0,r.uniform(.5,6),y.shape),0,255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg",y,[1,int(r.integers(55,97))])[1],0)
def one(s):
    r=np.random.default_rng([7001,s]);x,w,Pq,mod=scene2(r);a=[];ys,xs=np.where(w<128)
    for h in range(2):
        if r.random()<.72:y=finish(trajectory(x,mod*r.uniform(.3,5.5),Pq,r),r)
        else:y=gray(train_degrade(cv2.cvtColor(x,cv2.COLOR_GRAY2BGR),r))
        for _ in range(NP//2):
            j=r.integers(len(ys));y0=int(np.clip(ys[j]-r.integers(20,P_-20),0,S-P_));x0=int(np.clip(xs[j]-r.integers(20,P_-20),0,S-P_));q=np.s_[y0:y0+P_,x0:x0+P_];a.append(np.stack([y[q],w[q],x[q]]))
    return np.array(a)
if __name__=="__main__":
    n=int(sys.argv[1]);t=time.time();o=np.lib.format.open_memmap("train2.npy","w+",np.uint8,(n*NP,3,P_,P_))
    with Pool(2) as p:
        for i,v in enumerate(p.imap(one,range(n),chunksize=20)):o[i*NP:(i+1)*NP]=v
    o.flush();print(o.shape,time.time()-t)
