"""Scene synthesis and degradation model for QR restoration experiments."""
import cv2, numpy as np, qrcode
cv2.setNumThreads(1)
S=640
AL=list("abcdefghijkmnpqrstuvwxyz0123456789")
def payload(r): return "https://"+"".join(r.choice(AL,r.integers(4,10)))+".iq/"+"".join(r.choice(AL,r.integers(4,55)))
def scene(r):
    """returns payload, clean BGR scene, clean gray, target map (0=dark module, 255=elsewhere)"""
    t=payload(r); q=qrcode.QRCode(error_correction=int(r.choice([0,1,2,3])),box_size=8,border=4); q.add_data(t); q.make()
    m=np.array(q.make_image().convert("L")); n=m.shape[0]
    bg=cv2.resize(r.integers(60,220,(int(r.integers(3,14)),)*2+(3,),dtype=np.uint8),(S,S),interpolation=cv2.INTER_CUBIC)
    for _ in range(r.integers(0,7)):
        p=r.integers(0,S,4); c=tuple(int(v) for v in r.integers(0,255,3))
        if r.random()<.5: cv2.rectangle(bg,(int(p[0]),int(p[1])),(int(p[2]),int(p[3])),c,int(r.choice([-1,2,5])))
        else: cv2.putText(bg,"".join(r.choice(AL,8)),(int(p[0])-100,int(p[1])),1,float(r.uniform(1.5,5)),c,int(r.integers(1,5)),cv2.LINE_AA)
    side=float(r.uniform(220,400)); a=np.deg2rad(r.uniform(-25,25)); c0=np.array([S/2+r.uniform(-40,40),S/2+r.uniform(-40,40)])
    R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]); P=(np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*side/2)@R.T+c0+r.uniform(-.04,.04,(4,2))*side
    H=cv2.getPerspectiveTransform(np.float32([[0,0],[n,0],[n,n],[0,n]]),np.float32(P))
    # supersampled warp for antialiasing
    H2=np.diag([2.,2,1])@H; w=cv2.resize(cv2.warpPerspective(m,H2,(2*S,2*S),flags=cv2.INTER_LINEAR,borderValue=255),(S,S),interpolation=cv2.INTER_AREA)
    k=cv2.resize(cv2.warpPerspective(np.full_like(m,255),H2,(2*S,2*S),flags=cv2.INTER_LINEAR),(S,S),interpolation=cv2.INTER_AREA)
    dark=r.uniform(5,60,3); lite=r.uniform(195,255)*np.array([1,1,1])-r.uniform(0,12,3)
    w3=dark+(w[...,None]/255.)*(lite-dark); kk=k[...,None]/255.
    x=np.clip(w3*kk+bg*(1-kk),0,255).astype(np.uint8)
    return t,x,w,k,P
Y,X=np.mgrid[0:S,0:S].astype(np.float32)
def noise(x,s,r): return np.clip(x.astype(np.float32)+r.normal(0,s,x.shape).astype(np.float32),0,255).astype(np.uint8)
def line_k(L,a):
    L=float(L); n=int(np.ceil(L))|1; n+=2; k=np.zeros((n*8,n*8),np.float32); c=n*4; d=L*4*np.array([np.cos(a),np.sin(a)])
    cv2.line(k,tuple(int(v) for v in c-d),tuple(int(v) for v in c+d),1,8); k=cv2.resize(k,(n,n),interpolation=cv2.INTER_AREA); return k/k.sum()
def defocus(x,s,r): return cv2.GaussianBlur(x,(0,0),s)
def motion(x,L,r): return cv2.filter2D(x,-1,line_k(L,r.uniform(0,np.pi)))
def low(x,g,r): return noise(x*g,6,r)
def shadow(x,d,r):
    a=r.uniform(0,2*np.pi); g=(X-S/2-r.uniform(-60,60))*np.cos(a)+(Y-S/2-r.uniform(-60,60))*np.sin(a); return np.clip(x*(d+(1-d)/(1+np.exp(-g/r.uniform(4,30))))[...,None],0,255).astype(np.uint8)
def glare(x,s,r,c=None):
    c=c if c is not None else (S/2+r.uniform(-90,90),S/2+r.uniform(-90,90)); m=np.exp(-((X-c[0])**2+(Y-c[1])**2)/(2*s*s))*330; return np.clip(x+m[...,None],0,255).astype(np.uint8)
def lowres(x,f,r): return cv2.resize(cv2.resize(x,None,fx=f,fy=f,interpolation=cv2.INTER_AREA),(S,S),interpolation=cv2.INTER_LINEAR)
def persp(x,d,r):
    d=int(d); Q=np.float32([[d,d//2],[S,0],[S,S],[d,S-d//2]]); return cv2.warpPerspective(x,cv2.getPerspectiveTransform(np.float32([[0,0],[S,0],[S,S],[0,S]]),Q),(S,S),flags=cv2.INTER_AREA)
def jpeg(x,q): return cv2.imdecode(cv2.imencode(".jpg",x,[1,int(q)])[1],1)
RANGE={"defocus":(2.,5.5),"motion":(8.,24.),"lowlight":(.05,.2),"shadow":(.08,.35),"glare":(25.,75.),"lowres":(.16,.34),"perspective":(100.,260.)}
F={"defocus":defocus,"motion":motion,"lowlight":low,"shadow":shadow,"glare":glare,"lowres":lowres,"perspective":persp}
CONDS=["clean","defocus","motion","lowlight","shadow","glare","lowres","perspective","mixed"]
def degrade(x,c,r,sev=None):
    if c=="clean": return jpeg(noise(x,2,r),92)
    if c=="mixed":
        y=motion(x,r.uniform(5,14),r) if r.random()<.5 else defocus(x,r.uniform(1.2,3.2),r)
        y=shadow(y,r.uniform(.2,.5),r) if r.random()<.5 else (y*r.uniform(.15,.45)).astype(np.uint8)
        return jpeg(noise(y,r.uniform(3,7),r),r.integers(50,85))
    a,b=RANGE[c]; v=sev if sev is not None else r.uniform(a,b); y=F[c](x,v,r)
    return jpeg(noise(y,3,r),80)
def train_degrade(x,r):
    """random composition used only for training (wider and mixed)"""
    y=x
    if r.random()<.08: return jpeg(noise(y,r.uniform(0,4),r),r.integers(60,95))
    u=r.random()
    if u<.33: y=defocus(y,r.uniform(.6,6),r)
    elif u<.70:
        y=motion(y,r.uniform(4,26),r)
        if r.random()<.3: y=defocus(y,r.uniform(.5,1.8),r)
    elif u<.82: y=lowres(y,r.uniform(.15,.5),r)
    u=r.random()
    if u<.2: y=shadow(y,r.uniform(.08,.6),r)
    elif u<.45: y=glare(y,r.uniform(20,80),r)
    elif u<.65: y=np.clip(y*r.uniform(.05,.7),0,255).astype(np.uint8)
    y=noise(y,r.uniform(1,8),r)
    return jpeg(y,r.integers(40,95)) if r.random()<.6 else y
gray=lambda x:cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
