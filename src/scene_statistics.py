from common import *
import qrcode
m=[];v=[]
for i in range(150):
    r=np.random.default_rng([3001,i]);t,x,w,k,P=scene(r)
    r2=np.random.default_rng([3001,i]);t2=payload(r2);q=qrcode.QRCode(error_correction=int(r2.choice([0,1,2,3])),box_size=8,border=4);q.add_data(t2);q.make();n=q.modules_count+8
    s=np.mean([np.linalg.norm(P[j]-P[(j+1)%4]) for j in range(4)]);m.append(s/n);v.append(q.version)
print("module px",np.percentile(m,[0,25,50,75,100]).round(2),"version",np.percentile(v,[0,50,100]))
