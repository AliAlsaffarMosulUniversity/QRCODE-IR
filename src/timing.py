import sys;sys.argv=["x","tm"]
src=open("src/evalset.py").read().split("W=cv2.wechat")[0];exec(src)
import numpy as np
r=np.random.default_rng([3001,0]);t,x,*_=scene(r);g=gray(degrade(x,"defocus",np.random.default_rng(1)))
for k in("struct","gray","srcnn"):
    TM.clear();[run(k,g) for _ in range(40)];print(k,"640",np.median(TM[k][5:]).round(1))
TM.clear();[run("struct",rs(g,1.5)) for _ in range(40)];print("struct 960",np.median(TM["struct"][5:]).round(1))
for n,f in(("rl",rl),("sauvola",sauvola),("clahe",clahe.apply)):
    q=[]
    for _ in range(30):s=time.perf_counter();f(g);q.append(1e3*(time.perf_counter()-s))
    print(n,np.median(q).round(1))
