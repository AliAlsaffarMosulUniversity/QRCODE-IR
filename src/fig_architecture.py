import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch as FB
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":"#0b0b0b","savefig.dpi":300})
I="#52514e";BL="#dbe8f8";OR="#fbe3d8";GY="#f0efec";GN="#e4f2e4"
def box(a,x,y,w,h,t,c,fs=7.6):
    a.add_patch(FB((x-w/2,y-h/2),w,h,boxstyle="round,pad=0,rounding_size=.9",fc=c,ec=I,lw=.8));a.text(x,y,t,ha="center",va="center",fontsize=fs,linespacing=1.25)
def ar(a,p,q,ls="-",c=I):a.annotate("",q,p,arrowprops=dict(arrowstyle="-|>",color=c,lw=1,ls=ls,shrinkA=0,shrinkB=0,mutation_scale=8))
def net(a,ch,sz,title,out,top):
    n=len(ch);H=5.6;dy=10.2;W=15;xs=[25+i*(12.5 if n==4 else 6.6)/1 for i in range(n)]
    xs=[24+i*(8.0 if n==4 else 6.0) for i in range(n-1)]
    y=[top-i*dy for i in range(n)]
    a.text(0,top+7.2,title,fontsize=8.8,fontweight="bold",va="center")
    box(a,5,y[0],10,H+1.6,"Input\n640² × 1",GY)
    # encoder / decoder
    for i in range(n-1):
        xl,xr=xs[i],100-xs[i]
        box(a,xl,y[i],W,H,f"2 × Conv 3×3\n{sz[i]}² × {ch[i]}",BL);box(a,xr,y[i],W,H,f"2 × Conv 3×3\n{sz[i]}² × {ch[i]}",OR)
        ar(a,(xl+W/2,y[i]),(xr-W/2,y[i]),ls=(0,(4,2)),c="#2a78d6")
        if xr-xl-W>13:a.text(50,y[i]+1.5,"skip connection",ha="center",fontsize=6.6,color="#2a5fa8")
    box(a,50,y[-1],W+3,H,f"2 × Conv 3×3\n{sz[-1]}² × {ch[-1]}","#e9e2f5")
    for i in range(n-2):
        ar(a,(xs[i+1]-1,y[i]-H/2),(xs[i+1]-1,y[i+1]+H/2));ar(a,(101-xs[i+1],y[i+1]+H/2),(101-xs[i+1],y[i]-H/2))
    e=xs[-1]
    ar(a,(e+3,y[-2]-H/2),(50-W/2-1.5,y[-1]+.0)) if False else None
    if n==4:
        a.plot([e,e],[y[-2]-H/2,y[-1]],color=I,lw=1);ar(a,(e,y[-1]),(50-W/2-1.5,y[-1]))
        a.plot([50+W/2+1.5,100-e],[y[-1]]*2,color=I,lw=1);ar(a,(100-e,y[-1]),(100-e,y[-2]-H/2))
    else:
        ar(a,(45,y[-2]-H/2),(45,y[-1]+H/2));ar(a,(55,y[-1]+H/2),(55,y[-2]-H/2))
    a.text(xs[1]-9.2,(y[0]+y[1])/2+0,"max pooling ↓2",fontsize=6.6,ha="center",va="center",color=I) 
    a.text(100-xs[1]+9.4,(y[0]+y[1])/2,"upsampling ↑2",fontsize=6.6,ha="center",va="center",color=I)
    ar(a,(10,y[0]),(xs[0]-W/2,y[0]));a.text(13.3,y[0]+4.6,"space-to-\ndepth",fontsize=6.4,ha="center",va="center",color=I)
    ar(a,(100-xs[0]+W/2,y[0]),(90,y[0]));a.text(86.7,y[0]+5.6,"Conv 3×3,\ndepth-to-\nspace",fontsize=6.4,ha="center",va="center",color=I)
    box(a,95.2,y[0],10.4,H+1.6,out,GN,7.0)
f,ax=plt.subplots(figsize=(7.2,7.0));f.subplots_adjust(0.01,0.01,.99,.99);ax.set_xlim(-.5,101);ax.set_ylim(-4,101);ax.axis("off")
net(ax,[24,40,64,96],[320,160,80,40],"(a) Networks G and S (0.43 million parameters each)","Output\n640² × 1",91)
net(ax,[32,48,80,128,160],[320,160,80,40,20],"(b) Network M (1.59 million parameters)","Outputs\ngrey, map\n640² × 2",42)
f.savefig("figures/figure1_architecture.png",bbox_inches="tight",pad_inches=.03)
# cascade, two panels
f,axs=plt.subplots(2,1,figsize=(7.2,5.0));f.subplots_adjust(0.01,0.01,.99,.97,hspace=.08)
P=[("(a) First cascade",["$T_0$\nOriginal\nimage","$T_1$\nNetwork G\nscale 1.0","$T_2$\nNetwork S\nscale 1.5","$T_3$\nNetwork S\nscale 1.0"],[GY,BL,OR,OR]),
("(b) Motion cascade",["$T_0$\nOriginal\nimage","$T_1$\nNetwork M, map\nscale 1.0","$T_2$\nNetwork M, grey\nscale 1.5","$T_3$\nNetwork M, map\nscale 1.5"],[GY,OR,BL,OR])]
for a,(t,b,c) in zip(axs,P):
    a.set_xlim(0,100);a.set_ylim(0,41);a.axis("off");a.text(1,39,t,fontsize=8.8,fontweight="bold",va="center");X=[11,36,61,86]
    for i,x in enumerate(X):
        box(a,x,29,17,12,b[i],c[i],7.8);ar(a,(x,23),(x,17.5));box(a,x,15,11,5,"Decoder",
"white",7.8);ar(a,(x,12.5),(x,6))
        a.text(x+.9,9.2,"payload",fontsize=6.6,color=I,va="center")
        if i<3:
            m=x+12.5;a.plot([x+5.5,m,m],[15,15,29],color=I,lw=1);ar(a,(m,29),(X[i+1]-8.5,29));a.text(m+.7,20,"no\npayload",fontsize=6.6,color=I,va="center")
    ar(a,(91.5,15),(96,15));a.text(96.3,15,"unread",fontsize=6.6,color=I,va="center")
    box(a,48.5,3.5,92,5,"Payload passes error correction: stop and return it",GN,7.8)
f.savefig("figures/figure2_cascades.png")
