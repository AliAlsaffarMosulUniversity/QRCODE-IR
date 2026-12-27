import json,numpy as np,matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#9a9a96","xtick.color":"#52514e","ytick.color":"#52514e","text.color":"#0b0b0b","savefig.dpi":300})
B,O="#2a78d6","#eb6834";GR="#c9c8c2"
# Fig 1 pipeline
f,a=plt.subplots(figsize=(7.2,2.5));a.set_xlim(0,100);a.set_ylim(0,36);a.axis("off")
bx=[("T0\nOriginal\nimage",3,"#f0efec"),("T1\nNetwork G\nscale 1.0",27,"#dbe8f8"),("T2\nNetwork S\nscale 1.5",51,"#fbe3d8"),("T3\nNetwork S\nscale 1.0",75,"#fbe3d8")]
for t,x,c in bx:
    a.add_patch(FancyBboxPatch((x,20),14,14,boxstyle="round,pad=0,rounding_size=1.2",fc=c,ec="#52514e",lw=.8));a.text(x+7,27,t,ha="center",va="center",fontsize=8.5)
    a.annotate("",(x+7,14.8),(x+7,20),arrowprops=dict(arrowstyle="->",color="#52514e",lw=1));a.text(x+7,12.4,"Decoder",ha="center",va="center",fontsize=8.5,bbox=dict(boxstyle="round,pad=.35",fc="white",ec="#52514e",lw=.8))
    a.annotate("",(x+7,4.5),(x+7,10),arrowprops=dict(arrowstyle="->",color="#52514e",lw=1))
for i,x in enumerate((3,27,51)):
    a.annotate("",(x+24,27),(x+11.6,12.4),arrowprops=dict(arrowstyle="->",color="#52514e",lw=1,connectionstyle="angle,angleA=0,angleB=90,rad=4",shrinkA=2));a.text(x+18.9,8.6,"no payload",ha="center",fontsize=7.5,color="#52514e")
a.text(96,8.6,"unread",ha="center",fontsize=7.5,color="#52514e");a.annotate("",(97,12.4),(87,12.4),arrowprops=dict(arrowstyle="->",color="#52514e",lw=1))
a.add_patch(FancyBboxPatch((3,.5),86,4,boxstyle="round,pad=0,rounding_size=1",fc="#e4f2e4",ec="#52514e",lw=.8));a.text(46,2.5,"Payload passes error correction: stop and return it",ha="center",va="center",fontsize=8.5)
f.savefig("fig1.png",bbox_inches="tight",facecolor="white")
# Fig 3 conditions
F=json.load(open("final.json"));cs=[("glare","Glare"),("motion","Motion"),("defocus","Defocus"),("mixed","Mixed"),("lowres","Low resolution"),("lowlight","Low light"),("shadow","Shadow"),("perspective","Perspective"),("clean","Clean")]
f,a=plt.subplots(figsize=(6.6,3.7));cs=sorted(cs,key=lambda c:F["prop_jsqr"]["by"][c[0]]-F["jsqr"]["by"][c[0]])
for i,(k,n) in enumerate(cs):
    p,q=F["jsqr"]["by"][k],F["prop_jsqr"]["by"][k];a.plot([p,q],[i,i],color=GR,lw=2.5,zorder=1,solid_capstyle="round");a.scatter(q,i,s=58,color=B,zorder=3,ec="white",lw=1);a.scatter(p,i,s=58,color=O,zorder=2,ec="white",lw=1)
    if q-p>.5:a.text(p-2.4,i,f"{p:.1f}",ha="right",va="center",fontsize=8);a.text(q+2.4,i,f"{q:.1f}",ha="left",va="center",fontsize=8)
    else:a.text(q+2.4,i,f"{q:.1f}",ha="left",va="center",fontsize=8)
a.set_yticks(range(9),[n for _,n in cs]);a.set_xlim(0,108);a.set_xticks(range(0,101,20));a.set_xlabel("Reading rate (%)");a.grid(axis="x",color="#e6e5e0",lw=.6);a.set_axisbelow(True);a.tick_params(length=0)
h=[plt.Line2D([],[],marker="o",ls="",color=O,ms=7),plt.Line2D([],[],marker="o",ls="",color=B,ms=7)];a.legend(h,["jsQR on the original image","jsQR with the proposed cascade"],loc="lower center",bbox_to_anchor=(.45,1),ncol=2,frameon=False)
f.savefig("fig3.png",bbox_inches="tight",facecolor="white")
# Fig 4 severity
W=json.load(open("sweep.json"));T=[("defocus","Defocus","Blur σ (px)"),("motion","Motion","Kernel length (px)"),("glare","Glare","Spot σ (px)"),("lowres","Low resolution","Scale kept (%)")]
f,ax=plt.subplots(2,2,figsize=(6.8,4.9),sharey=True)
for a,(k,n,xl) in zip(ax.flat,T):
    for d,ls in(("jsqr","-"),):
        for nm,c in(("raw",O),("G+S",B)):
            p=np.array(W[f"{k}|{d}|{nm}"]);x=p[:,0]*(100 if k=="lowres" else 1);a.plot(x,p[:,1],color=c,lw=2,marker="o",ms=5,mec="white",mew=.8,clip_on=False)
    if k=="lowres":a.invert_xaxis()
    a.set_title(n,loc="left",fontsize=9.5,fontweight="bold");a.set_xlabel(xl);a.set_ylim(0,100);a.grid(axis="y",color="#e6e5e0",lw=.6);a.tick_params(length=0)
for a in ax[:,0]:a.set_ylabel("Reading rate (%)")
f.legend([plt.Line2D([],[],color=O,lw=2,marker="o"),plt.Line2D([],[],color=B,lw=2,marker="o")],["jsQR on the original image","jsQR with original, G and S"],loc="upper center",ncol=2,frameon=False);f.tight_layout(rect=(0,0,1,.95));f.savefig("fig4.png",bbox_inches="tight",facecolor="white")
