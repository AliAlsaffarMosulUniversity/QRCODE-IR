import matplotlib;matplotlib.use("Agg");import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#9a9a96","xtick.color":"#52514e","ytick.color":"#52514e","text.color":"#0b0b0b"})
B,O="#2a78d6","#eb6834";D=[("OpenCV",55,118),("jsQR",51,162),("ZXing-C++",98,177),("ZBar",59,194),("WeChat",145,237)];f,a=plt.subplots(figsize=(6.6,2.5))
for i,(n,p,q) in enumerate(D):
    p,q=100*p/727,100*q/727;a.plot([p,q],[i,i],color="#c9c8c2",lw=2.5,zorder=1);a.scatter(q,i,s=58,color=B,zorder=3,ec="white");a.scatter(p,i,s=58,color=O,zorder=2,ec="white");a.text(p-.8,i,f"{p:.1f}",ha="right",va="center",fontsize=8);a.text(q+.8,i,f"{q:.1f}",ha="left",va="center",fontsize=8)
a.set_yticks(range(5),[d[0] for d in D]);a.set_xlim(0,40);a.set_ylim(-.5,4.5);a.set_xlabel("Reading rate (%)");a.grid(axis="x",color="#e6e5e0",lw=.6);a.set_axisbelow(True);a.tick_params(length=0)
a.legend([plt.Line2D([],[],marker="o",ls="",color=c,ms=7) for c in(O,B)],["Original photograph","With the motion cascade"],loc="lower center",bbox_to_anchor=(.45,1),ncol=2,frameon=False);f.savefig("figures/figure6_motion.png",dpi=300,bbox_inches="tight",facecolor="white")
