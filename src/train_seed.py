"""python src/train_seed.py gray|struct SEED STEPS   Same training as train.py, with a chosen seed and a fixed number of steps."""
import sys
kind,seed,STEPS=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);s=open("src/train.py").read()
for a,b in [("float(sys.argv[2])","1.0"),("set_random_seed(3)",f"set_random_seed({seed})"),("np.random.default_rng(0)",f"np.random.default_rng({seed})"),("(f:=(time.time()-t0)/60/mins)<1",f"(f:=n/{STEPS})<1"),('"weights/"+kind+".weights.h5"',f'"weights/seeds/{kind}_{seed}.weights.h5"'),('kind+"_log.npy"',f'"weights/seeds/{kind}_{seed}_log.npy"')]:
    assert s.count(a)==1,a;s=s.replace(a,b)
exec(s[:s.index("np.savez(kind")])
