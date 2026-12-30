"""LENet of Li et al. (arXiv:2510.12098), built from the authors' own file LENet_arch.py (https://github.com/leejianping/ADNet)."""
import os,re,torch,torch.nn as nn
D=os.environ.get("ADNET","ADNet")+"/basicsr/archs/"
u=open(D+"arch_util.py",encoding="utf8").read();i=u.index("class LayerNormFunction");ns={"torch":torch,"nn":nn};exec(u[i:],ns)
s=open(D+"LENet_arch.py",encoding="utf8").read().split("def count_parameters")[0].replace("from basicsr.archs.arch_util import LayerNorm2d","");exec(s,ns)
LENet=ns["LENet"]
