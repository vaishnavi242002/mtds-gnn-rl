"""Builds pgfplots/TikZ data for the paper figures (training curves, Grid-196 solutions)."""
import os as _os
RES=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),"..","results")
import csv,re,sys,os
csv.field_size_limit(10**9)
OUT=sys.argv[1] if len(sys.argv)>1 else "figdata"
os.makedirs(OUT,exist_ok=True)
# ---- training curves: 4-point (100-round) moving average of validation ratio, and loss
logs={k:os.path.join(RES,"training",d,"run.log") for k,d in [("s0","seed0"),("s42","seed42"),("s123","seed123"),("sh0","seed0_no_shaping")]}
STY={"s0":("black","solid","Seed 0"),"s42":("blue!70!black","dashed","Seed 42"),"s123":("orange!85!black","dotted","Seed 123"),"sh0":("red!70!black","dashdotted","Seed 0, $\\lambda=0$")}
fv=open(os.path.join(OUT,"training_val.tex"),"w"); fl=open(os.path.join(OUT,"training_loss.tex"),"w")
for k,p in logs.items():
  pts=[(int(m.group(1)),float(m.group(2)),float(m.group(3))) for m in re.finditer(r"round\s+(\d+) \| eps [\d.]+ \| loss ([\d.]+) .*?val \|D\|/\|D_greedy\| ([\d.]+)",open(p).read())]
  w=4; va=[(pts[i][0],sum(x[2] for x in pts[i-w+1:i+1])/w) for i in range(w-1,len(pts))]
  c,d,lab=STY[k]
  fv.write(f"\\addplot[{c},{d},thick] coordinates {{"+"".join(f"({r},{v:.4f})" for r,v in va)+"};\n\\addlegendentry{"+lab+"}\n")
  fl.write(f"\\addplot[{c},{d},thick] coordinates {{"+"".join(f"({r},{l:.6f})" for r,l,_ in pts if l>0)+"};\n")
  print(k,len(pts),"best",min(x[2] for x in pts))
fv.close(); fl.close()
# ---- Grid 14x14 solutions (instance grid_n196_s200, run R1)
rows={r["method"]:r for r in csv.DictReader(open(os.path.join(RES,"main_seed0","results_raw.csv"))) if r["instance"]=="grid_n196_s200"}
a=b=14
def nb(v):
  i,j=divmod(v,b); return [x*b+y for x,y in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)) if 0<=x<a and 0<=y<b]
with open(os.path.join(OUT,"grid.tex"),"w") as f:
  for meth,key in [("Greedy","greedy"),("GNN-RL","gnn"),("Exact-ILP","exact")]:
    S=set(eval(rows[meth]["selected_vertices"]))
    assert all(any(u in S for u in nb(v)) for v in range(a*b)), meth   # verifies TDS under row-major mapping
    f.write(f"\\def\\grid{key}{{"+",".join(f"{v%b}/{v//b}" for v in sorted(S))+"}\n")
    print(meth,len(S),"verified TDS")
