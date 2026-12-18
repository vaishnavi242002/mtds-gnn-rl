import os as _os
RES=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),"..","results")
import statistics as st, sys
sys.argv=["x"]
exec(open(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),"multiseed.py")).read().replace("__file__",repr(_os.path.abspath(__file__))).split('print("\\n=== per model')[0])
seeds=["seed0","seed42","seed123"]
Us={k:units(D[k][0],G15) for k in seeds+["shaping0"]}
def r(U,a,b,flt=lambda u:True): V=[u for u in U if flt(u)]; return st.mean(u[a]/u[b] for u in V)
print("by size: GNN/Greedy mean±sd | samp/Greedy | GNN+ILS/G+ILS5 | GNN+ILS/G+ILS15 | shaping0 GNN/Greedy   (90-unit basis, 18 per size)")
for n in sizes:
  f=lambda u,n=n:u["n"]==n
  out=[]
  for a,b in [("GNN-RL","Greedy"),("GNN-RL (sampled)","Greedy"),("GNN-RL+ILS","Greedy+ILS"),("GNN-RL+ILS","G15")]:
    v=[r(Us[k],a,b,f) for k in seeds]; out.append(f"{st.mean(v):.4f}±{st.stdev(v):.4f}")
  print(n," | ".join(out)," | ",f"{r(Us['shaping0'],'GNN-RL','Greedy',f):.4f}", " | G+ILS5/Greedy %.4f G15/Greedy %.4f"%(r(Us['seed0'],'Greedy+ILS','Greedy',f),r(Us['seed0'],'G15','Greedy',f)))
print("all", " | ".join(f"{st.mean(v):.4f}±{st.stdev(v):.4f}" for v in [[r(Us[k],a,b) for k in seeds] for a,b in [("GNN-RL","Greedy"),("GNN-RL (sampled)","Greedy"),("GNN-RL+ILS","Greedy+ILS"),("GNN-RL+ILS","G15")]]), " | %.4f"%r(Us['shaping0'],'GNN-RL','Greedy'))
fam_of=[meta[i][0] for i in rand]+[f for f in ("grid","tri","hex") for n in sizes]
print("by family (run-level 15 runs; mean over 3 seeds ± sd):")
for fa in fams:
  J=[i for i in I if meta[i][0]==fa]
  def rr(k,a,b): R=D[k][0]; return st.mean((G15[i] if b=="G15" else R[i][b]) and R[i][a]/(G15[i] if b=="G15" else R[i][b]) for i in J)
  g=[rr(k,"GNN-RL","Greedy") for k in seeds]; e=[rr(k,"GNN-RL+ILS","G15") for k in seeds]
  wtl=[sum(D[k][0][i]["GNN-RL+ILS"]<G15[i] for i in J) for k in seeds],[sum(D[k][0][i]["GNN-RL+ILS"]>G15[i] for i in J) for k in seeds]
  print(f"{fa:5s} GNN/Greedy {st.mean(g):.4f}±{st.stdev(g):.4f}  G15/Greedy {st.mean(G15[i]/R0[i]['Greedy'] for i in J):.4f}  GNN+ILS/G15 {st.mean(e):.4f}±{st.stdev(e):.4f}  wins {wtl[0]} losses {wtl[1]}  LP/Greedy {st.mean(R0[i]['LP-LB']/R0[i]['Greedy'] for i in J):.4f}")
print("median times n=5000 per seed GNN, samp, GNN+ILS:")
for k in seeds:
  T=D[k][1]; J=[i for i in I if meta[i][1]==5000]; print(k,[round(st.median(T[i][m] for i in J),2) for m in ["GNN-RL","GNN-RL (sampled)","GNN-RL+ILS"]])
