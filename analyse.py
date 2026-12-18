import csv,collections,math,statistics as st,sys
f=sys.argv[1]
R=collections.defaultdict(dict);T=collections.defaultdict(dict);S={};meta={}
for r in csv.DictReader(open(f)):
  i=r["instance"];m=r["method"]
  R[i][m]=float(r["size"]);T[i][m]=float(r["seconds"]) if r["seconds"] else float("nan");S[(i,m)]=r["status"]
  meta[i]=(r["family"],int(r["n_target"]),int(r["n"]))
def ncdf(z): return 0.5*(1+math.erf(z/math.sqrt(2)))
def wilcoxon(d):
  d=[x for x in d if x!=0];n=len(d)
  if n==0: return 0,1.0
  a=sorted((abs(x),k) for k,x in enumerate(d));ranks=[0]*n;i=0;tie=0
  while i<n:
    j=i
    while j+1<n and a[j+1][0]==a[i][0]: j+=1
    rk=(i+j)/2+1
    for k in range(i,j+1): ranks[a[k][1]]=rk
    t=j-i+1;tie+=t**3-t;i=j+1
  wp=sum(r for r,x in zip(ranks,d) if x>0)
  mu=n*(n+1)/4;sd=math.sqrt(n*(n+1)*(2*n+1)/24-tie/48)
  z=(wp-mu)/sd if sd>0 else 0
  return n,2*(1-ncdf(abs(z)))
def cmp(a,b,I,label):
  d=[R[i][a]-R[i][b] for i in I]
  w=sum(x<0 for x in d);t=sum(x==0 for x in d);l=sum(x>0 for x in d)
  n,p=wilcoxon(d)
  rat=st.mean(R[i][a]/R[i][b] for i in I)
  print(f"  {label:<14} {a:>17} vs {b:<11} n={len(I):3d} W/T/L={w:3d}/{t:3d}/{l:3d} mean diff={st.mean(d):+7.2f} ratio={rat:.4f} p2={p:.2e}")
  return p
I=sorted(R)
print("=== Overall ===")
ps={}
for a,b in [("GNN-RL","Greedy"),("GNN-RL (sampled)","Greedy"),("GNN-RL+ILS","Greedy+ILS"),("GNN-RL","Greedy+ILS"),("GNN-RL+ILS","Greedy")]:
  ps[(a,b)]=cmp(a,b,I,"all")
# Holm
print("Holm-adjusted:")
items=sorted(ps.items(),key=lambda kv:kv[1]);m=len(items);run=0
for k,(key,p) in enumerate(items):
  run=max(run,min(1,(m-k)*p));print(f"  {key[0]} vs {key[1]}: raw {p:.2e} holm {run:.2e}")
print("=== By size ===")
for n in sorted({meta[i][1] for i in I}):
  J=[i for i in I if meta[i][1]==n]
  cmp("GNN-RL","Greedy",J,f"n={n}");cmp("GNN-RL+ILS","Greedy+ILS",J,f"n={n}")
print("=== By family ===")
for fam in sorted({meta[i][0] for i in I}):
  J=[i for i in I if meta[i][0]==fam]
  cmp("GNN-RL","Greedy",J,fam);cmp("GNN-RL+ILS","Greedy+ILS",J,fam)
print("=== Excluding hex ===")
J=[i for i in I if meta[i][0]!="hex"];cmp("GNN-RL+ILS","Greedy+ILS",J,"no-hex");cmp("GNN-RL","Greedy",J,"no-hex")
J=[i for i in I if meta[i][0] not in("hex","tri")];cmp("GNN-RL+ILS","Greedy+ILS",J,"no-hex-tri")
print("=== Runtime mean seconds by size ===")
ms=["Greedy","Greedy+ILS","GNN-RL","GNN-RL (sampled)","GNN-RL+ILS","LP-LB","Exact-ILP"]
print("  n     "+"  ".join(f"{m[:12]:>12}" for m in ms))
for n in sorted({meta[i][1] for i in I}):
  J=[i for i in I if meta[i][1]==n]
  print(f"  {n:<5} "+"  ".join(f"{st.mean([T[i][m] for i in J if m in T[i]]) if any(m in T[i] for i in J) else float('nan'):12.3f}" for m in ms))
print("  GNN+ILS minus Greedy+ILS time: mean %.2fs max %.2fs"%(st.mean(T[i]["GNN-RL+ILS"]-T[i]["Greedy+ILS"] for i in I),max(T[i]["GNN-RL+ILS"]-T[i]["Greedy+ILS"] for i in I)))
print("=== Exact (OPTIMAL only) ===")
E=[i for i in I if "Exact-ILP" in R[i] and S[(i,"Exact-ILP")]=="OPTIMAL"]
F=[i for i in I if "Exact-ILP" in R[i] and S[(i,"Exact-ILP")]!="OPTIMAL"]
print("  non-optimal exact:",[(i,R[i]["Exact-ILP"],S[(i,'Exact-ILP')]) for i in F])
for m in ms[:5]:
  hit=sum(R[i][m]==R[i]["Exact-ILP"] for i in E);gap=st.mean((R[i][m]-R[i]["Exact-ILP"])/R[i]["Exact-ILP"]*100 for i in E)
  print(f"  {m:<17} optimal {hit}/{len(E)}  mean gap {gap:.2f}%")
print("  exact sizes:",sorted({(meta[i][0],meta[i][2]) for i in E+F}))
