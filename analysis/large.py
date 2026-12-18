import os as _os
RES=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),"..","results")
import csv,collections,statistics as st,math,sys
csv.field_size_limit(10**9)
f=_os.path.join(RES,"large_seed0","results_raw.csv")
R=collections.defaultdict(dict);T=collections.defaultdict(dict);meta={};S={}
for r in csv.DictReader(open(f)):
  i=r["instance"];meta[i]=(r["family"],int(r["n_target"]),int(r["n"]),int(r["m"]))
  S[(i,r["method"])]=r["status"]
  if r["size"]: R[i][r["method"]]=float(r["size"])
  if r["seconds"]: T[i][r["method"]]=float(r["seconds"])
  assert r["feasible"] in("True",""),(i,r["method"],r["feasible"])
I=sorted(R);print(len(I),"instances")
print("LP status:",collections.Counter(S[(i,'LP-LB')] for i in I if (i,'LP-LB') in S))
print("LP missing:",[(i,S.get((i,'LP-LB'))) for i in I if 'LP-LB' not in R[i]])
fams=["er","ba","ws","rgg","plc","grid","tri","hex"];sizes=[10000,20000,50000]
def ncdf(z): return 0.5*(1+math.erf(z/math.sqrt(2)))
def wil(d):
  d=[x for x in d if abs(x)>1e-12];n=len(d)
  if n==0: return 1.0
  a=sorted((abs(x),k) for k,x in enumerate(d));r=[0]*n;i=0;tie=0
  while i<n:
    j=i
    while j+1<n and abs(a[j+1][0]-a[i][0])<1e-12: j+=1
    for k in range(i,j+1): r[a[k][1]]=(i+j)/2+1
    t=j-i+1;tie+=t**3-t;i=j+1
  wp=sum(x for x,y in zip(r,d) if y>0);mu=n*(n+1)/4;sd=math.sqrt(n*(n+1)*(2*n+1)/24-tie/48)
  return 2*(1-ncdf(abs((wp-mu)/sd)))
# units: random + lattice dedup
rand=[i for i in I if meta[i][0] in("er","ba","ws","rgg","plc")]
M=["Greedy","Greedy+ILS","GNN-RL","GNN-RL (sampled)","GNN-RL+ILS"]
U=[dict({m:R[i][m] for m in M},n=meta[i][1],f=meta[i][0]) for i in rand]
for fa in("grid","tri","hex"):
  for n in sizes:
    J=[i for i in I if meta[i][0]==fa and meta[i][1]==n]
    print(fa,n,{(meta[i][2],meta[i][3]) for i in J})
    U.append(dict({m:st.mean(R[i][m] for i in J) for m in M},n=n,f=fa))
print(len(U),"independent units")
def cmp(V,a,b):
  d=[u[a]-u[b] for u in V];return f"W/T/L {sum(v<0 for v in d)}/{sum(v==0 for v in d)}/{sum(v>0 for v in d)} ratio {st.mean(u[a]/u[b] for u in V):.4f} p {wil(d):.2e}"
for a,b in [("GNN-RL","Greedy"),("GNN-RL (sampled)","Greedy"),("GNN-RL","Greedy+ILS"),("GNN-RL+ILS","Greedy+ILS")]:
  print(f"ALL {a} vs {b}: {cmp(U,a,b)}")
  for n in sizes: print(f"   n={n}: {cmp([u for u in U if u['n']==n],a,b)}")
  print(f"   random-only: {cmp(U[:len(rand)],a,b)}")
print("=== by family (GNN/Greedy, G+ILS/Greedy, GNN+ILS/Greedy; GNN+ILS vs G+ILS)")
for fa in fams:
  V=[u for u in U if u['f']==fa]
  print(f"{fa:5s} {st.mean(u['GNN-RL']/u['Greedy'] for u in V):.4f} {st.mean(u['Greedy+ILS']/u['Greedy'] for u in V):.4f} {st.mean(u['GNN-RL+ILS']/u['Greedy'] for u in V):.4f} | {cmp(V,'GNN-RL+ILS','Greedy+ILS')}")
print("=== by size ratios (run level)")
for n in sizes:
  J=[i for i in I if meta[i][1]==n]
  print(n,"n range",min(meta[i][2] for i in J),max(meta[i][2] for i in J)," ".join(f"{m}:{st.mean(R[i][m]/R[i]['Greedy'] for i in J):.4f}" for m in M+["LP-LB"] if all(m in R[i] for i in J) or m!="LP-LB"))
  Jl=[i for i in J if 'LP-LB' in R[i]]
  print("   LP gap%:"," ".join(f"{m}:{st.mean((R[i][m]-R[i]['LP-LB'])/R[i]['LP-LB']*100 for i in Jl):.2f}" for m in M),"(n_lp=%d)"%len(Jl))
  print("   median s:"," ".join(f"{m}:{st.median(T[i][m] for i in J if m in T[i]):.2f}" for m in M+["LP-LB"]),"| max GNN+ILS %.1f"%max(T[i]['GNN-RL+ILS'] for i in J))
  print("   mean s  :"," ".join(f"{m}:{st.mean(T[i][m] for i in J if m in T[i]):.2f}" for m in M+["LP-LB"]))
  for fa in fams:
    Jf=[i for i in J if meta[i][0]==fa]; print(f"     {fa:5s} n={meta[Jf[0]][2]:6d} GNN {st.mean(T[i]['GNN-RL'] for i in Jf):6.1f}s samp {st.mean(T[i]['GNN-RL (sampled)'] for i in Jf):6.1f}s GNN+ILS max {max(T[i]['GNN-RL+ILS'] for i in Jf):6.1f}s LP {st.mean(T[i]['LP-LB'] for i in Jf if 'LP-LB' in T[i]) if any('LP-LB' in T[i] for i in Jf) else float('nan'):6.1f}s")
  print("   GNN+ILS extra over G+ILS: median %.2f max %.2f"%(st.median(T[i]['GNN-RL+ILS']-T[i]['Greedy+ILS'] for i in J),max(T[i]['GNN-RL+ILS']-T[i]['Greedy+ILS'] for i in J)))
print("=== full table mean |D|")
for fa in fams:
  for n in sizes:
    J=[i for i in I if meta[i][0]==fa and meta[i][1]==n]
    lp=[R[i]['LP-LB'] for i in J if 'LP-LB' in R[i]]
    print(fa,n,meta[J[0]][2],"LP",f"{st.mean(lp):.1f}" if lp else "--",len(lp)," ".join(f"{st.mean(R[i][m] for i in J):.1f}" for m in M))
print("=== unit-basis by size (18 units/size)")
for n in sizes:
  V=[u for u in U if u['n']==n]
  print(n," ".join(f"{m}:{st.mean(u[m]/u['Greedy'] for u in V):.4f}" for m in M))
print("all"," ".join(f"{m}:{st.mean(u[m]/u['Greedy'] for u in U):.4f}" for m in M))
