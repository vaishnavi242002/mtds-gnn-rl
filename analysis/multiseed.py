"""Multi-seed + reward-ablation analysis over the 120-run / 90-unit benchmark."""
import os as _os
RES=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),"..","results")
import csv,collections,math,random,statistics as st,re,ast,sys
J=_os.path.join
RUNS={"seed0":J(RES,"main_seed0","results_raw.csv"),
      "seed42":J(RES,"main_seed42","results_raw.csv"),
      "seed123":J(RES,"main_seed123","results_raw.csv"),
      "shaping0":J(RES,"main_seed0_no_shaping","results_raw.csv"),
      "seed42_rerun":J(RES,"main_seed42_retrain","results_raw.csv")}
def load(f):
  R=collections.defaultdict(dict);T=collections.defaultdict(dict);meta={};S={}
  for r in csv.DictReader(open(f)):
    i=r["instance"]
    if r["size"]: R[i][r["method"]]=float(r["size"])
    if r["seconds"]: T[i][r["method"]]=float(r["seconds"])
    S[(i,r["method"])]=r["status"]; meta[i]=(r["family"],int(r["n_target"]),int(r["n"]))
    assert r["feasible"] in ("True",""), (f,i,r["method"])
  return R,T,meta,S
D={k:load(v) for k,v in RUNS.items()}
R0,T0,meta,S0=D["seed0"]
I=sorted(R0)
# Greedy+ILS 15s from R2 log
L=[]
for line in open(J(RES,"main_seed0_equaltime_ils15","run.log")):
  m=re.search(r"\[\s*(\d+)/120\]\s+(\w+)\s+n=(\d+)\s+m=(\d+)\s+\(\s*([\d.]+)s\)\s+(\{.*\})",line)
  if m: L.append((m[2],int(m[3]),int(m[4]),ast.literal_eval(m[6])))
fams=["er","ba","ws","rgg","plc","grid","tri","hex"];sizes=[200,500,1000,2000,5000]
seq=[]
for f in fams:
  for n in sizes:
    for s in range(3): seq.append(f"{f}_n{[meta[i][2] for i in I if meta[i][0]==f and meta[i][1]==n][0]}_s{s*1000+n}")
G15={}
for i,l in zip(seq,L):
  assert meta[i][0]==l[0] and meta[i][2]==l[1] and R0[i]["Greedy"]==l[3]["Greedy"]; G15[i]=l[3]["Greedy+ILS"]
for k,(R,T,m,S) in D.items():
  assert set(R)==set(I), k
  assert all(R[i]["Greedy"]==R0[i]["Greedy"] for i in I), k
print("all runs: same 120 instances, identical Greedy, all solutions feasible")
# independent units
rand=[i for i in I if meta[i][0] in("er","ba","ws","rgg","plc")]
lat=[[i for i in I if meta[i][0]==f and meta[i][1]==n] for f in("grid","tri","hex") for n in sizes]
def units(R,extra=None):
  get=lambda i,m: (extra[i] if m=="G15" else R[i][m])
  U=[{m:get(i,m) for m in ["Greedy","Greedy+ILS","GNN-RL","GNN-RL (sampled)","GNN-RL+ILS","G15"]} | {"n":meta[i][1]} for i in rand]
  for J in lat: U.append({m:st.mean(get(i,m) for i in J) for m in ["Greedy","Greedy+ILS","GNN-RL","GNN-RL (sampled)","GNN-RL+ILS","G15"]}|{"n":meta[J[0]][1]})
  return U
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
def boot(x,B=10000,seed=1):
  rnd=random.Random(seed);n=len(x);ms=sorted(st.mean(rnd.choices(x,k=n)) for _ in range(B));return ms[int(.025*B)],ms[int(.975*B)]
def cmp(U,a,b):
  d=[u[a]-u[b] for u in U];x=[u[a]/u[b] for u in U]
  return dict(W=sum(v<-1e-9 for v in d),T=sum(abs(v)<=1e-9 for v in d),L=sum(v>1e-9 for v in d),ratio=st.mean(x),ci=boot(x),p=wil(d))
E=[i for i in I if R0[i].get("Exact-ILP") and S0[(i,"Exact-ILP")]=="OPTIMAL"]
print("\n=== per model (90 independent graphs) ===")
res={}
for k,(R,T,m,S) in D.items():
  U=units(R,G15);rr={}
  for lab,a,b in [("GNN/Greedy","GNN-RL","Greedy"),("samp/Greedy","GNN-RL (sampled)","Greedy"),("GNN/G+ILS5","GNN-RL","Greedy+ILS"),("GNN+ILS/G+ILS5","GNN-RL+ILS","Greedy+ILS"),("GNN+ILS/G+ILS15","GNN-RL+ILS","G15")]:
    c=cmp(U,a,b);rr[lab]=c
    print(f"{k:13s} {lab:16s} W/T/L {c['W']:2d}/{c['T']:2d}/{c['L']:2d} ratio {c['ratio']:.4f} CI [{c['ci'][0]:.4f},{c['ci'][1]:.4f}] p {c['p']:.2e}")
  hit=lambda mm: sum(R[i][mm]==R0[i]["Exact-ILP"] for i in E); gap=lambda mm: st.mean((R[i][mm]-R0[i]["Exact-ILP"])/R0[i]["Exact-ILP"]*100 for i in E)
  rr["exact"]={mm:(hit(mm),gap(mm)) for mm in ["GNN-RL","GNN-RL (sampled)","GNN-RL+ILS","Greedy+ILS"]}
  print(f"{k:13s} exact(24): "+"  ".join(f"{mm}:{h}/24,{g:.2f}%" for mm,(h,g) in rr["exact"].items()))
  print(f"{k:13s} max GNN+ILS time {max(T[i]['GNN-RL+ILS'] for i in I):.2f}s  median GNN time n=5000 {st.median(T[i]['GNN-RL'] for i in I if meta[i][1]==5000):.2f}s")
  print(f"{k:13s} ratio by size GNN/Greedy: "+" ".join(f"{n}:{st.mean(R[i]['GNN-RL']/R[i]['Greedy'] for i in I if meta[i][1]==n):.4f}" for n in sizes))
  print(f"{k:13s} equal-time by size W/T/L: "+" ".join(f"{n}:{c['W']}/{c['T']}/{c['L']}(p={c['p']:.3f})" for n in sizes for c in [cmp([u for u in U if u['n']==n],'GNN-RL+ILS','G15')]))
  print(f"{k:13s} random-only equal-time: {cmp(U[:75],'GNN-RL+ILS','G15')}")
  res[k]=rr
print("\n=== mean +- sd over 3 training seeds (seed0, seed42, seed123) ===")
for lab in ["GNN/Greedy","samp/Greedy","GNN/G+ILS5","GNN+ILS/G+ILS5","GNN+ILS/G+ILS15"]:
  v=[res[k][lab]["ratio"] for k in ["seed0","seed42","seed123"]];w=[res[k][lab]["W"] for k in ["seed0","seed42","seed123"]];p=[res[k][lab]["p"] for k in ["seed0","seed42","seed123"]]
  print(f"{lab:16s} ratio {st.mean(v):.4f} +- {st.stdev(v):.4f}  per-seed {[round(x,4) for x in v]}  wins {w}  p {[f'{x:.1e}' for x in p]}")
for mm in ["GNN-RL","GNN-RL (sampled)","GNN-RL+ILS"]:
  h=[res[k]["exact"][mm][0] for k in ["seed0","seed42","seed123"]];g=[res[k]["exact"][mm][1] for k in ["seed0","seed42","seed123"]]
  print(f"exact {mm:17s} optimal {h}  gap {st.mean(g):.2f}+-{st.stdev(g):.2f}")
print("\n=== seed-ensemble style: per-instance mean over 3 seeds vs baselines (90 units) ===")
Us=[units(D[k][0],G15) for k in ["seed0","seed42","seed123"]]
Um=[{m:st.mean(U[j][m] for U in Us) for m in Us[0][0]} for j in range(90)]
for a,b in [("GNN-RL","Greedy"),("GNN-RL+ILS","Greedy+ILS"),("GNN-RL+ILS","G15")]:
  c=cmp(Um,a,b);print(f"seed-avg {a} vs {b}: W/T/L {c['W']}/{c['T']}/{c['L']} ratio {c['ratio']:.4f} CI [{c['ci'][0]:.4f},{c['ci'][1]:.4f}] p {c['p']:.2e}")
print("\n=== reward-shaping ablation: shaping0 vs shaping1 (same seed 0), 90 units ===")
U1=units(D["seed0"][0],G15);U0=units(D["shaping0"][0],G15)
for m in ["GNN-RL","GNN-RL (sampled)","GNN-RL+ILS"]:
  pr=[{"a":u0[m],"b":u1[m]} for u0,u1 in zip(U0,U1)];c=cmp(pr,"a","b")
  print(f"{m:17s} shaping0 vs shaping1(seed0): W/T/L {c['W']}/{c['T']}/{c['L']} ratio {c['ratio']:.4f} CI [{c['ci'][0]:.4f},{c['ci'][1]:.4f}] p {c['p']:.2e}")
  pr=[{"a":u0[m],"b":st.mean(U[j][m] for U in Us)} for j,u0 in enumerate(U0)];c=cmp(pr,"a","b")
  print(f"{m:17s} shaping0 vs mean of 3 shaped seeds: W/T/L {c['W']}/{c['T']}/{c['L']} ratio {c['ratio']:.4f} CI [{c['ci'][0]:.4f},{c['ci'][1]:.4f}] p {c['p']:.2e}")
for fam in fams:
  J=[i for i in I if meta[i][0]==fam]
  print(f"  {fam:5s} GNN/Greedy shaping1(seed0) {st.mean(D['seed0'][0][i]['GNN-RL']/R0[i]['Greedy'] for i in J):.4f}  shaping0 {st.mean(D['shaping0'][0][i]['GNN-RL']/R0[i]['Greedy'] for i in J):.4f}  seed42 {st.mean(D['seed42'][0][i]['GNN-RL']/R0[i]['Greedy'] for i in J):.4f}  seed123 {st.mean(D['seed123'][0][i]['GNN-RL']/R0[i]['Greedy'] for i in J):.4f}")
print("\n=== same-seed rerun (seed42 vs seed42_rerun) ===")
Ua=units(D["seed42"][0],G15);Ub=units(D["seed42_rerun"][0],G15)
for m in ["GNN-RL","GNN-RL+ILS"]:
  pr=[{"a":a[m],"b":b[m]} for a,b in zip(Ua,Ub)];c=cmp(pr,"a","b");print(m,c)
