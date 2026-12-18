"""Equal-time comparison on the large benchmark: run L (ILS 5 s + sampling) vs run E (ILS 35/75/120 s, rollouts 1)."""
import os as _os
RES=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),"..","results")
import csv,collections,statistics as st,math,random
csv.field_size_limit(10**9)
def load(f):
  R=collections.defaultdict(dict);T=collections.defaultdict(dict);meta={}
  for r in csv.DictReader(open(f)):
    i=r["instance"];meta[i]=(r["family"],int(r["n_target"]),int(r["n"]),int(r["m"]))
    assert r["feasible"] in("True",""),(f,i,r["method"])
    if r["size"]: R[i][r["method"]]=float(r["size"])
    if r["seconds"]: T[i][r["method"]]=float(r["seconds"])
  return R,T,meta
RL,TL,meta=load(_os.path.join(RES,"large_seed0","results_raw.csv"))
RE,TE,mE={},{},{}
for n,b in [("10k",35),("20k",75),("50k",120)]:
  a,t,m=load(_os.path.join(RES,f"large_equaltime_{n}","results_raw.csv")); RE.update(a);TE.update(t);mE.update(m)
I=sorted(RL); assert set(I)==set(RE), "instance mismatch"
assert all(RL[i]["Greedy"]==RE[i]["Greedy"] for i in I); print("72 instances matched, Greedy identical, all feasible")
print("deterministic GNN-RL identical L vs E:",sum(RL[i]["GNN-RL"]==RE[i]["GNN-RL"] for i in I),"/72")
viol=[(i,round(TL[i]["GNN-RL+ILS"],1),round(TE[i]["Greedy+ILS"],1)) for i in I if TL[i]["GNN-RL+ILS"]>TE[i]["Greedy+ILS"]]
print("time check: runs where GNN+ILS(L) took longer than Greedy+ILS(E):",len(viol),viol)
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
V={"G":lambda i:RL[i]["Greedy"],"G5":lambda i:RL[i]["Greedy+ILS"],"GNN":lambda i:RL[i]["GNN-RL"],"GNNILS5":lambda i:RL[i]["GNN-RL+ILS"],
   "GB":lambda i:RE[i]["Greedy+ILS"],"GNNdetB":lambda i:RE[i]["GNN-RL+ILS"]}
rand=[i for i in I if meta[i][0] in("er","ba","ws","rgg","plc")]
U=[dict({k:f(i) for k,f in V.items()},n=meta[i][1],fam=meta[i][0]) for i in rand]
for fa in("grid","tri","hex"):
  for n in (10000,20000,50000):
    J=[i for i in I if meta[i][0]==fa and meta[i][1]==n]
    U.append(dict({k:st.mean(f(i) for i in J) for k,f in V.items()},n=n,fam=fa))
def cmp(W,a,b):
  d=[u[a]-u[b] for u in W];x=[u[a]/u[b] for u in W];c=boot(x)
  return f"W/T/L {sum(v<-1e-9 for v in d):2d}/{sum(abs(v)<=1e-9 for v in d):2d}/{sum(v>1e-9 for v in d):2d} ratio {st.mean(x):.4f} CI [{c[0]:.4f},{c[1]:.4f}] p {wil(d):.2e}"
for lab,a,b in [("PRIMARY equal-time: GNN+ILS[5s+samp] vs Greedy+ILS[B]","GNNILS5","GB"),
                ("secondary near-equal: GNN(det)+ILS[B] vs Greedy+ILS[B]","GNNdetB","GB"),
                ("GNN-RL alone vs Greedy+ILS[B]","GNN","GB"),
                ("Greedy+ILS[B] vs Greedy+ILS[5s]","GB","G5"),
                ("GNN(det)+ILS[B] vs GNN+ILS[5s+samp]","GNNdetB","GNNILS5")]:
  print("\n==",lab); print("   all 54 :",cmp(U,a,b)); print("   random :",cmp(U[:45],a,b))
  for n in (10000,20000,50000): print(f"   n={n:5d}:",cmp([u for u in U if u['n']==n],a,b))
print("\n== ratio to Greedy by size (54 distinct graphs)")
for n in (10000,20000,50000,"all"):
  W=[u for u in U if n=="all" or u['n']==n]
  print(n," ".join(f"{k}:{st.mean(u[k]/u['G'] for u in W):.4f}" for k in ["G5","GB","GNN","GNNILS5","GNNdetB"]))
print("\n== per family: GNN+ILS[5s+samp] vs Greedy+ILS[B] (9 runs each) ; GNN(det)+ILS[B] vs Greedy+ILS[B]")
for fa in ["er","ba","ws","rgg","plc","grid","tri","hex"]:
  J=[i for i in I if meta[i][0]==fa]
  d1=[RL[i]["GNN-RL+ILS"]-RE[i]["Greedy+ILS"] for i in J]; d2=[RE[i]["GNN-RL+ILS"]-RE[i]["Greedy+ILS"] for i in J]
  r1=st.mean(RL[i]["GNN-RL+ILS"]/RE[i]["Greedy+ILS"] for i in J); r2=st.mean(RE[i]["GNN-RL+ILS"]/RE[i]["Greedy+ILS"] for i in J)
  print(f"{fa:5s} primary W/L {sum(x<0 for x in d1)}/{sum(x>0 for x in d1)} ratio {r1:.4f} | det+ILS[B] W/L {sum(x<0 for x in d2)}/{sum(x>0 for x in d2)} ratio {r2:.4f} | GB/G {st.mean(RE[i]['Greedy+ILS']/RL[i]['Greedy'] for i in J):.4f}")
print("\n== times (median s)")
for n in (10000,20000,50000):
  J=[i for i in I if meta[i][1]==n]
  print(n,"Greedy+ILS[B] %.1f | GNN(det)+ILS[B] %.1f | GNN+ILS[5s+samp] (run L) %.1f max %.1f"%(st.median(TE[i]["Greedy+ILS"] for i in J),st.median(TE[i]["GNN-RL+ILS"] for i in J),st.median(TL[i]["GNN-RL+ILS"] for i in J),max(TL[i]["GNN-RL+ILS"] for i in J)))
print("\n== mean |D| for appendix (family, n): Greedy+ILS[B], GNN(det)+ILS[B]")
for fa in ["er","ba","ws","rgg","plc","grid","tri","hex"]:
  for n in (10000,20000,50000):
    J=[i for i in I if meta[i][0]==fa and meta[i][1]==n]
    print(fa,meta[J[0]][2],f"{st.mean(RE[i]['Greedy+ILS'] for i in J):.1f}",f"{st.mean(RE[i]['GNN-RL+ILS'] for i in J):.1f}")
