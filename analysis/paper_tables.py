import os as _os
RES=_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),"..","results")
import csv,collections,math,random,statistics as st,re,ast,sys
raw=sys.argv[1] if len(sys.argv)>1 else _os.path.join(RES,"main_seed0","results_raw.csv")
log2=sys.argv[2] if len(sys.argv)>2 else _os.path.join(RES,"main_seed0_equaltime_ils15","run.log")
R=collections.defaultdict(dict);T=collections.defaultdict(dict);S={};meta={};order=[]
for r in csv.DictReader(open(raw)):
  i=r["instance"]
  if i not in meta: order.append(i)
  R[i][r["method"]]=float(r["size"]) if r["size"] else None;T[i][r["method"]]=float(r["seconds"]) if r["seconds"] else None
  S[(i,r["method"])]=r["status"];meta[i]=(r["family"],int(r["n_target"]),int(r["n"]),int(r["m"]))
# run2 by order
L=[]
for line in open(log2):
  m=re.search(r"\[\s*(\d+)/120\]\s+(\w+)\s+n=(\d+)\s+m=(\d+)\s+\(\s*([\d.]+)s\)\s+(\{.*\})",line)
  if m: L.append((m[2],int(m[3]),int(m[4]),ast.literal_eval(m[6])))
# match run1 order: run1 log order equals family loop; map by (family,n,m, greedy) in sequence
fams=["er","ba","ws","rgg","plc","grid","tri","hex"];sizes=[200,500,1000,2000,5000]
seq=[]
for f in fams:
  for n in sizes:
    for s in range(3):
      nm=[i for i in order if meta[i][0]==f and meta[i][1]==n and i.endswith(f"_s{s*1000+n}")]
      assert len(nm)==1,(f,n,s,nm);seq.append(nm[0])
for i,l in zip(seq,L):
  assert meta[i][0]==l[0] and meta[i][2]==l[1] and meta[i][3]==l[2] and R[i]["Greedy"]==l[3]["Greedy"]
  R[i]["Greedy+ILS15"]=l[3]["Greedy+ILS"];R[i]["GNN-RL+ILS15"]=l[3]["GNN-RL+ILS"]
I=seq
M=["LP-LB","Exact-ILP","Greedy","Greedy+ILS","Greedy+ILS15","GNN-RL","GNN-RL (sampled)","GNN-RL+ILS","GNN-RL+ILS15"]
print("=== full table mean |D| family x size")
for f in fams:
  for n in sizes:
    J=[i for i in I if meta[i][0]==f and meta[i][1]==n]
    na=sorted({meta[i][2] for i in J})
    def mv(m):
      v=[R[i].get(m) for i in J if R[i].get(m) is not None]
      if m=="Exact-ILP": v=[R[i][m] for i in J if R[i].get(m) is not None]
      return "--" if not v else f"{st.mean(v):.1f}"
    ex=[S.get((i,"Exact-ILP")) for i in J if (i,"Exact-ILP") in S]
    print(f,n,na,[mv(m) for m in M],ex)
def boot(x,B=10000,seed=1):
  rnd=random.Random(seed);n=len(x);ms=sorted(st.mean(rnd.choices(x,k=n)) for _ in range(B));return ms[int(.025*B)],ms[int(.975*B)]
print("=== ratio to Greedy by size (mean) + by family")
for key,J in [(f"n={n}",[i for i in I if meta[i][1]==n]) for n in sizes]+[(f,[i for i in I if meta[i][0]==f]) for f in fams]+[("all",I)]:
  print(key,[f"{m}:{st.mean(R[i][m]/R[i]['Greedy'] for i in J):.4f}" for m in ["LP-LB","Greedy+ILS","Greedy+ILS15","GNN-RL","GNN-RL (sampled)","GNN-RL+ILS","GNN-RL+ILS15"]])
print("=== bootstrap CIs (mean ratio)")
for a,b in [("GNN-RL","Greedy"),("GNN-RL (sampled)","Greedy"),("GNN-RL+ILS","Greedy+ILS"),("GNN-RL+ILS","Greedy+ILS15"),("GNN-RL+ILS15","Greedy+ILS15")]:
  x=[R[i][a]/R[i][b] for i in I];d=[R[i][a]-R[i][b] for i in I]
  print(a,"/",b,f"mean {st.mean(x):.4f} CI {boot(x)} median {st.median(x):.4f} sd {st.stdev(x):.4f} | diff mean {st.mean(d):.2f} CI {boot(d)} median {st.median(d)}")
print("=== random families only (independent instances, 75)")
Jr=[i for i in I if meta[i][0] in("er","ba","ws","rgg","plc")]
for a,b in [("GNN-RL","Greedy"),("GNN-RL+ILS","Greedy+ILS"),("GNN-RL+ILS","Greedy+ILS15")]:
  d=[R[i][a]-R[i][b] for i in Jr];print(a,b,sum(v<0 for v in d),sum(v==0 for v in d),sum(v>0 for v in d))
print("=== lattices deduplicated: are 3 seeds identical graphs?")
for f in ["grid","tri","hex"]:
  for n in sizes:
    J=[i for i in I if meta[i][0]==f and meta[i][1]==n];print(f,n,{(meta[i][2],meta[i][3]) for i in J},[R[i]["Greedy"] for i in J])
print("=== LP gap (%) by size: (method-LB)/LB")
for n in sizes:
  J=[i for i in I if meta[i][1]==n]
  print(n,[f"{m}:{st.mean((R[i][m]-R[i]['LP-LB'])/R[i]['LP-LB']*100 for i in J):.2f}" for m in ["Greedy","Greedy+ILS","Greedy+ILS15","GNN-RL","GNN-RL (sampled)","GNN-RL+ILS","GNN-RL+ILS15"]])
print("=== std of size diff across sizes; median times")
for n in sizes:
  J=[i for i in I if meta[i][1]==n]
  print(n,[f"{m}:{st.median(T[i][m] for i in J):.3f}" for m in ["Greedy","Greedy+ILS","GNN-RL","GNN-RL (sampled)","GNN-RL+ILS","LP-LB"]], "exact", [round(T[i]["Exact-ILP"],2) for i in J if T[i].get("Exact-ILP") is not None][:12])
print("max GNN+ILS time", max(T[i]["GNN-RL+ILS"] for i in I))
print("exact per inst:",[(i,R[i]['Exact-ILP'],S[(i,'Exact-ILP')],round(T[i]['Exact-ILP'],1)) for i in I if R[i].get('Exact-ILP')])
def ncdf(z): return 0.5*(1+math.erf(z/math.sqrt(2)))
def wil(d):
  d=[x for x in d if x];n=len(d)
  if n==0: return 1.0
  a=sorted((abs(x),k) for k,x in enumerate(d));r=[0]*n;i=0;tie=0
  while i<n:
    j=i
    while j+1<n and a[j+1][0]==a[i][0]: j+=1
    for k in range(i,j+1): r[a[k][1]]=(i+j)/2+1
    t=j-i+1;tie+=t**3-t;i=j+1
  wp=sum(x for x,y in zip(r,d) if y>0);mu=n*(n+1)/4;sd=math.sqrt(n*(n+1)*(2*n+1)/24-tie/48)
  return 2*(1-ncdf(abs((wp-mu)/sd)))
print("=== independent units: 75 random + 15 lattice graphs (seed-averaged)")
units=[]
for i in Jr: units.append({m:R[i][m] for m in R[i] if R[i][m] is not None})
for f in ["grid","tri","hex"]:
  for n in sizes:
    J=[i for i in I if meta[i][0]==f and meta[i][1]==n]
    units.append({m:st.mean(R[i][m] for i in J) for m in ["Greedy","Greedy+ILS","Greedy+ILS15","GNN-RL","GNN-RL (sampled)","GNN-RL+ILS","GNN-RL+ILS15"]})
for a,b in [("GNN-RL","Greedy"),("GNN-RL (sampled)","Greedy"),("GNN-RL+ILS","Greedy+ILS"),("GNN-RL+ILS","Greedy+ILS15"),("GNN-RL","Greedy+ILS")]:
  for lab,U in [("90 units",units),("75 random",units[:75])]:
    d=[u[a]-u[b] for u in U];x=[u[a]/u[b] for u in U]
    print(f"{lab:9s} {a} vs {b}: W/T/L {sum(v<0 for v in d)}/{sum(v==0 for v in d)}/{sum(v>0 for v in d)} ratio {st.mean(x):.4f} CI {tuple(round(c,4) for c in boot(x))} p {wil(d):.2e}")
print("=== equal-time by size, 90 units")
# size per unit
us=[meta[i][1] for i in Jr]+[n for f in ["grid","tri","hex"] for n in sizes]
for n in sizes:
  U=[u for u,s in zip(units,us) if s==n];d=[u["GNN-RL+ILS"]-u["Greedy+ILS15"] for u in U]
  print(n,len(U),sum(v<0 for v in d),sum(v==0 for v in d),sum(v>0 for v in d),f"p {wil(d):.3f}")
print("=== exact incl ILS15")
E=[i for i in I if R[i].get("Exact-ILP") and S[(i,"Exact-ILP")]=="OPTIMAL"]
for m in ["Greedy","Greedy+ILS","Greedy+ILS15","GNN-RL","GNN-RL (sampled)","GNN-RL+ILS","GNN-RL+ILS15","LP-LB"]:
  print(m,sum(R[i][m]==R[i]["Exact-ILP"] for i in E),len(E),f"{st.mean((R[i][m]-R[i]['Exact-ILP'])/R[i]['Exact-ILP']*100 for i in E):.2f}", "max", f"{max((R[i][m]-R[i]['Exact-ILP'])/R[i]['Exact-ILP']*100 for i in E):.2f}")
print("exact times by family",[(f,round(st.mean(T[i]['Exact-ILP'] for i in E if meta[i][0]==f),2)) for f in fams])
for i in I:
  if R[i].get("Exact-ILP") and S[(i,"Exact-ILP")]!="OPTIMAL": print("feas",i,[R[i][m] for m in ["LP-LB","Exact-ILP","Greedy+ILS","GNN-RL+ILS","Greedy+ILS15","GNN-RL+ILS15"]])
