import re,ast,sys,math,statistics as st
def parse(f):
  out=[]
  for line in open(f):
    m=re.search(r"\[\s*(\d+)/120\]\s+(\w+)\s+n=(\d+)\s+m=(\d+)\s+\(\s*([\d.]+)s\)\s+(\{.*\})",line)
    if m: out.append((int(m[1]),m[2],int(m[3]),int(m[4]),float(m[5]),ast.literal_eval(m[6])))
  return out
A=parse(sys.argv[1]);B=parse(sys.argv[2])
assert len(A)==len(B)==120
bad=[(a[0],a[1],a[2]) for a,b in zip(A,B) if a[1:4]!=b[1:4] or a[5]["Greedy"]!=b[5]["Greedy"]]
print("instances matched:",120-len(bad),"mismatch:",bad)
gnn_same=sum(a[5]["GNN-RL"]==b[5]["GNN-RL"] for a,b in zip(A,B));print("GNN-RL identical sizes across runs:",gnn_same,"/120")
def ncdf(z): return 0.5*(1+math.erf(z/math.sqrt(2)))
def wil(d):
  d=[x for x in d if x];n=len(d);a=sorted((abs(x),k) for k,x in enumerate(d));r=[0]*n;i=0;tie=0
  while i<n:
    j=i
    while j+1<n and a[j+1][0]==a[i][0]: j+=1
    for k in range(i,j+1): r[a[k][1]]=(i+j)/2+1
    t=j-i+1;tie+=t**3-t;i=j+1
  wp=sum(x for x,y in zip(r,d) if y>0);mu=n*(n+1)/4;sd=math.sqrt(n*(n+1)*(2*n+1)/24-tie/48)
  return 2*(1-ncdf(abs((wp-mu)/sd)))
def cmp(label,pairs):
  d=[x-y for x,y in pairs];w=sum(v<0 for v in d);t=sum(v==0 for v in d);l=sum(v>0 for v in d)
  rat=st.mean(x/y for x,y in pairs)
  print(f"  {label:<10} n={len(d):3d} W/T/L={w:3d}/{t:3d}/{l:3d} mean diff={st.mean(d):+7.2f} ratio={rat:.4f} p2={wil(d):.2e}")
tests={
 "GNN+ILS(5s, run1) vs Greedy+ILS(15s, run2)":lambda a,b:(a[5]["GNN-RL+ILS"],b[5]["Greedy+ILS"]),
 "GNN+ILS(15s) vs Greedy+ILS(15s), run2":lambda a,b:(b[5]["GNN-RL+ILS"],b[5]["Greedy+ILS"]),
 "Greedy+ILS 15s vs 5s":lambda a,b:(b[5]["Greedy+ILS"],a[5]["Greedy+ILS"]),
 "GNN+ILS 15s vs 5s":lambda a,b:(b[5]["GNN-RL+ILS"],a[5]["GNN-RL+ILS"]),
}
size_of=lambda a:a[2]
for name,fn in tests.items():
  print("==",name)
  P=list(zip(A,B));cmp("all",[fn(a,b) for a,b in P])
  for lo,hi,lab in[(0,300,"~200"),(300,700,"~500"),(700,1500,"~1000"),(1500,3500,"~2000"),(3500,10**9,"~5000")]:
    cmp(lab,[fn(a,b) for a,b in P if lo<=a[2]<hi])
  if name.startswith("GNN+ILS(5s"):
    for fam in["er","ba","ws","rgg","plc","grid","tri","hex"]:
      cmp(fam,[fn(a,b) for a,b in P if a[1]==fam])
    cmp("no-hex",[fn(a,b) for a,b in P if a[1]!="hex"])
