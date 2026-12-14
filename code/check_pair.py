"""Paired strict exact match. Each row is one question. No inference required."""
from pathlib import Path
import csv,math
import numpy as np
root=Path(__file__).resolve().parents[1]
a=np.genfromtxt(root/'data/paired256.csv',delimiter=',',skip_header=1,dtype=int)
assert a.shape==(256,3) and np.isin(a,[0,1]).all()
assert a.sum(0).tolist()==[64,60,79]
def comparison(name,rows):
    d=rows[:,2]-rows[:,1]
    w,l=int((d>0).sum()),int((d<0).sum())
    rng=np.random.default_rng(20261214)
    sample=rng.integers(len(d),size=(10000,len(d)))
    lo,hi=np.quantile(d[sample].mean(1)*100,[.025,.975])
    p=min(1,2*sum(math.comb(w+l,k) for k in range(min(w,l)+1))/2**(w+l))
    return [name,len(rows),*rows[:,1:].sum(0),w,l,len(rows)-w-l,d.mean()*100,lo,hi,p]
results=[comparison('all',a),comparison('other192',a[a[:,0]==0]),comparison('core64',a[a[:,0]==1])]
with open(root/'data/paired_summary.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['panel','n','R1','C1','C1_only','R1_only','ties','delta_pp','lo_pp','hi_pp','raw_exact_p'])
    w.writerows(results)
for row in results: print(*row)
