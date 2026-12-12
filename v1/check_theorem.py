from game import *
import heapq
p=readrisk()
for case,law in product((3,4),laws):
 g=Menu(p,case,law,.01)
 e,ok=g.model()
 ix=np.flatnonzero(ok)
 entry=g.pfd
 end=np.full(len(e),np.inf)
 for j in range(3):
  # Compute the first feasible profitable deviation via a separate sort in each fibre.
  k=g.groups[j]
  for f in np.split(ix[np.argsort(k[ix])],np.cumsum(np.unique(k[ix],return_counts=True)[1])[:-1]):
   if len(f)==1:continue
   fs=f[np.argsort(e[f,j])]
   v=e[fs,j]
   inds=np.searchsorted(v,v-tol,side='left')
   end[fs]=np.minimum(end[fs],np.r_[np.inf,np.minimum.accumulate(entry[fs])][inds])
 pool=ix[entry[ix]<end[ix]]
 E=pd.read_csv(OUT/f'events_{case}_{law}.csv',float_precision='round_trip')
 t=E.ceiling.to_numpy()
 counts=np.searchsorted(np.sort(entry[pool]),t,side='right')-np.searchsorted(np.sort(end[pool]),t,side='right')
 assert np.array_equal(E.n_eq,counts)
 H=[]; ind=0;ans=[]
 order=pool[np.argsort(entry[pool])]
 for b in t:
  while ind<len(order) and entry[order[ind]]<=b:
   i=order[ind];heapq.heappush(H,(max(e[i]),sum(e[i]),i));ind+=1
  while H and end[H[0][2]]<=b:heapq.heappop(H)
  ans.append(code(g.X[H[0][2]]) if H else '')
 assert list(E.best.fillna(''))==ans
 print(case,law,len(ix),len(pool),len(t)-1, 'interval audit OK')
