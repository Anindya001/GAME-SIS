from game import *
risk=readrisk()
for law in laws:
 g=Menu(risk,3,law,.1)
 e,ok=g.model()
 h=Menu(risk,3,law,.001)
 r,ix,eq,ee=h.solve(details=True)
 for name in ('joint','ODQ','ODQ_improved'):
    i=g.id[r[name]]; a,d,o,q=g.X[i]
    print(law,name,r[name], 'p_in',g.pfd[i]/.9)
    for j,k in enumerate(g.groups):
        k0=g.groups[j][i]
        other=np.flatnonzero(ok & (k==k0)& (e[:,j]<e[i,j]-tol))
        f=np.flatnonzero(ok&(k==k0)&(g.pfd<=.0009))
        if len(other):
            z=other[np.argmin(g.pfd[other])]
            print(' ',j,'other actions',len(f)-1,'p_out',g.pfd[z]/.9,code(g.X[z]),e[i,j]-e[z,j])
        else:print(' ',j,'other actions',len(f)-1,'p_out inf')
 good=eq[(ee[eq]<ee[h.id[r['ODQ']]]-tol).all(1)]
 for i in good:print('strict',code(h.X[i]),h.base[i],h.review[i],h.pfd[i],ee[i],h.cash[i])
 keys=eq[(ee[eq]<=ee[h.id[r['ODQ']]]+tol).all(1)]
 print('equal',len(keys))
 for i in (h.id[r['ODQ']],h.id[r['joint']],h.id[r['ODQ_improved']]):
    a,d,o,q=h.X[i]
    print(code(h.X[i]),h.cash[i],{k:M[k][a,d,o] for k in ['str','channel_R1y','restoration24','mission_lb','availability','lco','events']})
