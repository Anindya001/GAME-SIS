from game import *
pfd=readrisk()
points=[]; departures=[]
for law in laws:
    h=Menu(pfd,3,law,.001)
    b,I,G,e=h.solve(details=True)
    fb=h.id[b['ODQ']]
    for i in I[np.all(e[I]<e[fb]-tol,axis=1)]:
        changes=[]
        for j,label in enumerate('DOQ'):
            y=I[h.groups[j][I]==h.groups[j][i]]
            k=y[np.argmin(e[y,j])]
            if e[k,j]<e[i,j]-tol:
                changes.append(label)
                departures.append(dict(law=law,plan=code(h.X[i]),mover=label,best_response=code(h.X[k]),save=e[i,j]-e[k,j],new_D=e[k,0],new_O=e[k,1],new_Q=e[k,2]))
        points.append(dict(law=law,plan=code(h.X[i]),vote=names[h.a[i]],movers=''.join(changes) or 'none',D=e[i,0],O=e[i,1],Q=e[i,2],PFD=h.pfd[i]))
        assert (len(changes)==0)==(i in G)
pd.DataFrame(points).to_csv(OUT/'candidates.csv',index=False)
pd.DataFrame(departures).to_csv(OUT/'responses.csv',index=False)
a=pd.read_csv(OUT/'incumbents.csv')
counts=[]
for p,l in product((.001,.0001,.00001),laws):
    b=a[(a.p==p)&(a.law==l)]
    assert (b.within==0).all()
    counts.append(dict(p=p,law=l,n=len(b),with_strict=(b.n_strict>0).sum(),all_moves=b.n_strict.sum(),selected_2oo3=sum(b.end=='2oo3'),selected_2oo4=sum(b.end=='2oo4')))
pd.DataFrame(counts).to_csv(OUT/'switch_counts.csv',index=False)
print(pd.DataFrame(counts))
