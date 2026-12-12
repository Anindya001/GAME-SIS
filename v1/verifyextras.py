from game import *
risk=readrisk()
for law in laws:
 h=Menu(risk,3,law,.001)
 r,ix,eq,e=h.solve(details=True)
 last=first_min(ix,h.groups[2],e[:,2])
 b=first_min(last,h.parents[1],e[:,0])
 b=first_min(b,h.a,e[:,1])
 for i in b:
    a,d,o,q=h.X[i]
    if a in [2,4]: print(law,a,d,o,q,D[d],O[o],e[i],h.base[i],i in eq)
 m=Menu(risk,3,law,.0001)
 r,ix,eq,e=m.solve(details=True)
 print(law,min((max(e[i]),code(m.X[i])) for i in eq if m.a[i]==4),r['peak'],m.solve((.75,1,1,1,1,1,1))['vote'])
 print('pfd',[(i,risk[2,86,i],M['hours_'+law][2,86,i,0,1]/1200) for i in (181,277,229)])
print('keys',np.isfinite(risk).sum()//2)
