from game import *
risk=readrisk()
res=[]
for law in laws:
    g=Menu(risk,3,law,.001)
    lhs,rhs=g.id['4-82-277-0'],g.id['2-86-181-0']
    change=g.F[rhs]-g.F[lhs]
    critical=240/change
    for scale in [1,1.001,1.0011,1.002]:
        z=g.solve((1,1,1,scale,1,1,1))
        res.append(dict(boundary='F',law=law,analytical=critical,value=scale,pair_hours_saved=240-change*scale,
            strict=z['ODQ_strict'],best=z['best'],selection=z.get('ODQ_improved','')))
g=Menu(risk,4,'quadratic',1e-5)
limit=g.base[g.id['4-14-69-1'],1]/(g.base[g.id['2-22-37-1'],0]/6000)
for value in (limit-.001,limit+.001):
    z=g.solve((1,value/1200,1,1,1,1,1))
    res.append(dict(boundary='O',law='quadratic',analytical=limit,value=value,
                    best=z['best'],selection=z.get('ODQ_accepted','')))
pd.DataFrame(res).to_csv(OUT/'boundaries.csv',index=False)
