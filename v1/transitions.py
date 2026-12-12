"""Event sweep in PFD. At each change update the fixed-vote equilibrium set
and both sequential fallbacks, then apply the participation constraints."""
from game import *
from collections import defaultdict
from itertools import groupby
from heapq import heappop,heappush

class Branch:
    # Replacing a child changes which terminal plan a previous player anticipates.
    def __init__(self,preference):
        self.value={}
        self.heaps=defaultdict(list)
        self.pref=preference
    def push(self,parent,child,i):
        self.value[parent,child]=i
        h=self.heaps[parent]
        heappush(h,(self.pref(i),child,i))
        while self.value[parent,h[0][1]]!=h[0][2]:heappop(h)
        return h[0][2]

def events(g):
    e,ok=g.model()
    peak=e.max(1)
    total=e.sum(1)
    X=[tuple(map(int,row)) for row in g.X]
    def rank(i):return peak[i],total[i],i
    def idx(i):return code(X[i]) if i is not None else ''
    def vote(i):return names[X[i][0]] if i is not None else ''
    seq=[]
    for j in [0,1]:
        seq.append([Branch(lambda i,j=j:(e[i,1-j],X[i][2-j])),
                    Branch(lambda i,j=j:(e[i,j],X[i][1+j])),Branch(rank)])
    refs=[None,None]
    responses=defaultdict(set)
    low=defaultdict(lambda: np.inf)
    qstar={}
    eq=set()
    winner=None
    ids=np.flatnonzero(ok)
    order=ids[np.argsort(g.pfd[ids],kind='stable')]
    yield dict(ceiling=0.,target=0.,feasible=0,n_eq=0,vote='',best='',joint='',
               DOQ='',ODQ='',DOQ_accepted='',ODQ_accepted='',DOQ_improved='',ODQ_improved='')
    count=0
    for risk,batch in groupby(order,key=lambda i:g.pfd[i]):
        for i in batch:
            count+=1
            a,d,o,q=X[i]
            if winner is None or rank(i)<rank(winner):winner=i
            qualifies=True
            for j in range(3):
                k=j,g.groups[j][i]
                cost=e[i,j]
                if cost<low[k]:
                    low[k]=cost
                    for other in tuple(responses[k]):
                        if e[other,j]>cost+tol:
                            responses[k].remove(other)
                            eq.discard(other)
                if cost<=low[k]+tol:responses[k].add(i)
                else:qualifies=False
            if qualifies:eq.add(i)
            qkey=(a,d,o)
            if qkey in qstar and (e[i,2],q)>=(e[qstar[qkey],2],X[qstar[qkey]][3]):continue
            qstar[qkey]=i
            for j,(follow,lead,owner) in enumerate(seq):
                x,y=(d,o) if j==0 else (o,d)
                w=follow.push((a,x),y,i)
                w=lead.push(a,x,w)
                refs[j]=owner.push(0,a,w)
        stable=min(eq,key=rank,default=None)
        rec=dict(ceiling=risk,target=risk/.9,feasible=count,n_eq=len(eq),
                 vote=vote(stable),best=idx(stable),joint=idx(winner),joint_peak=peak[winner],
                 peak=peak[stable] if stable is not None else None)
        for order_name,ref in zip(['DOQ','ODQ'],refs):
            rec[order_name]=idx(ref)
            rec[order_name+'_vote']=vote(ref)
            rec[order_name+'_peak']=peak[ref]
            gains=[(min(e[ref]-e[h]),h) for h in eq]
            for name,test in [('accepted',lambda v:v>=-tol),('improved',lambda v:v>tol)]:
                sel=min((h for v,h in gains if test(v)),key=rank,default=None)
                rec[order_name+'_'+name]=idx(sel)
                rec[order_name+'_'+name+'_vote']=vote(sel)
        yield rec

def calculate(pair):
    case,law,risk=pair
    g=Menu(risk,case,law,.01)
    ev=pd.DataFrame(events(g)).fillna({'vote':'','DOQ_accepted_vote':'','ODQ_accepted_vote':'','DOQ_improved_vote':'','ODQ_improved_vote':''})
    ev['case']=case
    ev['law']=law
    ev.to_csv(OUT/f'events_{case}_{law}.csv',index=False)
    intervals=[]
    checks=set()
    for var in ['vote','best','DOQ_accepted_vote','ODQ_accepted_vote','DOQ_improved_vote','ODQ_improved_vote']:
        changes=np.flatnonzero(ev[var].ne(ev[var].shift()))
        for i,end in zip(changes,[*changes[1:],len(ev)]):
            lo=max(1.e-6,ev.target[i])
            hi=ev.target[end] if end<len(ev) else .01
            if hi<=lo:continue
            intervals.append(dict(case=case,law=law,rule=var,lower_inclusive=lo,
                                  upper=hi,upper_included=end==len(ev),selection=ev[var][i] or 'none'))
            checks.update([i,max(0,i-1)])
    sampled=[]
    for p in [float(f'{v:.14g}') for v in np.logspace(-6,-2,41)]:
        row=g.solve(limit=.9*p)
        row['target']=p
        sampled.append(row)
        checks.add(np.searchsorted(ev.ceiling,.9*p,side='right')-1)
    for t in sorted(checks):
        z=g.solve(limit=ev.ceiling[t])
        for field in ['feasible','n_eq','best','joint','DOQ','ODQ','DOQ_accepted','ODQ_accepted','DOQ_improved','ODQ_improved']:
            assert z.get(field,'')==ev[field][t],(case,law,t,field,z.get(field),ev[field][t])
    print(case,law,len(ev)-1,'events',len(checks),'direct checks',flush=True)
    return intervals,sampled
if __name__=='__main__':
    import multiprocessing as mp
    risk=readrisk()
    with mp.Pool(4) as pool:
        jobs=pool.map(calculate,[(case,law,risk) for case,law in product((3,4),laws)])
    for j,title in enumerate(['intervals','sweep']):
        pd.DataFrame([r for job in jobs for r in job[j]]).to_csv(OUT/(title+'.csv'),index=False)
