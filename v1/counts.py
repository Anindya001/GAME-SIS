"""Summarise the incumbent and minimum-gain tables and the examples in section 7.2."""
from checks import *
def stats(d):
 return dict(strict=int((d.before>0).sum()),**{k:int(d[k].sum()) for k in ['unstable','lost','changed','vote']})
if __name__=='__main__':
 a=read('review_starts');b=read('review_grid')
 print('Reference incumbents, strict moves and destinations')
 print(read('switch_counts').to_string(index=False))
 print('Incumbents',stats(a))
 for order,q in b.groupby('order'):print(order,stats(q))
 print('Gain thresholds by law and for matched pairs (denominator 2187)')
 c=read('paired_margins').query('target == .001 and minimum_gain in [1e-12,.001,.005,.01]')
 print(c.to_string(index=False))
 print((c[['any_quadratic','any_exponential','same_selected_clears_margin']]/2187).round(4))
 print('Worked reference comparison')
 print(read('worked_switch').to_string(index=False))
 print('Grid example and tolerance comparisons')
 x=json.loads((folder/'A1.json').read_text())
 print({k:v for k,v in x.items() if k!='cases'})
 print(Counter(tuple((t['player'],t['to'],round(t['regret'],8)) for t in y['actions'] if t['regret']>.005+tol) for y in x['cases']))
 print(next(y for y in x['cases'] if y['parameters']==[.75,.75,1,.8,.8,1,1.2]))
 g=Menu(readrisk(),3,'exponential',.001)
 w,ok=g.model((.75,.75,1,.8,.8,1,1.2))
 i=np.flatnonzero(ok);j=g.id['4-82-277-1'];c=i[(w[j]-w[i]).min(1)>tol]
 print(len(c),'improving proposals')
 for key in ('4-82-277-1','4-48-181-0','2-86-181-1','4-78-181-0','4-48-181-1'):
  u=g.id[key];print(key,w[u],w[u].max())
 print('Development-first blockers',json.loads((folder/'A3.json').read_text())['blocked'])
 print('Complete check records in',folder.name)
