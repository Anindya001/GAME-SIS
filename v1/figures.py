"""Generate the six vector figures using the decision and uncertainty tables."""
from game import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap
ink='#12334E';sea='#00796F';gray='#516877';mist='#DEE7ED';warm='#B24722';sand='#CF8417';pale='#E1F3F0'
mpl.rcParams.update({'font.size':10.4,'font.family':'DejaVu Sans','pdf.fonttype':42,
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'axes.labelcolor':ink,'axes.edgecolor':mist,'text.color':ink,'xtick.color':ink,'ytick.color':ink,
 'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':5,'ytick.major.pad':6,
 'legend.frameon':False,'axes.axisbelow':True,'mathtext.fontset':'dejavusans'})
def read(k):return pd.read_csv(OUT/(k+'.csv'),float_precision='round_trip')
def sheet(h,t):
    f=plt.figure(figsize=(7.6,h))
    f.text(.012,1-.06/h,t,fontsize=12.6,weight='bold',va='top',color=ink)
    return f
def save(f,key):
    f.savefig(BASE/(key+'.pdf'),metadata={'CreationDate':None});plt.close(f)
def key(f,entries,y):
    f.legend(handles=[Patch(facecolor=c,label=t) for t,c in entries],ncol=len(entries),loc='center',bbox_to_anchor=(.5,y),handlelength=1.3,columnspacing=1.65,fontsize=10)
def dot(c,label,marker='o'):
    return Line2D([],[],linestyle='',marker=marker,color=c,ms=7,label=label)
def workload():
    a=read('incumbents').query('p==0.001 and law=="quadratic"')
    assert len(a)==27
    f=sheet(3.72,'Only one equilibrium reduces all three workloads')
    ax=f.add_axes([.11,.17,.864,.63])
    ax.set(xlim=(.031,.103),ylim=(.26,.517),xlabel='O&M hours / annual allowance',ylabel='Largest capacity fraction')
    ax.grid(color=mist,lw=.68)
    v=a[a.operations_first].iloc[0]
    ax.fill_between([.031,v.O],.26,v.peak,color=pale,zorder=-1)
    ax.axvline(v.O,c=warm,ls='--',lw=1);ax.axhline(v.peak,c=warm,ls='--',lw=1)
    items=[]
    for group,col,m in [('2oo3',sea,'o'),('2oo4',ink,'s'),('Other architectures','#8294A4','^')]:
        d=a[a.vote==group] if group[0]=='2' else a[~a.vote.isin(['2oo3','2oo4'])]
        items.append(dot(col,group,m))
        ax.scatter(d.O,d.peak,s=54,c=col,marker=m,edgecolor='white',lw=.65,zorder=3)
    for name,t,xy in [('best','Lowest peak',(.088,.309)),('operations_first','O&M first',(.065,.394)),('agreement','Agreement',(.040,.287))]:
        pt=a[a[name]].iloc[0]
        ax.scatter(pt.O,pt.peak,s=112,facecolor='none',edgecolor=warm,lw=1.2,zorder=4)
        ax.annotate(t,(pt.O,pt.peak),xytext=xy,ha='center',va='center',weight='bold',size=10,bbox=dict(fc='white',ec='none',pad=1.3),arrowprops=dict(arrowstyle='-',color=ink,shrinkB=6))
    f.legend(handles=items,ncol=3,loc='center',bbox_to_anchor=(.5,.867),fontsize=10)
    save(f,'workload')
def uncertainty():
    f=sheet(3.42,'Two of four calendars exceed the PFD limit in adverse scenarios')
    ax=f.add_axes([.27,.194,.623,.574])
    u=read('uncertainty_physical')
    ax.set(xlim=(0,1.2),ylim=(-.53,3.56),yticks=[3,2,1,0],yticklabels=['—   /   12   /   24','—   /   12   /   60','6   /   12   /   60','—   /     6   /   60'],xticks=np.arange(0,1.21,.2))
    ax.axvspan(1,1.2,color='#FBECE5')
    ax.grid(axis='x',color=mist,lw=.7)
    ax.axvline(1,color=warm,lw=1.25,ls='--')
    for y,(j,pts) in zip([3,2,1,0],u.groupby('action',sort=False)):
        ax.hlines(y,pts.ratio.min(),pts.ratio.max(),color='#BFCFD9',lw=1.3)
        for i,v in enumerate(['a','b']):
            b=pts[pts.variant==v]
            loc=y+(.123 if i==0 else -.123)
            for t in b.itertuples():
                ax.scatter(t.ratio,loc,marker='D' if t.scenario==0 else 'o',color=warm if t.exceeds else (sea if i==0 else ink),s=43 if t.scenario==0 else 25,lw=.5,edgecolor='white',zorder=5 if t.scenario==0 else 4)
        n=int(pts.exceeds.sum())
        ax.text(1.306,y,f'{n} / 18',va='center',ha='center',color=warm if n else sea,weight='bold',clip_on=False)
    f.text(.249,.787,'S / T / PTI (months)',ha='right',fontsize=9.8,weight='bold')
    f.text(.949,.787,'Above',ha='center',fontsize=9.8,weight='bold')
    f.legend(handles=[dot(sea,'All-leg shocks'),dot(ink,'All-leg and pair shocks'),dot(gray,'Nominal','D'),dot(warm,'Exceeds limit')],ncol=4,loc='center',bbox_to_anchor=(.5,.869),columnspacing=1.0,handletextpad=.23,fontsize=9.55)
    ax.set_xlabel(r'Scenario PFD / allowable PFD  ($9\times10^{-4}$)')
    save(f,'uncertainty')
def gain():
    f=sheet(3.08,'The saving from one fewer channel depends on diagnostic effort')
    a=f.add_axes([.117,.217,.857,.64]);xs=np.linspace(.8,1.2,201)
    a.set(xlim=(.8,1.2),ylim=(-.011,.029),xticks=[.8,.9,1,1.1,1.2],yticks=[-.01,0,.01,.02])
    a.axhspan(-.011,0,fc='#FBECE5');a.grid(color=mist,lw=.7)
    a.axhline(0,c=warm,ls='--',lw=1);a.axvline(1,c=gray,lw=1,ls=':')
    g0,g=np.log10(3.5),np.log10(7)
    q=lambda z:160*z+150*z**2
    charges=[q(g)-q(g0),q(g0)*np.expm1(3*g)/np.expm1(3*g0)-q(g0)]
    for law,inc,col in zip(laws,charges,[sea,ink]):
        a.plot(xs,.04-xs*inc/6000,color=col,lw=2.4)
        y=.04-inc/6000
        a.scatter(1,y,s=53,fc=col,ec='white',lw=.8,zorder=5)
        a.text(1.008,y+.0016,f'{law.capitalize()}   {y:.6f}',weight='bold',color=col,fontsize=9.8)
    a.text(.806,-.0077,'Development incurs extra work',color=warm,fontsize=9.6)
    a.set(xlabel=r'Development labour multiplier $f_D$   (reference = 1)',ylabel='Development saving')
    save(f,'gain')
def switches():
    f=sheet(3.58,r'Where each starting architecture leads at $p=10^{-3}$')
    a=read('incumbents')
    labels=['2oo3','2oo4','3oo4','2oo4-M','2oo3-D','2oo4-D','2oo4-M-D']
    pairs=[('Select 2oo3',sea),('Select 2oo4',ink),('No strict gain',mist)]
    for j,law in enumerate(laws):
        ax=f.add_axes([.16+j*.437,.176,.386,.62])
        b=a[(a.p==.001)&(a.law==law)].copy()
        b['end']=b.end.fillna('None')
        pos=np.arange(len(labels));left=np.zeros(len(labels))
        for end,(_,c) in zip(['2oo3','2oo4','None'],pairs):
            k=np.array([sum((b.vote==lab)&(b.end==end)) for lab in labels])
            ax.barh(pos,k,left=left,color=c,height=.795,ec='white',lw=.8)
            for y in pos:
                if k[y]:ax.text(left[y]+k[y]/2,y,str(k[y]),ha='center',va='center',color=ink if end=='None' else 'white',size=10.2,weight='bold')
            left+=k
        ax.set(yticks=pos,yticklabels=labels if not j else ['']*7,xlim=(0,6),xticks=[],ylim=(6.55,-.55))
        ax.grid(axis='y',color=mist,lw=.7)
        ax.set_title(law.capitalize()+f'  ·  {len(b)} incumbents',fontsize=10.4,weight='bold',color=ink)
    key(f,pairs,.077);save(f,'switches')
def allocation():
    f=sheet(3.85,'The equilibrium with the lowest peak can fail the consent test')
    ax=f.add_axes([.245,.253,.716,.64])
    df=read('intervals')
    c={'2oo3':sea,'2oo4':ink,'2oo4-D':sand,'none':mist}
    rows=[(s,l,r) for r in ('vote','ODQ_improved_vote') for s in [3,4] for l in laws]
    yy=[8.6,7.7,6.8,5.9,3.7,2.8,1.9,1]
    for y,(s,l,r) in zip(yy,rows):
        t=df.query('case==@s and law==@l and rule==@r')
        for z in t.itertuples():
            ax.fill_between([z.lower_inclusive,z.upper],y-.35,y+.35,color=c[z.selection],lw=0)
    ax.set(xscale='log',xlim=(1e-6,.01),ylim=(.48,10),yticks=yy,yticklabels=[str(s)+'  /  '+l.capitalize() for s,l,r in rows])
    for x in [1e-5,1e-4,.001]:ax.vlines([x,x],[.6,5.5],[4.1,9.0],color='#91A4B0',lw=.8,ls='--')
    for y,t in [(9.33,'A    Minimum peak among equilibria'),(4.45,'B    Strict agreement over the O&M-first plan')]:
        ax.text(1e-6,y,t,weight='bold',fontsize=10.4)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(labelsize=9.65)
    ax.text(.76e-6,9.33,'Screen / law',ha='right',fontsize=9.6,weight='bold')
    f.text(.6,.113,r'Subsystem PFD allocation $p$    (log scale)',ha='center',fontsize=10)
    key(f,[('2oo3',sea),('2oo4',ink),('2oo4 with diversity',sand),('No selection',mist)],.039)
    save(f,'map')
def shares():
    f=sheet(4.93,'Architecture choice and consent respond differently to workload')
    ax=f.add_axes([.253,.60,.722,.278])
    a=read('overview')
    p=a.best_2oo3.to_numpy()/2187
    y=np.array([5.7,4.7,3.35,2.35,1,0])
    ax.barh(y,p,color=sea,height=.86);ax.barh(y,1-p,left=p,color=ink,height=.86)
    for j,q in enumerate(p):
        for v,x in [(q,q/2),(1-q,(1+q)/2)]:
            if v>0:ax.text(x,y[j],f'{v:.3f}',color='white',va='center',ha='center',fontsize=9.15)
    ax.set(yticks=y,yticklabels=[t+'   '+s for t in ['$10^{-3}$','$10^{-4}$','$10^{-5}$'] for s in ['Quadratic','Exponential']],xticks=[],xlim=(0,1),ylim=(-.6,6.3))
    ax.tick_params(labelsize=9.3)
    f.text(.015,.9,'A    Minimum peak before consent',weight='bold')
    f.legend(handles=[Patch(facecolor=sea,label='2oo3'),Patch(facecolor=ink,label='2oo4')],ncol=2,loc='center',bbox_to_anchor=(.789,.906),fontsize=10)
    f.text(.015,.535,r'B    Fraction permitting a strict agreement at $p=10^{-3}$',weight='bold')
    data=read('uncertainty_effort')
    cmap=LinearSegmentedColormap.from_list('fraction',['#EDF3F6','#A6D9D2','#00695F'])
    for j,law in enumerate(laws):
        t=data[data.law==law].pivot(index='f_D',columns='f_Q',values='fraction')
        ax=f.add_axes([.153+j*.463,.137,.353,.30])
        ax.imshow(t.values,aspect='auto',vmin=0,vmax=1,cmap=cmap)
        ax.set(yticks=range(3),yticklabels=['0.8','1.0','1.2'],xticks=range(3),xticklabels=['0.8','1.0','1.2'])
        for i,k in product(range(3),range(3)):
            val=t.values[i,k]
            ax.text(k,i,f'{val:.3f}',ha='center',va='center',fontsize=10,weight='bold',color='white' if val>.77 else ink)
        for m in [.5,1.5]:
            ax.axvline(m,color='white',lw=1.4);ax.axhline(m,color='white',lw=1.4)
        ax.set_title(law.capitalize(),fontsize=10.2,weight='bold',pad=5)
    f.text(.046,.29,r'Development $f_D$',rotation=90,ha='center',va='center',fontsize=10)
    f.text(.535,.028,r'Qualification evidence multiplier $f_Q$   ·   243 settings per cell',ha='center',fontsize=10)
    save(f,'share')
if __name__=='__main__':
    for fn in [workload,uncertainty,gain,switches,allocation,shares]:fn()

