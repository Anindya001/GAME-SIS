"""Draw supporting figures from the stored profile and game outputs."""
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import numpy as np

from visual_summary import (GREY, INK, NAVY, OCHRE, PALE, RED, TEAL, TARGETS, TARGET_LABELS,
                            arrow, box, build_lookup, canvas, label, lookup_figure, read, save)

NAMES = ["Least cost", "Final check", "Binding cap"]
COLORS = [NAVY, RED, TEAL]


def framing(data):
    base, late, early = [data.loc[name] for name in NAMES]
    fig, ax = canvas(8.4, 2.38)
    vertices = [(0.5, 0.80), (0.195, 0.225), (0.805, 0.225)]
    ax.add_patch(Polygon(vertices, ec="#8ba6b4", fc="#f3f7f8", lw=1.4))
    for pos, title, text, color in zip(
        vertices, ["Design selects hardware", "Operations selects tests", "Qualification selects workflow"],
        ["Base rate, diagnostics, design hours", "Surveillance, proof tests, repair",
         "Manual or automation-assisted evidence"], [NAVY, TEAL, OCHRE],
    ):
        box(ax, *pos, 0.36, 0.27, title, text, color)
    label(ax, 0.5, .438, "Owner sets vote and checks budget", fontsize=12, weight="bold")
    label(ax, 0.5, .36, "Shared PFD and resource limits", fontsize=11)
    label(ax, .11, .63, "Hardware constrains\nthe feasible test interval", ha="left", fontsize=11, color=NAVY)
    label(ax, .89, .63, "Hardware and tests set\nthe evidence workload", ha="right", fontsize=11, color=OCHRE)
    label(ax, .5, .038, f"Worked 2oo3 case   ·   Partial interval {base.partial_months:g} → "
          f"{late.partial_months:g} months   ·   Operations utilisation {100*base.operations_burden:.1f}% → "
          f"{100*late.operations_burden:.1f}%", fontsize=10.8)
    save(fig, "decision_triangle")

    fig, ax = plt.subplots(figsize=(8.4,2.55),layout="constrained")
    x=np.arange(5)
    for i,(name,color) in enumerate(zip(NAMES,COLORS)):
        row=data.loc[name]
        values=100*np.array([row.design_burden,row.operations_burden,row.qualification_burden,
                             row.cost/row.budget_ceiling,row.pfd/row.pfd_limit])
        ax.bar(x+.23*(i-1),values,.21,color=color,label=name,zorder=3)
        j=3
        label(ax,x[j]+.23*(i-1),values[j]+4.0,f"{values[j]:.1f}",fontsize=9.6,color=color)
    ax.axhline(100,color=GREY,lw=1,ls="--")
    ax.set(xticks=x,xticklabels=["Design","Operations","Qualification","Project budget","Screened PFD"],
           ylabel="Share of applicable limit (%)",ylim=(0,120),xlim=(-.53,4.53))
    ax.grid(axis="y",alpha=.18,zorder=0)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.0),ncol=3,frameon=False,fontsize=10)
    save(fig,"decision_utilisation")


def calendar(data):
    fig, ax = plt.subplots(figsize=(8.4,1.95))
    fig.subplots_adjust(left=.15,right=.98,bottom=.24,top=.83)
    for i,name in enumerate(NAMES):
        row = data.loc[name]
        y = 2-i
        full = np.arange(row.full_years*12,24.01,row.full_years*12).astype(int)
        partial = np.setdiff1d(np.arange(row.partial_months,24.01,row.partial_months).astype(int),full)
        ax.hlines(y,0,24,color="#aebec8",lw=1)
        ax.scatter(partial,np.full(len(partial),y),marker="o",s=53,fc="white",ec=NAVY,lw=1.6,
                   zorder=4,label="Partial only" if i==0 else None)
        ax.scatter(full,np.full(len(full),y),marker="D",s=55,color=TEAL,zorder=4,
                   label="Full test" if i==0 else None)
        label(ax,25.6,y,f"{len(partial)} partial + {len(full)} full",ha="left",fontsize=11,
              color=COLORS[i],weight="bold")
    ax.set(yticks=[2,1,0],yticklabels=NAMES,xlim=(-.3,35.5),ylim=(-.5,2.4),
           xticks=np.arange(0,25,3),xlabel="Calendar month")
    ax.tick_params(axis="y",length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper left",bbox_to_anchor=(0,1.31),ncol=2,frameon=False,fontsize=10.5)
    save(fig,"test_calendar")


def methods():
    fig, ax = canvas(8.4,1.69)
    box(ax,.143,.52,.25,.43,"Engineering screen","Keep admissible profiles\nCompute least cost $W_0$")
    for y,name,first,last,detail,c in [
        (.78,"Final check","Induce departmental reply","Owner decision","Compare reply with cap",RED),
        (.27,"Binding cap","Remove unaffordable profiles","Backward induction","Induce reply on reduced tree",TEAL),
    ]:
        arrow(ax,(.272,.52),(.377,y),c)
        box(ax,.517,y,.27,.34,name,first,c)
        arrow(ax,(.656,y),(.707,y),c)
        box(ax,.848,y,.269,.34,last,detail,c)
    save(fig,"solution_path")

    fig, ax = canvas(8.4,2.06)
    root = (.083,.50)
    node_y = [.74,.27]
    for i,y in enumerate(node_y):
        arrow(ax,(.151,.50),(.225,y),[RED,TEAL][i],1.6)
        box(ax,.313,y,.166,.27,"Operations",rf"Given $d_{'LH'[i]}$")
    box(ax,*root,.13,.32,"Design","Select hardware")
    for i,(test,cost,outcome,c) in enumerate([
        (r"Short $o_S$","11 CU","Owner rejects at final check",RED),
        (r"Long $o_L$","—","PFD gate removes this leaf",GREY),
        (r"Short $o_S$","14 CU","Higher operations cost and over cap",GREY),
        (r"Long $o_L$","9 CU","Only leaf within binding cap of 9.9 CU",TEAL),
    ]):
        y=[.85,.63,.38,.16][i]
        arrow(ax,(.4,node_y[i//2]),(.526,y),c)
        label(ax,.538,y,test,ha="left",fontsize=11)
        label(ax,.68,y,cost,fontsize=11,color=c,weight="bold")
        label(ax,.733,y,outcome,ha="left",fontsize=10.4,color=c)
    save(fig,"worked_game")


def thresholds(lookup):
    fig,(a,b)=plt.subplots(1,2,figsize=(8.4,2.27),layout="constrained")
    counts=lookup.groupby("target").profiles_admitted.first().reindex(TARGETS)
    costs=lookup[lookup.policy.eq("Final check")].set_index("target").reindex(TARGETS)
    x=np.arange(5)
    a.bar(x[:4],counts.iloc[:4],width=.58,color=NAVY)
    a.set(yscale="log",ylim=(75,145000),ylabel="Admissible profiles",title="(a) The physical menu contracts")
    for i,count in enumerate(counts):
        label(a,i,count*1.37 if count else 133,f"{count:,}",fontsize=10.7)
    b.bar(x[:4],costs.premium_pct.iloc[:4],width=.58,color=[NAVY,RED,NAVY,NAVY])
    b.axhline(10,ls="--",lw=1,color=GREY)
    label(b,3.95,11.05,"10% allowance",fontsize=9.4,color=GREY)
    for i,value in enumerate(costs.premium_pct.iloc[:4]):
        label(b,i,value-1 if i==2 else value+.9,f"{value:.2f}%",fontsize=10.4,
              color="white" if i==2 else RED if i==1 else NAVY)
    label(b,4,2.5,"No\nprofile",fontsize=9.7,color=GREY)
    b.set(ylim=(0,20.5),ylabel="Minimum sequential premium (%)",title="(b) Budget stress peaks at a looser target")
    for ax in (a,b):
        ax.set(xticks=x,xticklabels=TARGET_LABELS,xlabel="Allocated PFD target",xlim=(-.55,4.55))
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.22)
    save(fig,"threshold")


def commitments():
    d=read("decisions")
    d=d[d.target.eq(.001)&d.architecture.eq("2oo3")].set_index("kind")
    delta=(d.loc["sequential",["D_cost","OM_cost","Q_cost"]]-d.loc["cheapest_global",["D_cost","OM_cost","Q_cost"]]).astype(float)/1000
    t=read("threshold")
    t=t[t.target.eq(.001)&t.architecture.eq("2oo3")].iloc[0]
    h,o=t.design_gap/1000,t.maintenance_gap/1000
    fig,(a,b)=plt.subplots(1,2,figsize=(8.4,2.22),layout="constrained")
    y=[2,1,0]
    a.axvline(0,color=GREY,lw=.9)
    a.barh(y,delta,height=.44,color=[TEAL,RED,OCHRE])
    for yy,val in zip(y,delta):
        label(a,val+.12 if val>=0 else val-.12,yy,f"{val:+.2f}",fontsize=11,ha="left" if val>=0 else "right")
    a.set(yticks=y,yticklabels=["Design","Operations","Qualification"],xlim=(-2.35,6.9),
          ylim=(-.55,2.55),xlabel="Change from least cost (kCU/year)",title="(a) Who pays the extra cost?")
    averaged=read("shapley").set_index("target").loc[.001]
    for yy,first,second in [(1,h,o),(0,averaged.design/1000,averaged.operations/1000)]:
        b.barh(yy,first,height=.39,color=NAVY,label="Design" if yy==1 else None)
        b.barh(yy,second,left=first,height=.39,color=OCHRE,hatch="//",edgecolor=INK,linewidth=.2,
               label="Operations" if yy==1 else None)
        label(b,first/2,yy,f"{first:.2f}",color="white",weight="bold",fontsize=11)
        if yy==0:
            label(b,first+second/2,yy,f"{second:.2f}",color="white",weight="bold",fontsize=11)
        else:
            b.annotate(f"{second:.2f}",(first+second/2,1.16),(5.23,1.45),
                       ha="right",fontsize=10,arrowprops={"arrowstyle":"-","color":GREY})
    b.set(yticks=[1,0],yticklabels=["Design first","Order average"],xlim=(0,5.65),ylim=(-.48,1.59),
          xlabel="Allocated premium (kCU/year)",title="(b) Attribution depends on commitment order")
    b.legend(loc="lower center",bbox_to_anchor=(.5,-.45),ncol=2,frameon=False,fontsize=9.5)
    for ax in (a,b):
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y",length=0)
    save(fig,"commitments")


def order_comparison():
    d=read("orders")
    d["earlier"]=d.order.map(lambda order: next(player for player in order if player!="Q"))
    groups=d.groupby(["target","earlier"]).premium
    assert np.allclose(groups.min(),groups.max())
    p=groups.first().unstack().reindex(TARGETS[:4])*100
    fig,ax=plt.subplots(figsize=(8.4,2.26))
    fig.subplots_adjust(left=.105,right=.98,bottom=.24,top=.80)
    ax.axvspan(10,18.7,color="#fbefed")
    ax.axvline(10,color=GREY,lw=1,ls="--")
    for i,(_,row) in enumerate(p.iterrows()):
        y=3-i
        ax.plot([row.D,row.O],[y+.10,y-.10],color="#9dabb5",lw=1.6)
        for val,dy,m,c,n in [(row.D,.10,"s",NAVY,"Design before operations"),
                              (row.O,-.10,"o",TEAL,"Operations before design")]:
            ax.scatter(val,y+dy,marker=m,s=47,color=c,label=n if i==0 else None,zorder=3)
            label(ax,val+.34,y+( .19 if dy>0 else -.24),f"{val:.2f}%",ha="left",fontsize=10,
                  color=RED if val>10 else c,weight="bold" if val>10 else "normal")
    label(ax,12,3.15,"Above final allowance",ha="left",color=RED,fontsize=10.3)
    ax.set(yticks=[3,2,1,0],yticklabels=TARGET_LABELS[:4],xlim=(-.3,18.7),ylim=(-.5,3.55),
           xlabel="Minimum premium over least cost (%)",ylabel="PFD target")
    ax.tick_params(axis="y",length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper left",bbox_to_anchor=(0,1.30),ncol=2,frameon=False,fontsize=10.5)
    save(fig,"order_comparison")


def budget_response():
    d=read("exact_budget")
    d.loc[len(d)]=d.iloc[-1]
    d.loc[d.index[-1],"allowance_pct"]=22.
    fig,(a,b)=plt.subplots(2,1,figsize=(8.4,2.58),sharex=True,
                           gridspec_kw={"height_ratios":[2.4,1],"hspace":.11})
    fig.subplots_adjust(left=.11,right=.98,top=.81,bottom=.18)
    a.step(d.allowance_pct,d.peak_pct,where="post",color=NAVY,lw=1.9,label="Binding cap")
    a.step(d.allowance_pct,d.central_pct,where="post",color=TEAL,lw=1.4,ls="--",label="Central minimax")
    b.step(d.allowance_pct,d.partial_months,where="post",color=OCHRE,lw=1.8)
    for ax in (a,b):
        ax.axvline(10,color=GREY,lw=1,ls=":")
        ax.axvline(6.719006830142882,color="#b69672",lw=1,ls=":")
        ax.grid(axis="y",alpha=.18)
    idx=d.index[d.partial_months.eq(6)].min()
    first=d.loc[idx]
    before=d.loc[idx-1]
    a.scatter(first.allowance_pct,first.peak_pct,color=NAVY,s=26,zorder=5)
    a.annotate(f"First switch to six months\nPeak burden rises by {first.peak_pct-before.peak_pct:.2f} pp",
               (first.allowance_pct,first.peak_pct),(.9,45.43),fontsize=10,
               arrowprops={"arrowstyle":"->","color":GREY})
    label(a,10.18,46.02,"10% reference",ha="left",color=GREY,fontsize=10)
    a.set(ylabel="Peak utilisation (%)",ylim=(43.3,46.55),xlim=(0,22))
    a.legend(loc="upper left",bbox_to_anchor=(0,1.33),frameon=False,ncol=2,fontsize=10)
    b.set(yticks=[3,6,12],ylim=(1.4,13.8),ylabel="Partial\ntest (mo)",
          xlabel="Binding owner allowance above least cost (%)")
    b.tick_params(axis="y",labelsize=9)
    save(fig,"budget")


def physical():
    c=read("worked_case_ctmc").groupby(["policy","variant"])[["screen","coupled"]].max()
    fig,(a,b)=plt.subplots(1,2,figsize=(8.4,2.50),layout="constrained",gridspec_kw={"width_ratios":[1.12,1]})
    for i,policy in enumerate(["cheapest_global","sequential","binding_cap"]):
        y=2-i
        h=c.loc[policy,"homogeneous"]
        p=c.loc[policy,"partial_common_shocks"]
        vals=np.array([h.screen,h.coupled,p.coupled])*100/9e-4
        a.plot([min(vals),max(vals)],[y,y],color="#9daeb9",lw=1)
        for val,m,col,method in zip(vals,["x","s","o"],[GREY,NAVY,OCHRE],
                                    ["Screen","All-leg shocks","Pair + all-leg shocks"]):
            a.scatter(val,y,marker=m,s=33,color=col,label=method if i==0 else None,zorder=4)
        if i==0:
            a.annotate(f"{100-vals[2]:.2f}% margin",(vals[2],y),(89.5,2.41),fontsize=9.8,color=RED,
                       arrowprops={"arrowstyle":"-","color":RED})
    a.axvline(100,color=RED,lw=1,ls="--")
    a.set(yticks=[2,1,0],yticklabels=NAMES,xlim=(70,101.6),ylim=(-.42,2.66),
          xlabel="Worst PFD as a share of ceiling (%)",title=r"(a) Model choice at $10^{-3}$")
    a.legend(loc="upper center",bbox_to_anchor=(.52,-.26),ncol=2,frameon=False,fontsize=8.7)
    d=read("screening_sobol_winners")
    count=d.groupby("target").winner.agg(total="size",passed=lambda s: s.ne("none").sum()).reindex(TARGETS[:4])
    failed=count.total-count.passed
    y=np.arange(3,-1,-1)
    b.barh(y,count.passed,height=.49,color=TEAL,label="A retained candidate passes")
    b.barh(y,failed,left=count.passed,height=.49,color="#d9e1e6",label="No retained candidate passes")
    for yy,yes,no in zip(y,count.passed,failed):
        label(b,yes/2,yy,str(yes),color="white",fontsize=10.6,weight="bold")
        if no:
            label(b,yes+no/2,yy,str(no),fontsize=10.6)
    b.set(yticks=y,yticklabels=TARGET_LABELS[:4],xticks=[0,8,16,24,32],xlim=(0,32),
          ylim=(-.5,3.5),title="(b) Local parameter variation",xlabel="Draws per target")
    b.legend(loc="upper center",bbox_to_anchor=(.5,-.26),frameon=False,fontsize=8.8)
    for ax in (a,b):
        ax.tick_params(axis="y",length=0)
        ax.spines["left"].set_visible(False)
    save(fig,"checks")


def economic_distribution():
    data=read("joint_cost")
    values=np.sort(data.premium_pct.dropna().to_numpy())
    cumulative=np.arange(1,len(values)+1)/len(values)
    fig,ax=plt.subplots(figsize=(8.4,2.06),layout="constrained")
    ax.step(np.r_[0,values,40],np.r_[0,cumulative,1]*100,where="post",color=NAVY,lw=2)
    ax.axvline(10,color=RED,lw=1,ls="--")
    percent=100*(values<=10).mean()
    ax.scatter(10,percent,color=RED,s=29,zorder=4)
    ax.annotate(f"{(values<=10).sum()} of {len(values)} feasible draws fit 10%",(10,percent),(12,20),
                fontsize=10.6,color=RED,arrowprops={"arrowstyle":"-","color":RED})
    ax.set(xlim=(0,40),ylim=(0,103),xlabel="Minimum final-check premium (%)",
           ylabel="Feasible draws at or below (%)")
    ax.grid(axis="y",alpha=.2)
    save(fig,"joint_cost")


if __name__ == "__main__":
    lookup=build_lookup()
    worked=lookup[lookup.target.eq(.001)].set_index("policy")
    framing(worked)
    calendar(worked)
    methods()
    thresholds(lookup)
    commitments()
    order_comparison()
    budget_response()
    physical()
    economic_distribution()
    lookup_figure(lookup)
