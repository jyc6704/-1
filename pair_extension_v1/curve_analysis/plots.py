"""Publication figures with identical panels and scales for digit-pair comparisons."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, Normalize
import numpy as np
import pandas as pd

from paths import DS,EXP,P,PAIRS

NAMES={"mnist":"MNIST","emnist_digits":"EMNIST Digits"}
COLORS={"constant":"#777777","logarithmic":"#915FA5","reciprocal":"#D04E1B","exponential":"#007777"}


def publish(fig,out,stem):
    fig.savefig(out/(stem+".png"),dpi=170,facecolor="white")
    fig.savefig(out/(stem+".svg"),facecolor="white")
    plt.close(fig)


def make(out):
    df=pd.read_csv(out/"path_endpoints.csv",dtype={"digits":str})
    val=df[df.split=="validation"]
    axes_args={"constrained_layout":True,"squeeze":False}
    for metric,title in [("Q0_pct","Two-colour accuracy before recovery (%)"),("delta_Q1_pp","Change in two-colour accuracy by epoch 1 (pp)")]:
        fig,axes=plt.subplots(2,3,figsize=(12.5,6.6),**axes_args)
        mean=val.groupby(["digits","dataset","p","exposure"])[metric].mean()
        upper=max(1,np.ceil(abs(mean).max()))
        norm=Normalize(0,100) if metric=="Q0_pct" else TwoSlopeNorm(0,vmin=-upper,vmax=upper)
        cmap=plt.colormaps["viridis" if metric=="Q0_pct" else "RdBu_r"].with_extremes(bad="#e5e7ea")
        for iy,ds in enumerate(DS):
            for ix,pair in enumerate(PAIRS):
                ax=axes[iy,ix]
                table=np.array([[mean.get((pair,ds,p,e),np.nan) for e in EXP] for p in P])
                im=ax.imshow(table,cmap=cmap,norm=norm,aspect="auto")
                ax.set(title=f"{NAMES[ds]} · digits {pair[0]} and {pair[1]}",xticks=range(5),xticklabels=EXP,yticks=range(4),yticklabels=P)
                if ix==0: ax.set_ylabel("Exposure p")
                if iy==1: ax.set_xlabel("Exposure epochs")
                if not np.isfinite(table).any():
                    ax.text(2,1.5,"Awaiting observations",ha="center",va="center",color="#566170")
                else:
                    for i,j in zip(*np.where(np.isfinite(table))):
                        v=table[i,j]; r,g,b,_=cmap(norm(v))
                        ax.text(j,i,f"{v:.1f}",ha="center",va="center",fontsize=9,color="black" if .3*r+.59*g+.11*b>.56 else "white")
        fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.75,label=title)
        fig.suptitle(title+" · seed mean",fontsize=16)
        publish(fig,out,"heatmap_"+metric)
    grid=pd.read_csv(out/"fit_curves.csv.gz",dtype={"digits":str})
    examples=[]
    for chunk in pd.read_csv(out/"late_step_residuals.csv.gz",dtype={"digits":str},chunksize=12000):
        examples.append(chunk[(chunk.p==.99)&(chunk.exposure==4)&(chunk.seed==42)].copy())
    resid=pd.concat(examples,ignore_index=True)
    for pair in PAIRS:
        if not any(grid.digits.eq(pair)): continue
        fig,axes=plt.subplots(1,2,figsize=(11,4.1),**axes_args)
        fall,late=plt.subplots(2,2,figsize=(11,6.0),sharex="col",**axes_args)
        for i,ds in enumerate(DS):
            ax=axes[0,i]
            fixed=grid[(grid.digits==pair)&(grid.dataset==ds)&(grid.p==.99)&(grid.exposure==4)&(grid.seed==42)]
            if fixed.empty:
                ax.text(.5,.5,"Awaiting observations",transform=ax.transAxes,ha="center")
                continue
            for kind,g in fixed.groupby("model"):
                x=g.epoch.to_numpy();pred=100*g.prediction.to_numpy()
                ax.plot(x,pred,lw=1.5,label=kind,c=COLORS[kind])
            g=fixed.drop_duplicates("step")
            ax.scatter(g.epoch,100*g.Q,s=10,c="#1d2635",label="observed",zorder=4)
            ax.axvline(5,ls="--",lw=.9,color="black")
            ax.set(title=NAMES[ds],xlabel="Actual recovery epoch",ylabel="Two-colour accuracy (%)")
            if i==0: ax.legend(fontsize=8,loc="best")
            rr=resid[(resid.digits==pair)&(resid.dataset==ds)&(resid.p==.99)&(resid.exposure==4)&(resid.seed==42)]
            if rr.empty: continue
            top=late[0,i];bottom=late[1,i]
            top.plot(rr.epoch,rr.Q_pct,c="#086f75",lw=.7)
            for _,cl in rr.groupby("epoch_segment"):
                top.plot(cl.epoch,cl.trend_pct,c="#cb592a",lw=1.4)
            bottom.plot(rr.epoch,rr.residual_pp,c="#086f75",lw=.7)
            bottom.axhline(0,c="#828a90",lw=.7)
            for cent in (5,95): bottom.axhline(np.percentile(rr.residual_pp,cent),color="#cb592a",lw=1,ls="--")
            top.set(title=NAMES[ds],ylabel="Observed Q and epoch trend (%)")
            bottom.set(xlabel="Actual recovery epoch",ylabel="Residual (pp)")
        fig.suptitle(f"Digits {pair[0]} and {pair[1]} · p=.99 · exposure 4 · seed 42 · fit through epoch 5")
        fall.suptitle(f"Digits {pair[0]} and {pair[1]} · p=.99 · exposure 4 · seed 42 · epochs 10–20")
        publish(fig,out,"fitted_examples_"+pair)
        publish(fall,out,"late_detrending_examples_"+pair)
