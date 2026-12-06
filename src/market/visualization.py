"""Aggregate figures only; scatter uses ticker-date groups and stays private."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot(df, stats, root):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    for outcome in ["stock_return","adjusted_return"]:
        fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
        for ax,h in zip(axes,[1,3,5]):
            for i,m in enumerate("abcd"):
                r=next((r for r in stats if r["model"]==m and r["horizon"]==h and r["outcome"]==outcome),None)
                if r:
                    for j,k in enumerate(["negative","neutral","positive"]):
                        v=r["classes"][k]
                        if v["n"]:
                            bar=ax.bar(j+(i-1.5)*.19,100*v["mean"],width=.18,label=m.upper() if j==0 else None)
                            ax.bar_label(bar,labels=[str(v["n"])],fontsize=6)
            ax.set_xticks(range(3),["Negative","Neutral","Positive"]); ax.set_title(f"{h}D")
            ax.axhline(0,color="gray",linewidth=.7)
        axes[0].set_ylabel("Mean return (%)"); axes[0].legend()
        fig.suptitle(outcome.replace("_"," ").title()+" by sentiment and horizon")
        fig.tight_layout(); fig.savefig(root/f"{outcome}.png"); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,outcome in zip(axes,["stock_return","adjusted_return"]):
        for m in "abcd":
            rows=[r for r in stats if r["model"]==m and r["outcome"]==outcome]
            ax.plot([r["horizon"] for r in rows],[r["tests"].get("spearman_score",{}).get("effect",float("nan")) for r in rows],marker="o",label=m.upper())
        ax.set_title(outcome.replace("_"," ").title()); ax.set_xlabel("Trading days"); ax.set_ylabel("Spearman rho"); ax.legend()
    fig.tight_layout(); fig.savefig(root/"correlations.png"); plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    for ax,m in zip(axes.flat,"abcd"):
        x=df[(df.model==m)&(df.horizon==1)].dropna(subset=["stock_return"])
        ax.scatter(x.score,100*x.stock_return,alpha=.5); ax.set_title(f"Model {m.upper()} (n={len(x)})"); ax.set_xlabel("Sentiment score"); ax.set_ylabel("1D return (%)")
    fig.tight_layout(); fig.savefig(root/"score_scatter.png"); plt.close(fig)
    # Descriptive industry comparison; no sector-level significance claims.
    fig,axes=plt.subplots(2,2,figsize=(13,9),sharex=True)
    for ax,m in zip(axes.flat,"abcd"):
        x=df[(df.model==m)&(df.horizon==1)].dropna(subset=["adjusted_return"])
        groups=x.groupby(["sector","label"]).adjusted_return.agg(["mean","size"])
        sectors=sorted(x.sector.unique())
        for i,label in enumerate(["negative","neutral","positive"]):
            for j,sector in enumerate(sectors):
                if (sector,label) in groups.index:
                    r=groups.loc[(sector,label)]
                    ax.barh(j+(i-1)*.25,100*r["mean"],height=.24,label=label.title() if j==0 else None)
                    ax.text(100*r["mean"],j+(i-1)*.25,f'n={int(r["size"])}',fontsize=6)
        ax.set_yticks(range(len(sectors)),[s.replace("_"," ") for s in sectors]); ax.set_title(f"Model {m.upper()} (n={len(x)})")
        ax.set_xlabel("Mean 1D market-adjusted return (%)"); ax.axvline(0,color="gray",linewidth=.7)
    fig.tight_layout(); fig.savefig(root/"industry.png"); plt.close(fig)

