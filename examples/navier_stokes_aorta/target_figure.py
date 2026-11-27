"""Plot the frozen candidate's per-frame errors against the requested 10% threshold."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import pandas as pd


def draw(folder):
    data=pd.read_csv(folder/"field_metrics_by_frame.csv")
    data=data[(data.band=="all")&(data.subset=="hidden")&(data.model!="C")]
    colors={"native_lumen":"#173c70","projected_test":"#158978","native_wall":"#b45321"}
    names={"native_lumen":"Нативный объём","projected_test":"Проекция","native_wall":"Слой 10–500 мкм"}
    styles={"native_lumen":"o","projected_test":"s","native_wall":"^"}
    fig,axes=plt.subplots(2,1,figsize=(9.2,6.0),sharex=True,layout="constrained")
    for ax,field,label in zip(axes,("U","p"),("Скорость","Давление")):
        for kind in colors:
            rows=data[data.dataset==kind].sort_values("time_s")
            ax.plot(rows.time_s,100*rows[field+"_relative_l2"],color=colors[kind],
                    marker=styles[kind],lw=1.7,ms=4.5,label=names[kind])
        ax.axhline(10,color="#454545",linestyle="--",lw=1.1,label="Порог 10%")
        ax.axvline(4.15,color="#bdc4cb",ls=":",lw=1.0)
        ax.set_ylim(bottom=0)
        ax.set_title(label,loc="left",fontweight="bold",fontsize=12)
        ax.set_ylabel("Относительная L₂, %")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",lw=.5,color="#d9dee2")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0].legend(loc="upper left",bbox_to_anchor=(0,1.35),ncol=4,frameon=False,fontsize=9)
    axes[1].set_xlabel("Время CFD, с")
    axes[1].set_xticks(sorted(data.time_s.unique()))
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:.2f}".replace(".",",")))
    fig.savefig(folder/"threshold_by_frame.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    draw(p.parse_args().folder)
