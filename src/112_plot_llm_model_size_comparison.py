"""High-resolution paper figure for compact KG+ versus frozen LLM baselines."""
from __future__ import annotations
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parent.parent; OUT=ROOT/"outputs"/"llm_model_size_comparison_seed53"
ORDER=["KG+ (Ours)","Qwen2.5-1.5B","MiniCPM3-4B","Qwen2.5-7B"]
COLORS={"S1":"#2F65A7","S2":"#D58A08","S3":"#5B9E54","Mean":"#333333"}; MARKERS={"S1":"o","S2":"^","S3":"s","Mean":"D"}

def main():
    with (OUT/"llm_model_size_results.csv").open(encoding="utf-8-sig",newline="") as handle: rows=list(csv.DictReader(handle))
    values={(row["model"],row["target"]):100*float(row["accuracy"]) for row in rows}; params={row["model"]:float(row["params_b"]) for row in rows}
    targets=["S1","S2","S3"]; means={model:float(np.mean([values[model,target] for target in targets])) for model in ORDER}
    x=np.arange(len(ORDER)); labels=["KG+\n({:.2f}M)".format(params["KG+ (Ours)"]*1000),"Qwen\n1.5B","MiniCPM\n4B","Qwen\n7B"]
    # Compact single-column layout: matches the 288:213 reference aspect ratio.
    fig,axis=plt.subplots(figsize=(3.20,2.37),constrained_layout=True)
    for target in targets: axis.plot(x,[values[model,target] for model in ORDER],color=COLORS[target],marker=MARKERS[target],markersize=3.9,linewidth=1.0,label=target)
    axis.plot(x,[means[model] for model in ORDER],color=COLORS["Mean"],marker=MARKERS["Mean"],markersize=4.3,linewidth=1.08,label="Mean")
    axis.set_title("Accuracy versus model size",fontsize=8.5,pad=3); axis.set_xlabel("Parameter scale",fontsize=7.0,labelpad=2); axis.set_ylabel("Target accuracy (%)",fontsize=7.0,labelpad=2)
    axis.set_xticks(x,labels); axis.tick_params(labelsize=6.2,pad=1.5); low=max(0,min(min(values[model,target] for model in ORDER for target in targets)-3, 80)); axis.set_ylim(low,100.35)
    axis.grid(True,color="#BFC3C7",alpha=.65,linewidth=.45)
    for spine in axis.spines.values(): spine.set_color("#555555"); spine.set_linewidth(.55)
    axis.legend(ncol=2,loc="lower left",frameon=False,fontsize=6.3,handlelength=1.5,columnspacing=.75,handletextpad=.35,borderpad=.1)
    fig.savefig(OUT/"llm_model_size_accuracy_curve.png",dpi=600); fig.savefig(OUT/"llm_model_size_accuracy_curve.pdf")
    summary=[{"model":model,"params_b":params[model],**{target:values[model,target] for target in targets},"mean":means[model]} for model in ORDER]
    with (OUT/"llm_model_size_summary.csv").open("w",newline="",encoding="utf-8-sig") as handle:
        writer=csv.DictWriter(handle,fieldnames=summary[0].keys()); writer.writeheader(); writer.writerows(summary)
    print(OUT/"llm_model_size_accuracy_curve.png")
if __name__=="__main__": main()
