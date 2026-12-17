import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json"))["table"]
order=[("identity","no response"),("constant","constant width"),("roch-lite","no-eta family"),("lookup","anchor lookup"),("neural","network (20,559)"),("roch-full","Rochester family (5)")]
names=[lab for k,lab in order]
pas=[100*d[k]["oos_pass_frac"] for k,_ in order]
mse=[d[k]["mean_log_sq"] for k,_ in order]
colors=["#999999","#999999","#999999","#999999","#d6604d","#2166ac"]
fig,axes=plt.subplots(1,2,figsize=(8.4,3.5),dpi=220)
y=range(len(order))
axes[0].barh(list(y),pas,color=colors)
axes[0].set_yticks(list(y)); axes[0].set_yticklabels(names,fontsize=8)
axes[0].invert_yaxis(); axes[0].set_xlim(0,100)
axes[0].set_xlabel("held-out slices within ±10% (%)",fontsize=8)
for i,v in enumerate(pas): axes[0].text(v+2,i,f"{v:.0f}%",va="center",fontsize=8)
axes[1].barh(list(y),mse,color=colors)
axes[1].set_yticks(list(y)); axes[1].set_yticklabels([])
axes[1].invert_yaxis(); axes[1].set_xscale("log")
axes[1].set_xlabel("mean log² ratio (lower is better)",fontsize=8)
for i,v in enumerate(mse): axes[1].text(v*1.15,i,f"{v:.3g}",va="center",fontsize=8)
axes[0].set_title("20 common held-out cells",fontsize=9)
axes[1].set_title("continuous loss",fontsize=9)
for ax in axes: ax.grid(axis="x",alpha=0.25)
fig.tight_layout()
fig.savefig("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/figures/paper/benchmark_summary.png",bbox_inches="tight")
print("ok")
