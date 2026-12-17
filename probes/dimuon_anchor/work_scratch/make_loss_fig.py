import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
h=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_history_v26_history.json"))
steps=[p["step"] for p in h["history"]]
loss=[p["loss"] for p in h["history"]]
fig,ax=plt.subplots(figsize=(6.2,3.4),dpi=220)
ax.plot(steps,loss,color="#1f5fa8",lw=1.6)
ax.set_yscale("log")
ax.set_xlabel("optimisation step",fontsize=10)
ax.set_ylabel("training loss (log scale)",fontsize=10)
ax.axvline(h["best_step"],color="#b2182b",ls="--",lw=1.0)
ax.annotate(f"best step {h['best_step']}, loss {h['best_train_loss']:.2e}",xy=(h["best_step"],h["best_train_loss"]),
            xytext=(h["best_step"]-250,h["best_train_loss"]*8),fontsize=8.5,color="#b2182b",
            arrowprops=dict(arrowstyle="-",color="#b2182b",lw=0.8))
ax.set_title("Delivered model: 700 steps, 12 J/psi shape bins (no Z)",fontsize=10)
ax.grid(alpha=0.25,which="both")
fig.tight_layout()
fig.savefig("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/figures/paper/training_loss.png")
print("saved",h["best_step"],h["best_train_loss"])
