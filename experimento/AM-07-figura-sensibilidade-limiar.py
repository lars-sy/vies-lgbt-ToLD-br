# Figura do Projeto: sensibilidade ao limiar (recall e FPR por grupo) nos 3 modelos finais.
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from comum import RESULTADOS, PASTA
s = pd.read_csv(RESULTADOS / "tabela_sensibilidade_limiar.csv")
modelos = [("regressao_logistica", "Regressão logística"), ("bertimbau", "BERTimbau"), ("bertweetbr", "BERTweet.BR")]
series = [("recall", "Recall (classe LGBTQ+fobia)", "#257de0", "o", "-"),
          ("FPR_A", "FPR grupo A (termos neutros)", "#f47230", "s", "--"),
          ("FPR_B", "FPR grupo B (ressignificados)", "#00b894", "^", ":")]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Liberation Serif"], "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.25), sharey=True)
for ax, (m, nome) in zip(axs, modelos):
    d = s[s.modelo == m].sort_values("multiplicador")
    ax.axvline(1.0, color="#9c9c9c", lw=0.8, zorder=0)
    for col, rot, cor, mk, ls in series:
        ax.plot(d.multiplicador, d[col], color=cor, marker=mk, ls=ls, lw=1.6, ms=4.5, label=rot)
    ax.set_title(nome, fontsize=9)
    ax.set_xticks([0.5, 1, 1.5, 2, 3]); ax.set_xticklabels(["0,5", "1", "1,5", "2", "3"])
    ax.set_ylim(0, 1.02); ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel("previstos positivos / positivos reais")
axs[0].set_ylabel("taxa")
axs[0].set_yticks([0, .25, .5, .75, 1]); axs[0].set_yticklabels(["0", "0,25", "0,5", "0,75", "1"])
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(rect=(0, 0, 1, 0.9))
saida = PASTA.parent / "escrita" / "figuras" / "sensibilidade_limiar.pdf"
fig.savefig(saida, bbox_inches="tight"); fig.savefig(saida.with_suffix(".png"), dpi=150, bbox_inches="tight")
print(saida)
