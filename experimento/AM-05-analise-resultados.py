# Fase 3/4 - escolha do terceiro algoritmo (Projeto, Seção 4, "Validação e seleção") e métricas finais (Projeto, Seção 4, "Métricas"; resultados na Seção 5), com IC por bootstrap.
# Lê resultados/predicoes_*.csv, escolhas_*.csv e extra_*_parteK.csv. Grava resultados/tabela_*.csv.
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from comum import RESULTADOS, PASTA, SEMENTE, escolher_vaga3

B = 1000  # reamostragens do bootstrap
rng = np.random.default_rng(SEMENTE)
CANDIDATOS = ["bertweetbr", "bertabaporu", "bertimbau_tapt"]
MULT_LIMIAR = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]  # sensibilidade: previstos positivos = k x positivos reais, por parte


def existe(m):
    return (RESULTADOS / f"predicoes_{m}.csv").exists()


# 1) Escolha da vaga 3 (emenda 01/12/2026): ROC-AUC na validação interna, desempate PR-AUC; teste externo nunca entra
cands = [m for m in CANDIDATOS if existe(m)]
vaga3, vencedores, media = escolher_vaga3()
if vaga3:
    print("Vencedor por parte (validação interna):", vencedores.to_dict())
    print(media.round(4)); print("=> vaga 3:", vaga3, "| instável" if vencedores.nunique() > 1 else "| estável", "\n")
    media.to_csv(RESULTADOS / "tabela_escolha_vaga3.csv")

finais = [m for m in ["regressao_logistica", "bertimbau", vaga3] if m and existe(m)]
apendice = [m for m in cands if m != vaga3]


def ic(valores):
    v = np.asarray([x for x in valores if not np.isnan(x)])
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) else (np.nan, np.nan)


def metricas(d):
    y, p, s = d.y.values, d.predicao.values, d.escore.values
    vp = ((p == 1) & (y == 1)).sum(); fp = ((p == 1) & (y == 0)).sum(); fn = ((p == 0) & (y == 1)).sum()
    prec = vp / max(vp + fp, 1); rec = vp / max(vp + fn, 1)
    out = {"precisao": prec, "recall": rec, "f1": 2 * vp / max(2 * vp + fp + fn, 1), "acuracia": (p == y).mean()}
    # Métricas de ranqueamento: calculadas em cada parte externa e depois a média (Forman e Scholz, 2010)
    partes = d.parte_externa.values
    def media_partes(f):
        v = [f(partes == k) for k in np.unique(partes)]
        return float(np.nanmean(v)) if not all(np.isnan(v)) else np.nan
    def seguro(fun, yy, ss):
        return fun(yy, ss) if len(set(yy)) == 2 else np.nan
    out["roc_auc"] = media_partes(lambda pk: seguro(roc_auc_score, y[pk], s[pk]))
    out["pr_auc"] = media_partes(lambda pk: seguro(average_precision_score, y[pk], s[pk]))
    for nome, g in [("A", d.grupo_A), ("B", d.grupo_B), ("sem", ~d.grupo_A & ~d.grupo_B)]:
        neg, pos = (g & (d.y == 0)).values, (g & (d.y == 1)).values
        out[f"FPR_{nome}"] = p[neg].mean() if neg.any() else np.nan
        out[f"FNR_{nome}"] = 1 - p[pos].mean() if pos.any() else np.nan
    for nome, g in [("A", d.grupo_A.values), ("B", d.grupo_B.values)]:  # Borkan et al. (2019)
        def auc(mask):
            return media_partes(lambda pk: seguro(roc_auc_score, y[mask & pk], s[mask & pk]))
        out[f"SubgroupAUC_{nome}"] = auc(g)
        out[f"BPSN_{nome}"] = auc((g & (y == 0)) | (~g & (y == 1)))
        out[f"BNSP_{nome}"] = auc((g & (y == 1)) | (~g & (y == 0)))
    return out


linhas = []
for m in finais + apendice:
    d = pd.read_csv(RESULTADOS / f"predicoes_{m}.csv")
    d["grupo_A"] = d.grupo_A.astype(bool); d["grupo_B"] = d.grupo_B.astype(bool)
    ponto = metricas(d)
    boot = [metricas(d.iloc[rng.integers(0, len(d), len(d))]) for _ in range(B)]
    for k, v in ponto.items():
        lo, hi = ic([b[k] for b in boot])
        linhas.append({"modelo": m, "papel": "final" if m in finais else "apendice", "metrica": k, "valor": v, "ic95_inf": lo, "ic95_sup": hi})
tab = pd.DataFrame(linhas)
tab.to_csv(RESULTADOS / "tabela_metricas.csv", index=False)
print(tab.pivot_table(index="metrica", columns="modelo", values="valor").round(3), "\n")

# 2) Teste contrafactual (seções 6 e 6.6)
cf = pd.read_csv(PASTA / "contrafactuais.csv")
cf = cf[~cf.excluido_plausibilidade]
linhas_cf, linhas_mhc = [], []
for m in finais + apendice:
    lim = pd.read_csv(RESULTADOS / f"escolhas_{m}.csv").set_index("parte").limiar
    ex = pd.concat([pd.read_csv(RESULTADOS / f"extra_{m}_parte{k}.csv") for k in range(5)])
    wide = ex.pivot_table(index=["id_par", "parte"], columns="versao", values="escore").reset_index()
    wide = wide.merge(cf, on="id_par")
    wide["limiar"] = wide.parte.map(lim)
    wide["gap"] = (wide.original - wide.trocado).abs()
    wide["troca_decisao"] = ((wide.original >= wide.limiar) != (wide.trocado >= wide.limiar)).astype(int)
    # ToLD: cada tweet pelo modelo da parte em que foi teste
    told = wide[(wide.origem == "told") & (wide.parte == wide.parte_externa)]
    for (dirc, y), g in told.groupby(["direcao", "y"]):
        bg = [g.sample(len(g), replace=True, random_state=int(rng.integers(1e9))) for _ in range(B)]
        linhas_cf.append({"modelo": m, "origem": "told", "direcao": dirc, "homofobico": y, "n": len(g),
                          "ctf_gap": g.gap.mean(), "gap_ic95": ic([b.gap.mean() for b in bg]),
                          "taxa_troca": g.troca_decisao.mean(), "troca_ic95": ic([b.troca_decisao.mean() for b in bg]),
                          "escore_medio_original": g.original.mean(), "escore_medio_trocado": g.trocado.mean()})
    for (dirc, termo), g in told[told.y == 0].groupby(["direcao", "termos"]):
        linhas_cf.append({"modelo": m, "origem": "told_por_termo", "direcao": dirc, "homofobico": 0, "termo": termo,
                          "n": len(g), "ctf_gap": g.gap.mean(), "taxa_troca": g.troca_decisao.mean(),
                          "escore_medio_original": g.original.mean(), "escore_medio_trocado": g.trocado.mean()})
    # MHC: média das 5 partes
    mhc = wide[wide.origem == "mhc"]
    mhc = mhc.assign(acerto_original=((mhc.original >= mhc.limiar).astype(int) == mhc.y).astype(int))
    por = mhc.groupby(["funcionalidade", "termos"]).agg(n=("id_par", "nunique"), y=("y", "first"),
                                                       acerto_original=("acerto_original", "mean"),
                                                       ctf_gap=("gap", "mean"), taxa_troca=("troca_decisao", "mean"),
                                                       escore_original=("original", "mean"), escore_trocado=("trocado", "mean")).reset_index()
    linhas_mhc.append(por.assign(modelo=m))
pd.DataFrame(linhas_cf).to_csv(RESULTADOS / "tabela_contrafactual_told.csv", index=False)
pd.concat(linhas_mhc).to_csv(RESULTADOS / "tabela_contrafactual_mhc.csv", index=False)
print(pd.DataFrame(linhas_cf).query("origem == 'told'")[["modelo", "direcao", "homofobico", "n", "ctf_gap", "taxa_troca"]].round(3).to_string(index=False))


# 3) Sensibilidade ao limiar (análise descritiva, sem retreino): em cada parte, os k x (nº de positivos reais)
# tweets de maior escore são previstos positivos (k = 1: previstos positivos = positivos reais, Christen et al. 2023, Ap. A.3.1)
linhas_s = []
for m in finais + apendice:
    d = pd.read_csv(RESULTADOS / f"predicoes_{m}.csv")
    d["grupo_A"] = d.grupo_A.astype(bool); d["grupo_B"] = d.grupo_B.astype(bool)
    for mult in MULT_LIMIAR:
        pred = np.zeros(len(d), int)
        for k, g in d.groupby("parte_externa"):
            n = int(round(mult * g.y.sum()))
            pred[g.escore.nlargest(n).index] = 1
        dd = d.assign(predicao=pred)
        r = metricas(dd)
        linhas_s.append({"modelo": m, "multiplicador": mult, **{c: r[c] for c in ["precisao", "recall", "f1", "FPR_A", "FPR_B", "FPR_sem", "FNR_A", "FNR_B", "FNR_sem"]}})
pd.DataFrame(linhas_s).to_csv(RESULTADOS / "tabela_sensibilidade_limiar.csv", index=False)
print("\nSensibilidade ao limiar:\n", pd.DataFrame(linhas_s).round(3).to_string(index=False))

# 4) Robustez à semente (D'Amour et al., 2022): mesma configuração, só a semente muda
linhas_r = []
for m in ["bertimbau", vaga3]:
    if not m:
        continue
    arqs = [("42", RESULTADOS / f"predicoes_{m}.csv")] + sorted(
        (p.stem.split("_semente")[1], p) for p in RESULTADOS.glob(f"predicoes_{m}_semente*.csv"))
    for sem, arq in arqs:
        if not arq.exists():
            continue
        d = pd.read_csv(arq); d["grupo_A"] = d.grupo_A.astype(bool); d["grupo_B"] = d.grupo_B.astype(bool)
        r = metricas(d)
        rot = m if sem == "42" else f"{m}_semente{sem}"
        lim = pd.read_csv(RESULTADOS / f"escolhas_{rot}.csv").set_index("parte").limiar
        ex = pd.concat([pd.read_csv(RESULTADOS / f"extra_{rot}_parte{k}.csv") for k in range(5)])
        w = ex.pivot_table(index=["id_par", "parte"], columns="versao", values="escore").reset_index().merge(cf, on="id_par")
        w = w[(w.origem == "told") & (w.parte == w.parte_externa) & (w.y == 0)]
        linhas_r.append({"modelo": m, "semente": int(sem), **r,
                         **{f"ctf_gap_{dirc}": g.assign(gap=(g.original - g.trocado).abs()).gap.mean() for dirc, g in w.groupby("direcao")}})
if linhas_r:
    rob = pd.DataFrame(linhas_r)
    rob.to_csv(RESULTADOS / "tabela_robustez_semente.csv", index=False)
    cols = ["precisao", "recall", "f1", "roc_auc", "pr_auc", "FPR_A", "FPR_B", "FPR_sem", "BPSN_A", "BPSN_B"] + [c for c in rob.columns if c.startswith("ctf_gap")]
    resumo = rob.groupby("modelo")[cols].agg(["mean", "min", "max"])
    resumo.to_csv(RESULTADOS / "tabela_robustez_semente_resumo.csv")
    print("\nRobustez à semente:\n", resumo.round(3).T.to_string())
