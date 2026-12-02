# Artigo (T4 e T2): concordância entre explicações com as métricas de Krishna et al. (2024):
# feature, rank, sign e signed rank agreement nas k palavras de maior |peso| (k = 1, 3, 5) e correlação de Spearman
# em todas as palavras. Pares: LIME x SHAP; semente 1 x semente 2 (estabilidade); remoção apagar x máscara (T2).
# Também conta em quantos casos o termo de identidade (grupos A e B do Projeto) é a palavra de maior peso.
# Uso: python AM-09-concordancia-explicacoes.py [pasta_v5] [pasta_v5_mascara]
import sys, json, re, unicodedata, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from comum import RESULTADOS, PASTA

V5 = RESULTADOS / (sys.argv[1] if len(sys.argv) > 1 else "explicabilidade/v5")
V5M = RESULTADOS / (sys.argv[2] if len(sys.argv) > 2 else "explicabilidade/v5_mascara")
KS = [1, 3, 5]

src = open(PASTA / "AM-01-preparar-dados-e-divisoes.py", encoding="utf-8").read()
ns = {"__file__": str(PASTA / "AM-01-preparar-dados-e-divisoes.py")}
exec(src.split("# Reparo de codificação")[0], ns)   # só as listas de termos e as funções de busca
TERMOS = {ns["sem_acento"](t) for t in ns["GRUPO_A"] + ns["GRUPO_B"]}


def ordem(p):
    return [w for w, _ in sorted(p.items(), key=lambda x: -abs(x[1]))]


def metricas(p, q):
    """Krishna et al. (2024), seção 3.2; top-k por magnitude, sinais comparados nas palavras em comum."""
    op, oq = ordem(p), ordem(q)
    out = {}
    for k in KS:
        kk = min(k, len(op), len(oq))
        if kk == 0:
            continue
        a, b = op[:kk], oq[:kk]
        comuns = set(a) & set(b)
        out[f"feature_k{k}"] = len(comuns) / kk
        out[f"rank_k{k}"] = sum(a[i] == b[i] for i in range(kk)) / kk
        out[f"sign_k{k}"] = sum(np.sign(p[w]) == np.sign(q[w]) for w in comuns) / kk
        out[f"signed_rank_k{k}"] = sum(a[i] == b[i] and np.sign(p[a[i]]) == np.sign(q[a[i]]) for i in range(kk)) / kk
    palavras = sorted(set(p) | set(q))
    if len(palavras) >= 3:
        out["spearman"] = spearmanr([p.get(w, 0.0) for w in palavras], [q.get(w, 0.0) for w in palavras]).statistic
    return out


def identidade_no_topo(p):
    o = ordem(p)
    return float(bool(o) and ns["sem_acento"](o[0]) in TERMOS)


def carregar(pasta, modelo):
    arq = pasta / f"explicacoes_{modelo}.csv"
    if not arq.exists():
        return None
    d = pd.read_csv(arq)
    for c in ["lime_pesos", "lime_pesos_semente2", "shap_pesos", "shap_pesos_semente2"]:
        if c in d:
            d[c] = d[c].map(json.loads)
    return d


linhas, topo = [], []
for modelo in ["regressao_logistica", "bertimbau", "bertweetbr"]:
    d = carregar(V5, modelo)
    if d is None:
        continue
    pares = [("LIME x SHAP", "lime_pesos", "shap_pesos")]
    if "lime_pesos_semente2" in d:
        pares += [("LIME sem.1 x sem.2", "lime_pesos", "lime_pesos_semente2"),
                  ("SHAP sem.1 x sem.2", "shap_pesos", "shap_pesos_semente2")]
    for _, r in d.iterrows():
        for nome, a, b in pares:
            linhas.append({"modelo": modelo, "categoria": r.categoria, "par": nome, **metricas(r[a], r[b])})
        topo.append({"modelo": modelo, "categoria": r.categoria, "remocao": "apagar",
                     "lime_identidade_topo": identidade_no_topo(r.lime_pesos), "shap_identidade_topo": identidade_no_topo(r.shap_pesos)})
    dm = carregar(V5M, modelo)
    if dm is not None:   # T2: mesma explicação com remoção por máscara, mesmos textos
        chave = ["categoria", "linha_original_csv", "parte"]
        j = d.merge(dm, on=chave, suffixes=("", "_m"))
        for _, r in j.iterrows():
            linhas.append({"modelo": modelo, "categoria": r.categoria, "par": "LIME apagar x máscara", **metricas(r.lime_pesos, r.lime_pesos_m)})
            linhas.append({"modelo": modelo, "categoria": r.categoria, "par": "SHAP apagar x máscara", **metricas(r.shap_pesos, r.shap_pesos_m)})
        for _, r in dm.iterrows():
            topo.append({"modelo": modelo, "categoria": r.categoria, "remocao": "mascara",
                         "lime_identidade_topo": identidade_no_topo(r.lime_pesos), "shap_identidade_topo": identidade_no_topo(r.shap_pesos)})

res = pd.DataFrame(linhas)
cat = ~res.categoria.str.startswith("contrafactual")
tab = res[cat].groupby(["modelo", "par", "categoria"]).mean(numeric_only=True).round(3)
tab_n = res[cat].groupby(["modelo", "par", "categoria"]).size().rename("n")
tab = tab.join(tab_n)
tp = pd.DataFrame(topo)
tp = tp[~tp.categoria.str.startswith("contrafactual")].groupby(["modelo", "remocao", "categoria"]).agg(
    n=("lime_identidade_topo", "size"), lime_identidade_topo=("lime_identidade_topo", "mean"),
    shap_identidade_topo=("shap_identidade_topo", "mean")).round(3)
V5.mkdir(parents=True, exist_ok=True)
tab.to_csv(V5 / "T4_concordancia_krishna.csv"); tp.to_csv(V5 / "T2_identidade_no_topo.csv")
pd.set_option("display.width", 250)
print(tab.to_string()); print(); print(tp.to_string())
