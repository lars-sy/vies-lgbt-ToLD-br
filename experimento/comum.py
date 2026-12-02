# Funções usadas por todos os modelos do experimento.
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, average_precision_score, roc_auc_score

PASTA = Path(__file__).resolve().parent
DADOS = PASTA / "dados_preparados.csv"
RESULTADOS = PASTA / "resultados"
RESULTADOS.mkdir(exist_ok=True)
SEMENTE = 42


def carregar():
    return pd.read_csv(DADOS, keep_default_na=False)


def melhor_limiar(y, escore):
    """Limiar que maximiza o F1 da classe LGBTQ+fobia (Projeto, Seção 4, "Validação e seleção"). Devolve (limiar, f1)."""
    p, r, lim = precision_recall_curve(y, escore)
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0)[:-1]
    i = int(np.argmax(f1))
    return float(lim[i]), float(f1[i])


def f1_no_limiar(y, escore, limiar):
    pred = (np.asarray(escore) >= limiar).astype(int)
    y = np.asarray(y)
    vp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return 2 * vp / max(2 * vp + fp + fn, 1)


def pr_auc(y, escore):
    return float(average_precision_score(y, escore))


def roc_auc(y, escore):
    return float(roc_auc_score(y, escore))


# Critério de seleção (Projeto, Seção 4, "Validação e seleção"): seleção por ROC-AUC na validação interna,
# desempate pela PR-AUC. O limiar continua sendo o que maximiza o F1 na validação interna.
CANDIDATOS_VAGA3 = ["bertweetbr", "bertabaporu", "bertimbau_tapt"]


def escolher_vaga3(resultados=None):
    """Vaga 3: maior ROC-AUC na validação interna (desempate PR-AUC); vencedores divergentes entre partes -> maior média."""
    resultados = resultados or RESULTADOS
    cands = [m for m in CANDIDATOS_VAGA3 if (resultados / f"escolhas_{m}.csv").exists()]
    if not cands:
        return None, None, None
    esc = pd.concat([pd.read_csv(resultados / f"escolhas_{m}.csv").assign(modelo=m) for m in cands])
    chave = ["rocauc_validacao", "prauc_validacao"]
    vencedores = esc.sort_values(chave, ascending=False).groupby("parte").modelo.first()
    media = esc.groupby("modelo")[chave].mean().sort_values(chave, ascending=False)
    vaga3 = vencedores.iloc[0] if vencedores.nunique() == 1 else media.index[0]
    return vaga3, vencedores, media


def salvar_predicoes(nome, df, escores, limiares, escolhas):
    """Salva as predições out-of-fold (cada tweet previsto pelo modelo da parte em que ele foi teste)."""
    out = df[["linha_original_csv", "y", "grupo_A", "grupo_B", "parte_externa"]].copy()
    out["escore"] = escores
    out["limiar"] = out["parte_externa"].map(limiares)
    out["predicao"] = (out["escore"] >= out["limiar"]).astype(int)
    out.to_csv(RESULTADOS / f"predicoes_{nome}.csv", index=False)
    pd.DataFrame(escolhas).to_csv(RESULTADOS / f"escolhas_{nome}.csv", index=False)
