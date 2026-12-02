# Fase 3 - Regressão Logística com TF-IDF (Projeto, Seção 4, "Algoritmos"), validação aninhada (Projeto, Seção 4, "Validação e seleção").
import itertools, time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from comum import carregar, melhor_limiar, f1_no_limiar, pr_auc, roc_auc, salvar_predicoes, SEMENTE, PASTA, RESULTADOS

GRADE = list(itertools.product([0.01, 0.1, 1, 10, 100], [None, "balanced"]))

df = carregar()
extra = pd.read_csv(PASTA / "textos_extra.csv")  # teste contrafactual (AM-01b)
escores = np.full(len(df), np.nan)
limiares, escolhas = {}, []
t0 = time.time()

for k in range(5):
    papel = df[f"papel_parte{k}"]
    tr, va, te = (papel == "treino").values, (papel == "validacao").values, (papel == "teste").values
    vet = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)
    Xtr = vet.fit_transform(df.text[tr]); Xva = vet.transform(df.text[va]); Xte = vet.transform(df.text[te])
    ytr, yva = df.y[tr].values, df.y[va].values

    melhor = None
    for C, peso in GRADE:
        m = LogisticRegression(C=C, class_weight=peso, max_iter=5000, random_state=SEMENTE).fit(Xtr, ytr)
        s = m.predict_proba(Xva)[:, 1]
        lim, f1 = melhor_limiar(yva, s)
        cand = (roc_auc(yva, s), pr_auc(yva, s), f1, C, peso, lim, m)
        if melhor is None or cand[:2] > melhor[:2]:  # ROC-AUC, desempate PR-AUC (Projeto, Seção 4, "Validação e seleção")
            melhor = cand
    rocv, prv, f1v, C, peso, lim, m = melhor
    escores[te] = m.predict_proba(Xte)[:, 1]
    limiares[k] = lim
    extra.assign(parte=k, escore=m.predict_proba(vet.transform(extra.texto))[:, 1]).to_csv(
        RESULTADOS / f"extra_regressao_logistica_parte{k}.csv", index=False)
    f1t = f1_no_limiar(df.y[te], escores[te], lim)
    escolhas.append({"parte": k, "C": C, "peso_classe": peso, "limiar": lim, "rocauc_validacao": rocv, "f1_validacao": f1v,
                     "prauc_validacao": prv, "rocauc_teste": roc_auc(df.y[te], escores[te]), "f1_teste": f1t, "prauc_teste": pr_auc(df.y[te], escores[te])})
    print(f"parte {k}: C={C} peso={peso} limiar={lim:.3f} | ROC-AUC val {rocv:.3f} PR-AUC val {prv:.3f} F1 val {f1v:.3f} | F1 teste {f1t:.3f}")

salvar_predicoes("regressao_logistica", df, escores, limiares, escolhas)
print(f"F1 médio no teste: {np.mean([e['f1_teste'] for e in escolhas]):.3f} | tempo {time.time()-t0:.0f}s")
