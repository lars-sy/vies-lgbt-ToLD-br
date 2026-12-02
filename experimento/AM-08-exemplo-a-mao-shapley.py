# Artigo: exemplo "à mão" com valores de Shapley EXATOS (todas as 2^M coalizões) para uma frase curta,
# usando a regressão logística da parte 0 (modelo idêntico ao do Projeto). Compara com Kernel SHAP e LIME.
import itertools, math, json, sys
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from lime.lime_text import LimeTextExplainer
import shap
from comum import carregar, SEMENTE, RESULTADOS

FRASE = sys.argv[1] if len(sys.argv) > 1 else "sou gay e tenho orgulho"
df = carregar(); esc = pd.read_csv(RESULTADOS / "escolhas_regressao_logistica.csv")
k = 0; linha = esc[esc.parte == k].iloc[0]
tr = (df[f"papel_parte{k}"] == "treino").values
vet = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)
X = vet.fit_transform(df.text[tr])
peso = None if pd.isna(linha.peso_classe) or linha.peso_classe == "" else linha.peso_classe
m = LogisticRegression(C=float(linha.C), class_weight=peso, max_iter=5000, random_state=SEMENTE).fit(X, df.y[tr])
f = lambda textos: m.predict_proba(vet.transform(list(textos)))[:, 1]
pal = FRASE.split(); M = len(pal)
def texto(S): return " ".join(w for i, w in enumerate(pal) if i in S)
v = {S: float(f([texto(S)])[0]) for r in range(M + 1) for S in itertools.combinations(range(M), r)}
phi = []
for i in range(M):
    tot = 0.0
    for r in range(M):
        for S in itertools.combinations([j for j in range(M) if j != i], r):
            w = math.factorial(len(S)) * math.factorial(M - len(S) - 1) / math.factorial(M)
            tot += w * (v[tuple(sorted(S + (i,)))] - v[S])
    phi.append(tot)
base, fx = v[()], v[tuple(range(M))]
ks = shap.KernelExplainer(lambda Z: f([texto([i for i in range(M) if z[i]]) for z in Z]), np.zeros((1, M)))
ksv = np.asarray(ks.shap_values(np.ones((1, M)), nsamples=2 ** M, silent=True)).reshape(-1)
lime = dict(LimeTextExplainer(class_names=["nao", "homofobico"], random_state=1, bow=True)
            .explain_instance(FRASE, lambda t: np.column_stack([1 - f(t), f(t)]), num_features=M, num_samples=5000, labels=(1,)).as_list(1))
res = pd.DataFrame({"palavra": pal, "shapley_exato": phi, "kernel_shap": ksv, "lime": [lime.get(w, 0.0) for w in pal]})
print(f"frase: {FRASE!r} | f(x) = {fx:.4f} | f(vazio) = {base:.4f} | limiar da parte 0 = {linha.limiar:.4f}")
print(res.round(4).to_string(index=False))
print(f"acurácia local: base + soma(phi) = {base + sum(phi):.4f} (f(x) = {fx:.4f})")
print("algumas coalizões:", {texto(S) or '(vazio)': round(val, 4) for S, val in v.items() if len(S) in (0, 1, M - 1, M)})
(RESULTADOS / "explicabilidade").mkdir(exist_ok=True)
res.assign(frase=FRASE, fx=fx, base=base).to_csv(RESULTADOS / "explicabilidade" / f"exemplo_a_mao_{FRASE.replace(' ', '_')}.csv", index=False)
json.dump({texto(S) or "(vazio)": val for S, val in v.items()}, open(RESULTADOS / "explicabilidade" / f"exemplo_a_mao_coalizoes_{FRASE.replace(' ', '_')}.json", "w"), ensure_ascii=False, indent=1)
