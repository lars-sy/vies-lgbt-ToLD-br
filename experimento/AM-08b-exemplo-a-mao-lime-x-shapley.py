# Artigo (T3): no exemplo à mão, compara (1) o LIME padrão, (2) a mesma regressão ponderada do LIME resolvida com o
# peso de Shapley e sem regularização (Covert et al., 2021, Eq. 36) e (3) os valores de Shapley exatos; e mede a
# sensibilidade do LIME à largura de banda (Mardaoui e Garreau, 2021, seção 2.4). Mesmo modelo e mesma remoção
# (apagar a palavra) do AM-08: regressão logística da parte 0.
import itertools, math, sys
import numpy as np, pandas as pd
from scipy.special import comb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from lime.lime_text import LimeTextExplainer
from comum import carregar, SEMENTE, RESULTADOS

FRASE = sys.argv[1] if len(sys.argv) > 1 else "sou gay e tenho orgulho"
SEMENTES = range(1, 11)          # 10 execuções do LIME por configuração
BANDAS = [10, 25, 50]            # kernel_width do LIME (= 100·ν); 25 é o padrão
N_AMOSTRAS = 5000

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
coal = [S for r in range(M + 1) for S in itertools.combinations(range(M), r)]
v = {S: float(f([texto(S)])[0]) for S in coal}
base, fx = v[()], v[tuple(range(M))]

# (3) Shapley exato
phi = np.array([sum(math.factorial(len(S)) * math.factorial(M - len(S) - 1) / math.factorial(M)
                    * (v[tuple(sorted(S + (i,)))] - v[S])
                    for r in range(M) for S in itertools.combinations([j for j in range(M) if j != i], r))
                for i in range(M)])

# (2) mínimos quadrados ponderados sobre TODAS as 2^M coalizões, kernel de Shapley, Ω = 0.
# Pesos infinitos no vazio e no completo (Covert et al., 2021, C.1) aproximados por 1e8.
Z = np.array([[1.0] + [1.0 if i in S else 0.0 for i in range(M)] for S in coal])
y = np.array([v[S] for S in coal])
w = np.array([1e8 if len(S) in (0, M) else (M - 1) / (comb(M, len(S)) * len(S) * (M - len(S))) for S in coal])
beta_sh = np.linalg.solve(Z.T @ (w[:, None] * Z), Z.T @ (w * y))

# (1) LIME padrão (Ridge, kernel exponencial sobre a distância cosseno), várias sementes e bandas
def lime_coef(banda, semente):
    e = LimeTextExplainer(class_names=["nao", "homofobico"], random_state=semente, bow=True, kernel_width=banda)
    exp = e.explain_instance(FRASE, lambda t: np.column_stack([1 - f(t), f(t)]), num_features=M,
                             num_samples=N_AMOSTRAS, labels=(1,))
    d = dict(exp.as_list(1))
    return np.array([d.get(p, 0.0) for p in pal]), float(exp.intercept[1])

linhas = []
for banda in BANDAS:
    for s in SEMENTES:
        c, b0 = lime_coef(banda, s)
        linhas.append({"banda": banda, "semente": s, "intercepto": b0, "soma_pesos": c.sum(), **dict(zip(pal, c))})
lime_df = pd.DataFrame(linhas)
padrao = lime_df[lime_df.banda == 25]

res = pd.DataFrame({"palavra": pal, "shapley_exato": phi, "mqp_kernel_shapley": beta_sh[1:],
                    "lime_padrao_media": padrao[pal].mean().values, "lime_padrao_dp": padrao[pal].std(ddof=1).values,
                    **{f"lime_banda{b}_media": lime_df[lime_df.banda == b][pal].mean().values for b in BANDAS if b != 25}})
print(f"frase: {FRASE!r} | f(x) = {fx:.4f} | f(vazio) = {base:.4f} | f(x) - f(vazio) = {fx - base:.4f} | limiar = {linha.limiar:.4f}")
print(res.round(4).to_string(index=False))
print(f"\nsoma Shapley exato = {phi.sum():.4f} | soma MQP kernel Shapley = {beta_sh[1:].sum():.4f} "
      f"(intercepto {beta_sh[0]:.4f}) | diferença máx. Shapley x MQP = {np.abs(phi - beta_sh[1:]).max():.2e}")
for b in BANDAS:
    d = lime_df[lime_df.banda == b]
    print(f"LIME banda {b}: soma dos pesos = {d.soma_pesos.mean():.4f} (dp {d.soma_pesos.std(ddof=1):.4f}); "
          f"intercepto = {d.intercepto.mean():.4f}; sinais = {dict(zip(pal, np.sign(d[pal].mean().values).astype(int)))}")
saida = RESULTADOS / "explicabilidade" / "v5"; saida.mkdir(parents=True, exist_ok=True)
nome = FRASE.replace(" ", "_")
res.assign(frase=FRASE, fx=fx, base=base).to_csv(saida / f"T3_exemplo_a_mao_{nome}.csv", index=False)
lime_df.to_csv(saida / f"T3_lime_bandas_sementes_{nome}.csv", index=False)
