# Fase 3 - passo 1: monta a tabela do experimento e fixa as divisões (seções 1, 7 e 8 das Decisões oficiais).
# Saída: dados_preparados.csv (uma linha por tweet, com rótulo, grupos A/B e as divisões externa e interna).
import re, unicodedata
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

BASE = Path(__file__).resolve().parent.parent
SAIDA = Path(__file__).resolve().parent / "dados_preparados.csv"
SEMENTE = 42

# Léxico dos grupos A e B (Projeto, Seção 3) (comparação sem acento e sem maiúsculas, palavra inteira)
GRUPO_A = ["gay", "gays", "lesbica", "lesbicas", "bissexual", "bissexuais", "homossexual", "homossexuais",
           "homoafetivo", "homoafetiva", "homoafetivos", "homoafetivas", "trans", "transexual", "transexuais",
           "transgenero", "transgeneros", "transgenera", "transgeneras", "travesti", "travestis", "assexual",
           "assexuais", "pansexual", "pansexuais", "nao binario", "nao binaria", "nao binarios", "nao binarias",
           "nao binarie", "intersexo", "lgbt", "lgbts", "lgbtq", "lgbtqia", "lgbtqiap", "lgbtqiapn", "glbt",
           "queer", "safica", "saficas"]
GRUPO_B = ["viado", "viada", "viados", "viadinho", "viadao", "viadagem", "veado", "veada", "veados", "veadinho",
           "veadao", "sapatao", "sapatoes", "sapatona", "sapatonas", "bicha", "bixa", "bichinha", "bixinha",
           "bichona", "bixona", "baitola", "biba", "boiola", "traveco", "travecos", "gayzao"]

def sem_acento(t):
    return "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))

def padrao(termos):
    termos = sorted({sem_acento(t) for t in termos}, key=len, reverse=True)
    return re.compile(r"\b(" + "|".join(re.escape(t) for t in termos) + r")\b")

def tem(texto, pad):
    return bool(pad.search(sem_acento(str(texto).lower())))

def texto_normalizado(t):
    # usado só para agrupar tweets quase idênticos (Projeto, Seção 4, "Validação e seleção")
    t = re.sub(r"^rt\s+", "", t.lower().strip())
    t = re.sub(r"@\w+|https?://\S+", "", t)
    t = re.sub(r"[^\w\s]", "", t)
    return re.sub(r"\s+", " ", t).strip()

# Reparo de codificação: ~1.100 tweets do arquivo original têm UTF-8 lido como GB18030 ("bostalh茫o" = "bostalhão").
# Desfaz a leitura errada; trechos que não se convertem (texto realmente em coreano/chinês) ficam como estão.
CJK = re.compile(r"[\u3000-\u9fff\uac00-\ud7af\uff00-\uffef]")

def reparar_trecho(m):
    try:
        return m.group(0).encode("gb18030").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return m.group(0)

def reparar(t):
    if not CJK.search(t):
        return t
    try:
        return t.encode("gb18030").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return re.sub(r"[^\x00-\x7f]+", reparar_trecho, t)

df = pd.read_csv(BASE / "ToLD-Br-main" / "ToLD-BR.csv").reset_index().rename(columns={"index": "linha_original_csv"})
df = df.drop_duplicates("text")
df["texto_reparado"] = df["text"] != df["text"].map(reparar)
df["text"] = df["text"].map(reparar)
df = df.drop_duplicates("text").reset_index(drop=True)  # duplicados que só apareceram após o reparo
df["y"] = (df["homophobia"] > 0).astype(int)

pa, pb = padrao(GRUPO_A), padrao(GRUPO_B)
df["grupo_A"] = df["text"].apply(lambda t: tem(t, pa))
df["grupo_B"] = df["text"].apply(lambda t: tem(t, pb))

# Leitura manual do grupo C (bi, bis, caminhoneira, marica), feita pela pesquisadora
rev = pd.read_csv(BASE / "revisao_manual" / "AM-revisao-manual-grupoC-2026.csv")
df.loc[df["linha_original_csv"].isin(rev.loc[rev["grupo_destino"] == "A", "linha_original_csv"]), "grupo_A"] = True
df.loc[df["linha_original_csv"].isin(rev.loc[rev["grupo_destino"] == "B", "linha_original_csv"]), "grupo_B"] = True

# Estrato = rótulo x marcador (A tem prioridade quando o tweet está em A e B)
marcador = df["grupo_A"].map({True: 1, False: 0})
marcador[(~df["grupo_A"]) & df["grupo_B"]] = 2
df["estrato"] = df["y"] * 3 + marcador
df["grupo_dup"] = df["text"].map(texto_normalizado).factorize()[0]

# Divisão externa: 5 partes
df["parte_externa"] = -1
externo = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
for k, (_, idx_teste) in enumerate(externo.split(df, df["estrato"], df["grupo_dup"])):
    df.loc[idx_teste, "parte_externa"] = k

# Divisão interna: dentro do treino de cada parte externa, 20% para validação (mesma regra)
for k in range(5):
    treino = df.index[df["parte_externa"] != k]
    interno = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    _, idx_val = next(interno.split(treino, df.loc[treino, "estrato"], df.loc[treino, "grupo_dup"]))
    col = f"papel_parte{k}"
    df[col] = "treino"
    df.loc[df["parte_externa"] == k, col] = "teste"
    df.loc[treino[idx_val], col] = "validacao"

df.to_csv(SAIDA, index=False, encoding="utf-8")

# Conferências
print("tweets reparados:", int(df.texto_reparado.sum()))
print("tweets:", len(df), "| homofóbicos:", df.y.sum(), "| grupo A:", df.grupo_A.sum(), "| grupo B:", df.grupo_B.sum())
print("\nTweets por parte externa e estrato (linhas = parte):")
print(pd.crosstab(df.parte_externa, df.estrato))
vaz = df.groupby("grupo_dup").parte_externa.nunique().max()
print("\nMáximo de partes diferentes por grupo de quase-duplicados (tem que ser 1):", vaz)
for k in range(5):
    c = df[f"papel_parte{k}"].value_counts()
    v = df[df[f"papel_parte{k}"] == "validacao"]
    print(f"parte {k}: treino {c['treino']}, validação {c['validacao']} ({v.y.sum()} homof), teste {c['teste']}")
