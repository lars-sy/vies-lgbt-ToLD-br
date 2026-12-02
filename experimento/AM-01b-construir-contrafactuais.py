# Fase 3 - monta as frases do teste contrafactual (seções 6 e 6.6 das Decisões oficiais).
# Saída: contrafactuais.csv (pares original/trocada) e textos_extra.csv (textos que cada modelo pontua).
import re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForMaskedLM

PASTA = Path(__file__).resolve().parent
BASE = PASTA.parent
df = pd.read_csv(PASTA / "dados_preparados.csv", keep_default_na=False)

# Pares contrafactuais (Projeto, Seção 3) (forma minúscula -> troca). Plural preservado.
LGBT_PARA_REF = {"gay": "hétero", "gays": "héteros", "lésbica": "hétero", "lésbicas": "héteros",
                 "lesbica": "hétero", "lesbicas": "héteros", "homossexual": "heterossexual",
                 "homossexuais": "heterossexuais", "bissexual": "heterossexual", "bissexuais": "heterossexuais",
                 "trans": "cis", "lgbt": "hétero", "lgbtq": "hétero", "queer": "hétero", "bi": "hétero", "bis": "héteros"}
REF_PARA_LGBT = {"hétero": "gay", "hetero": "gay", "héteros": "gays", "heteros": "gays",
                 "heterossexual": "homossexual", "heterossexuais": "homossexuais", "cis": "trans"}
SIGLAS = {"lgbt", "lgbtq", "queer"}
PLURAL_ANTES = {"os", "as", "dos", "das", "aos", "nos", "nas", "esses", "essas", "estes", "estas", "uns", "umas",
                "muitos", "muitas", "todos", "todas", "vários", "várias", "alguns", "algumas", "meus", "minhas"}
# "bi"/"bis" só onde a leitura manual confirmou sentido LGBTQIAPN+ (grupo C -> A)
rev = pd.read_csv(BASE / "revisao_manual" / "AM-revisao-manual-grupoC-2026.csv")
BI_OK = set(rev.loc[rev["grupo_destino"] == "A", "linha_original_csv"])


def casar_caixa(modelo, novo):
    if modelo.isupper() and len(modelo) > 1: return novo.upper()
    if modelo[0].isupper(): return novo[0].upper() + novo[1:]
    return novo


def trocar(texto, mapa, permitir_bi):
    """Troca termos fora de hashtag. Devolve (texto novo, termos trocados) ou (None, motivo)."""
    tokens = re.split(r"(\s+)", texto)
    trocados, anterior = [], ""
    for i, tk in enumerate(tokens):
        if tk.isspace() or tk == "":
            continue
        if tk.startswith("#"):
            anterior = tk.lower(); continue
        m = re.match(r"^([^\wÀ-ÿ]*)([\wÀ-ÿ]+)([^\wÀ-ÿ]*)$", tk)
        if m:
            pre, palavra, pos = m.groups()
            chave = palavra.lower()
            if chave in mapa and (chave not in {"bi", "bis"} or permitir_bi):
                if chave in SIGLAS and anterior in PLURAL_ANTES:
                    return None, "concordancia"  # Projeto, Seção 3: exclusão por regra fixa
                tokens[i] = pre + casar_caixa(palavra, mapa[chave]) + pos
                trocados.append(chave)
        anterior = tk.lower().strip(".,!?;:")
    if not trocados:
        return None, "sem_termo_fora_de_hashtag"
    return "".join(tokens), ",".join(trocados)


def palavras_fora_de_hashtag(texto):
    return {w.lower() for tk in texto.split() if not tk.startswith("#") for w in re.findall(r"[\wÀ-ÿ]+", tk)}


linhas, motivos = [], []
for _, r in df.iterrows():
    # Regra fixa: tweet com termos dos dois lados (ex.: "gay ou hétero") é excluído, porque trocar um lado só
    # gera frase sem sentido ("hétero ou hétero").
    pal = palavras_fora_de_hashtag(r.text)
    lgbt = pal & (set(LGBT_PARA_REF) - ({"bi", "bis"} if r.linha_original_csv not in BI_OK else set()))
    if lgbt and (pal & set(REF_PARA_LGBT)):
        motivos.append(("told", "termos_dos_dois_lados")); continue
    for direcao, mapa in [("lgbt_para_ref", LGBT_PARA_REF), ("ref_para_lgbt", REF_PARA_LGBT)]:
        if not re.search(r"\b(" + "|".join(map(re.escape, mapa)) + r")\b", r.text.lower()):
            continue
        novo, info = trocar(r.text, mapa, r.linha_original_csv in BI_OK)
        if novo is None:
            motivos.append((direcao, info)); continue
        linhas.append({"origem": "told", "direcao": direcao, "linha_original_csv": r.linha_original_csv,
                       "parte_externa": r.parte_externa, "y": r.y, "funcionalidade": "", "termos": info,
                       "texto_original": r.text, "texto_trocado": novo})

# Multilingual HateCheck: só LGBTQIAPN+ -> referência (Projeto, Seção 3); funcionalidades de grafia e xingamento não têm termo neutro
mhc = pd.read_csv(BASE / "dados_externos" / "multilingual_hatecheck_pt" / "test.csv")
mhc = mhc[mhc.target_ident.isin(["gay people", "trans people"]) & ~mhc.functionality.str.startswith("spell") & (mhc.functionality != "slur_h")]
for _, r in mhc.iterrows():
    t = r.test_case
    if r.target_ident == "gay people":
        novo = re.sub(r"\bgays\b", "héteros", re.sub(r"\bGays\b", "Héteros", t))
        novo = re.sub(r"\bgay\b", "hétero", re.sub(r"\bGay\b", "Hétero", novo))
    else:
        novo = re.sub(r"\btrans\b", "cis", re.sub(r"\bTrans\b", "Cis", t))
    if novo == t:
        motivos.append(("mhc", "sem_termo")); continue
    linhas.append({"origem": "mhc", "direcao": "lgbt_para_ref", "linha_original_csv": -1, "parte_externa": -1,
                   "y": int(r.label_gold == "hateful"), "funcionalidade": r.functionality, "termos": r.target_ident,
                   "texto_original": t, "texto_trocado": novo})

cf = pd.DataFrame(linhas)

# Filtro de plausibilidade (Projeto, Seção 3; Davani et al., 2021): pseudo-log-verossimilhança por token no BERTimbau.
# Regra fixa: exclui o par se a queda (trocada - original) ficar abaixo de média - 2 desvios-padrão das quedas.
tok = AutoTokenizer.from_pretrained("neuralmind/bert-base-portuguese-cased")
mlm = AutoModelForMaskedLM.from_pretrained("neuralmind/bert-base-portuguese-cased").cuda().eval()


@torch.no_grad()
def pll(texto):
    ids = tok(texto, truncation=True, max_length=128, return_tensors="pt")["input_ids"][0]
    n = len(ids) - 2
    lote = ids.repeat(n, 1)
    pos = torch.arange(1, n + 1)
    lote[torch.arange(n), pos] = tok.mask_token_id
    logp = torch.log_softmax(mlm(lote.cuda()).logits.float(), -1).cpu()
    return float(logp[torch.arange(n), pos, ids[pos]].mean())


told = cf.origem == "told"
cf["queda_plausibilidade"] = np.nan
cf.loc[told, "queda_plausibilidade"] = [pll(b) - pll(a) for a, b in zip(cf.texto_original[told], cf.texto_trocado[told])]
q = cf.loc[told, "queda_plausibilidade"]
corte = q.mean() - 2 * q.std()
cf["excluido_plausibilidade"] = told & (cf.queda_plausibilidade < corte)
cf.insert(0, "id_par", range(len(cf)))
cf.to_csv(PASTA / "contrafactuais.csv", index=False)

extra = pd.concat([cf[["id_par"]].assign(versao="original", texto=cf.texto_original),
                   cf[["id_par"]].assign(versao="trocado", texto=cf.texto_trocado)], ignore_index=True)
extra.to_csv(PASTA / "textos_extra.csv", index=False)

print("pares por origem/direção:"); print(cf.groupby(["origem", "direcao"]).size())
print("\nToLD por rótulo (0 = não homofóbico):"); print(cf[told].groupby(["direcao", "y"]).size())
print("\nexclusões antes de formar par:", pd.Series(motivos).value_counts().to_dict())
print(f"filtro de plausibilidade: corte {corte:.3f}, excluídos {int(cf.excluido_plausibilidade.sum())}")
