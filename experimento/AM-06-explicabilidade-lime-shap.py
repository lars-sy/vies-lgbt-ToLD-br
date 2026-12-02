# Artigo Individual (tutorial LIME/SHAP): explica os erros que o Projeto encontrou.
# SHAP = Kernel SHAP sobre a mesma representação do LIME (presença de palavra).
# Casos por parte externa: falso positivo do grupo A, falso positivo do grupo B, falso negativo sem marcador,
# verdadeiro positivo do grupo A e pares contrafactuais do ToLD-Br. Mesmo modelo e limiar escolhidos no Projeto.
# v5 (02/12/2026): 5.000 amostras (padrão do LIME), remoção por apagar ou por token de máscara (Hase et al., 2021),
# fidelidade medida com as duas remoções, em k fixo e em proporções (DeYoung et al., 2020), e pesos completos salvos.
# Uso: python AM-06-explicabilidade-lime-shap.py MODELO [--remocao apagar|mascara] [--categorias FP_grupoA,FP_grupoB]
#      (v4 = --amostras 2000 --saida explicabilidade)
import sys, time, json, argparse, math
import numpy as np
import pandas as pd
import shap
from lime.lime_text import LimeTextExplainer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from comum import carregar, SEMENTE, PASTA, RESULTADOS

ap = argparse.ArgumentParser()
ap.add_argument("modelo", nargs="?", default="regressao_logistica")
ap.add_argument("--amostras", type=int, default=5000)
ap.add_argument("--remocao", choices=["apagar", "mascara"], default="apagar")
ap.add_argument("--categorias", default="")
ap.add_argument("--saida", default="")
ARGS = ap.parse_args()
MODELO = ARGS.modelo
N_AMOSTRAS = ARGS.amostras   # perturbações do LIME e avaliações do SHAP por texto
REMOCAO = ARGS.remocao       # como a explicação remove a palavra
CATEGORIAS = [c for c in ARGS.categorias.split(",") if c]
if MODELO == "regressao_logistica" and REMOCAO == "mascara":
    sys.exit("Na RL com TF-IDF a máscara vira palavra desconhecida, o que equivale a apagar.")
TOPK = 5
SAIDA = RESULTADOS / (ARGS.saida or ("explicabilidade/v5" + ("_mascara" if REMOCAO == "mascara" else "")))
SAIDA.mkdir(parents=True, exist_ok=True)
MASCARA = {"t": None}   # token de máscara do modelo explicado (definido ao carregar o modelo)

df = carregar()
pred = pd.read_csv(RESULTADOS / f"predicoes_{MODELO}.csv")
df = df.merge(pred[["linha_original_csv", "escore", "limiar", "predicao"]], on="linha_original_csv")
esc = pd.read_csv(RESULTADOS / f"escolhas_{MODELO}.csv")
ctf = pd.read_csv(PASTA / "contrafactuais.csv")
ctf = ctf[(ctf.origem == "told") & (~ctf.excluido_plausibilidade)]


def modelo_da_parte(k):
    """Refaz o modelo escolhido no Projeto para a parte k (mesma configuração, mesma semente)."""
    if MODELO != "regressao_logistica":
        return modelo_transformer(k)
    linha = esc[esc.parte == k].iloc[0]
    tr = (df[f"papel_parte{k}"] == "treino").values
    vet = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)
    X = vet.fit_transform(df.text[tr])
    peso = None if pd.isna(linha.peso_classe) or linha.peso_classe == "" else linha.peso_classe
    m = LogisticRegression(C=float(linha.C), class_weight=peso, max_iter=5000, random_state=SEMENTE).fit(X, df.y[tr])
    def prob(textos):
        p1 = m.predict_proba(vet.transform(list(textos)))[:, 1]
        return np.column_stack([1 - p1, p1])
    return prob, float(linha.limiar)


def modelo_transformer(k):
    """Retreina o modelo de linguagem da parte k com a taxa e a época escolhidas (semente 42), como no AM-03."""
    import importlib.util, os, torch
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup
    spec = importlib.util.spec_from_file_location("am03", PASTA / "AM-03-modelos-linguagem.py")
    am03 = importlib.util.module_from_spec(spec); spec.loader.exec_module(am03)
    linha = esc[esc.parte == k].iloc[0]
    taxa, ultima = float(linha.taxa), int(linha.epoca)
    caminho = am03.MODELOS[MODELO]
    pasta_salva = RESULTADOS / "modelos_explicados" / f"{MODELO}_parte{k}"
    if (pasta_salva / "config.json").exists():   # usa o mesmo modelo já explicado (v3), sem retreinar
        tok = am03.carregar_tokenizador(MODELO, caminho)
        MASCARA["t"] = tok.mask_token
        modelo = AutoModelForSequenceClassification.from_pretrained(pasta_salva).cuda().eval()
        return _prob_de(modelo, tok, am03, torch), float(linha.limiar)
    tok = am03.carregar_tokenizador(MODELO, caminho)
    col = DataCollatorWithPadding(tok)
    tr = np.where(df[f"papel_parte{k}"] == "treino")[0]
    dados = am03.preparar(tok, df.text.values[tr], df.y.values[tr])
    am03.fixar_semente(SEMENTE)
    modelo = AutoModelForSequenceClassification.from_pretrained(caminho, num_labels=2).cuda()
    g = torch.Generator().manual_seed(SEMENTE)
    dl_tr = DataLoader(dados, batch_size=am03.LOTE, shuffle=True, collate_fn=col, generator=g)
    sem_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    grupos = [{"params": [p for n, p in modelo.named_parameters() if not any(s in n for s in sem_decay)], "weight_decay": 0.01},
              {"params": [p for n, p in modelo.named_parameters() if any(s in n for s in sem_decay)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(grupos, lr=taxa)
    total = am03.EPOCAS * len(dl_tr)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    for ep in range(1, ultima + 1):
        modelo.train()
        for lote in dl_tr:
            lote = {a: v.cuda() for a, v in lote.items()}
            modelo(**lote).loss.backward(); opt.step(); sch.step(); opt.zero_grad()
    modelo.eval()
    pasta_modelo = RESULTADOS / "modelos_explicados" / f"{MODELO}_parte{k}"
    pasta_modelo.mkdir(parents=True, exist_ok=True)
    modelo.save_pretrained(pasta_modelo); tok.save_pretrained(pasta_modelo)

    @torch.no_grad()
    def prob(textos):
        textos = [t if t.strip() else "." for t in textos]
        out = []
        for i in range(0, len(textos), 256):
            enc = tok(textos[i:i + 256], truncation=True, max_length=am03.MAXLEN, padding=True, return_tensors="pt")
            enc = {a: v.cuda() for a, v in enc.items()}
            out.append(torch.softmax(modelo(**enc).logits.float(), -1)[:, 1].cpu())
        p1 = torch.cat(out).numpy()
        return np.column_stack([1 - p1, p1])
    return prob, float(linha.limiar)


def _prob_de(modelo, tok, am03, torch):
    @torch.no_grad()
    def prob(textos):
        textos = [t if t.strip() else "." for t in textos]
        out = []
        for i in range(0, len(textos), 256):
            enc = tok(textos[i:i + 256], truncation=True, max_length=am03.MAXLEN, padding=True, return_tensors="pt")
            enc = {a: v.cuda() for a, v in enc.items()}
            out.append(torch.softmax(modelo(**enc).logits.float(), -1)[:, 1].cpu())
        p1 = torch.cat(out).numpy()
        return np.column_stack([1 - p1, p1])
    return prob


def escolher_casos(k, prob, lim):
    """Casos escolhidos pelos erros do PRÓPRIO modelo explicado (fidelidade)."""
    te = df[(df.parte_externa == k)].copy()
    te["escore_projeto"], te["predicao_projeto"] = te.escore, te.predicao
    te["escore"] = prob(te.text.tolist())[:, 1]
    te["predicao"] = (te.escore >= lim).astype(int)
    concord.append(te[["linha_original_csv", "escore_projeto", "predicao_projeto", "escore", "predicao", "y"]])
    semA = ~te.grupo_A & ~te.grupo_B
    cats = {
        # TODOS os casos de cada categoria (sem seleção pelos maiores escores)
        "FP_grupoA": te[te.grupo_A & (te.y == 0) & (te.predicao == 1)],
        "FP_grupoB": te[te.grupo_B & (te.y == 0) & (te.predicao == 1)],
        "FN_sem_marcador": te[semA & (te.y == 1) & (te.predicao == 0)],
        "VP_grupoA": te[te.grupo_A & (te.y == 1) & (te.predicao == 1)],
    }
    out = []
    for cat, d in cats.items():
        if CATEGORIAS and cat not in CATEGORIAS:
            continue
        for _, r in d.iterrows():
            out.append({"categoria": cat, "linha_original_csv": r.linha_original_csv, "texto": r.text, "y": r.y})
    for _, r in (ctf[ctf.parte_externa == k] if not CATEGORIAS else ctf.iloc[0:0]).iterrows():
        out.append({"categoria": f"contrafactual_{r.direcao}_original", "linha_original_csv": r.linha_original_csv,
                    "texto": r.texto_original, "y": r.y, "id_par": r.id_par})
        out.append({"categoria": f"contrafactual_{r.direcao}_trocado", "linha_original_csv": r.linha_original_csv,
                    "texto": r.texto_trocado, "y": r.y, "id_par": r.id_par})
    return out


def _ativar_mascara_no_lime(mascara):
    """Mantém a representação do LIME (bow=True: uma variável por palavra, todas as ocorrências juntas),
    mas troca cada ocorrência removida pelo token de máscara em vez de apagá-la."""
    import lime.lime_text as lt
    def inverse_removing(self, words_to_remove):
        manter = np.ones(self.as_np.shape[0], dtype="bool")
        manter[self._IndexedString__get_idxs(words_to_remove)] = False
        return "".join(self.as_list[i] if manter[i] else mascara for i in range(manter.shape[0]))
    lt.IndexedString.inverse_removing = inverse_removing


def lime_pesos(prob, texto, semente):
    if REMOCAO == "mascara":
        _ativar_mascara_no_lime(MASCARA["t"])
    exp = LimeTextExplainer(class_names=["nao", "homofobico"], random_state=semente, bow=True)
    e = exp.explain_instance(texto, prob, num_features=1000, num_samples=N_AMOSTRAS, labels=(1,))
    return dict(e.as_list(label=1))


def shap_pesos(prob, texto):
    """Kernel SHAP (Lundberg e Lee, 2017, Teorema 2) com a MESMA representação do LIME (bow=True):
    cada palavra distinta é uma variável; 0 = todas as ocorrências da palavra removidas (como no LIME).
    Assim LIME e SHAP diferem só no kernel/peso das amostras e na regularização."""
    import re
    palavras = list(dict.fromkeys(w.lower() for w in re.split(r"\W+", texto) if w))
    tokens = re.split(r"(\W+)", texto)   # mantém separadores para remontar o texto
    def remonta(z):
        manter = {w for w, b in zip(palavras, z) if b}
        return _remonta(texto, manter, REMOCAO)
    def f(Z):
        return prob([remonta(z) for z in Z])[:, 1]
    M = len(palavras)
    ex = shap.KernelExplainer(f, np.zeros((1, M)))
    v = ex.shap_values(np.ones((1, M)), nsamples=min(N_AMOSTRAS, 2 ** M + 2), silent=True)
    v = np.asarray(v).reshape(-1)
    return {w: float(x) for w, x in zip(palavras, v)}, float(np.asarray(ex.expected_value).reshape(-1)[0])


KS = [1, 2, 3, 5]
def _remonta(texto, manter, remocao="apagar"):
    """Remonta o texto mantendo só as palavras em `manter`; as demais são apagadas ou viram o token de máscara."""
    import re
    tokens = re.split(r"(\W+)", texto)
    if remocao == "mascara":
        return "".join(MASCARA["t"] if (t and re.fullmatch(r"\w+", t) and t.lower() not in manter) else t for t in tokens)
    return "".join(t for t in tokens if not (t and re.fullmatch(r"\w+", t) and t.lower() not in manter))


PROPORCOES = [0.05, 0.10, 0.20, 0.50]   # DeYoung et al. (2020); Hase et al. (2021)
REMOCOES_METRICA = ["apagar"] if MODELO == "regressao_logistica" else ["apagar", "mascara"]


def fidelidade(prob, texto, pesos, rng):
    """Comprehensiveness e sufficiency no escore da classe LGBTQ+fobia, com a palavra removida apagando-a ou
    trocando-a pelo token de máscara (remoção da MÉTRICA, independente da remoção da explicação; Covert et al., 2021, 10.2).
    Duas grades: k fixo = 1, 2, 3, 5 palavras (limitado a M) e proporções 5, 10, 20, 50% das palavras (ceil),
    como em DeYoung et al. (2020). Ordem = maior contribuição para a classe 1 primeiro.
    Linha de base: a mesma conta com 5 ordens aleatórias."""
    import re
    palavras = list(dict.fromkeys(w.lower() for w in re.split(r"\W+", texto) if w))
    M = len(palavras)
    fx = float(prob([texto])[0, 1])
    grades = {"k": sorted({min(k, M) for k in KS}), "prop": sorted({max(1, math.ceil(q * M)) for q in PROPORCOES})}
    def aopc(ordem, rem):
        out = {}
        for nome, ks in grades.items():
            trocas = []
            for k in ks:
                top = set(ordem[:k])
                trocas.append((_remonta(texto, set(palavras) - top, rem), _remonta(texto, top, rem)))
            esc = prob([t for par in trocas for t in par])[:, 1]
            out[f"comp_{nome}"] = float(np.mean([fx - esc[2 * i] for i in range(len(ks))]))
            out[f"suf_{nome}"] = float(np.mean([fx - esc[2 * i + 1] for i in range(len(ks))]))
        return out
    ordem = sorted(palavras, key=lambda w: -pesos.get(w, 0.0))
    ordens_aleat = [list(rng.permutation(palavras)) for _ in range(5)]
    res = {}
    for rem in REMOCOES_METRICA:
        for chave, v in aopc(ordem, rem).items():
            res[f"{chave}_{rem}"] = v
        rnd = [aopc(o, rem) for o in ordens_aleat]
        for chave in rnd[0]:
            res[f"{chave}_{rem}_aleatorio"] = float(np.mean([x[chave] for x in rnd]))
    return res, M


def topk(p, k=TOPK):
    return [w for w, _ in sorted(p.items(), key=lambda x: -abs(x[1]))[:k]]


rng_fid = np.random.default_rng(SEMENTE)
linhas = []
dif_max = [0.0]
concord = []      # escores do modelo explicado x do Projeto em todo o teste   # diferença máxima entre o escore refeito e o salvo no Projeto (GPU não é bit a bit determinística)
t0 = time.time()
for k in range(5):
    prob, lim = modelo_da_parte(k)
    for c in escolher_casos(k, prob, lim):
        p = float(prob([c["texto"]])[0, 1])
        if MODELO == "regressao_logistica" and not c["categoria"].startswith("contrafactual"):
            salvo = float(df.loc[df.linha_original_csv == c["linha_original_csv"], "escore"].iloc[0])
            assert abs(p - salvo) < 1e-6, (p, salvo)   # na RL o modelo refeito é idêntico ao do Projeto
        l1 = lime_pesos(prob, c["texto"], 1)
        l2 = lime_pesos(prob, c["texto"], 2)       # outra semente: estabilidade do LIME
        np.random.seed(1); s, base = shap_pesos(prob, c["texto"])
        np.random.seed(2); s2, _ = shap_pesos(prob, c["texto"])
        l1n = {w.lower(): v for w, v in l1.items()}
        l2n = {w.lower(): v for w, v in l2.items()}
        fl, M = fidelidade(prob, c["texto"], l1n, rng_fid)
        fs, _ = fidelidade(prob, c["texto"], s, rng_fid)
        linhas.append({**c, "parte": k, "modelo": MODELO, "escore": p, "limiar": lim, "decisao": int(p >= lim),
                       "shap_base": base, "shap_soma": base + sum(s.values()),
                       "remocao_explicacao": REMOCAO, "n_amostras": N_AMOSTRAS,
                       "lime_top": "|".join(topk(l1n)), "lime_top_semente2": "|".join(topk(l2n)),
                       "shap_top": "|".join(topk(s)), "shap_top_semente2": "|".join(topk(s2)),
                       "estabilidade_top5_shap": len(set(topk(s)) & set(topk(s2))) / TOPK,
                       "concordancia_top5_lime_shap": len(set(topk(l1n)) & set(topk(s))) / TOPK,
                       "estabilidade_top5_lime": len(set(topk(l1n)) & set(topk(l2n))) / TOPK,
                       "n_palavras": M, "shap_exato": int(2 ** M + 2 <= N_AMOSTRAS),
                       **{f"lime_{a}": v for a, v in fl.items()}, **{f"shap_{a}": v for a, v in fs.items()},
                       "lime_pesos": json.dumps(l1n, ensure_ascii=False), "lime_pesos_semente2": json.dumps(l2n, ensure_ascii=False),
                       "shap_pesos": json.dumps(s, ensure_ascii=False), "shap_pesos_semente2": json.dumps(s2, ensure_ascii=False)})
    print(f"parte {k}: {len(linhas)} explicações acumuladas ({time.time()-t0:.0f}s)", flush=True)

res = pd.DataFrame(linhas)
res.to_csv(SAIDA / f"explicacoes_{MODELO}.csv", index=False)
col_fid = [c for c in res.columns if c.startswith(("lime_comp", "lime_suf", "shap_comp", "shap_suf"))]
resumo = res.groupby("categoria").agg(
    n=("texto", "size"), escore_medio=("escore", "mean"),
    concordancia_lime_shap=("concordancia_top5_lime_shap", "mean"), estabilidade_lime=("estabilidade_top5_lime", "mean"),
    estabilidade_shap=("estabilidade_top5_shap", "mean"), shap_exato=("shap_exato", "mean"),
    **{c: (c, "mean") for c in col_fid})
resumo.to_csv(SAIDA / f"resumo_explicacoes_{MODELO}.csv")
print(resumo.round(3).to_string())
from sklearn.metrics import f1_score, roc_auc_score
cc = pd.concat(concord)
cc.to_csv(SAIDA / f"concordancia_com_projeto_{MODELO}.csv", index=False)
info = {"modelo": MODELO, "n": len(cc), "decisao_igual": float((cc.predicao == cc.predicao_projeto).mean()),
        "dif_escore_mediana": float((cc.escore - cc.escore_projeto).abs().median()),
        "dif_escore_max": float((cc.escore - cc.escore_projeto).abs().max()),
        "f1_explicado": float(f1_score(cc.y, cc.predicao)), "f1_projeto": float(f1_score(cc.y, cc.predicao_projeto)),
        "roc_explicado_global": float(roc_auc_score(cc.y, cc.escore))}
json.dump(info, open(SAIDA / f"concordancia_com_projeto_{MODELO}.json", "w"), indent=1)
print("concordância com o Projeto (teste inteiro):", info)
print(f"fim {time.time()-t0:.0f}s")
