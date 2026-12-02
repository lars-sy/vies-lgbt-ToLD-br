# Fase 3 - ajuste fino dos modelos de linguagem (Projeto, Seção 4, "Algoritmos"), validação aninhada (Projeto, Seção 4, "Validação e seleção").
# Uso: python AM-03-modelos-linguagem.py <modelo> [--partes 0,1] [--rapido] [--semente S]
#   --semente S (S != 42): repete a configuração (taxa e época) escolhida com a semente 42 em cada parte,
#   trocando só a semente (protocolo de D'Amour et al., 2022); grava com sufixo _sementeS.
#   modelo: bertimbau | bertweetbr | bertabaporu | bertimbau_tapt
import argparse, json, random, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding,
                          get_linear_schedule_with_warmup)
from comum import carregar, melhor_limiar, f1_no_limiar, pr_auc, roc_auc, salvar_predicoes, RESULTADOS, SEMENTE, PASTA

MODELOS = {
    "bertimbau": "neuralmind/bert-base-portuguese-cased",
    "bertweetbr": "melll-uff/bertweetbr",
    "bertabaporu": "pablocosta/bertabaporu-base-uncased",
    "bertimbau_tapt": None,  # pasta do pré-treino adicional de cada parte (AM-04)
}
TAXAS = [2e-5, 3e-5, 5e-5]
EPOCAS, LOTE, MAXLEN = 4, 32, 128

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def fixar_semente(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def carregar_tokenizador(nome, caminho):
    if nome == "bertweetbr":
        from emoji import demojize
        tok = AutoTokenizer.from_pretrained(caminho, normalization=True)
        tok.demojizer = lambda x: demojize(x, language="pt")  # conforme o cartão do modelo
        return tok
    return AutoTokenizer.from_pretrained(caminho)


def preparar(tok, textos, rotulos):
    enc = tok(list(textos), truncation=True, max_length=MAXLEN)
    return [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i], "labels": int(rotulos[i])}
            for i in range(len(textos))]


@torch.no_grad()
def escorar(modelo, carregador):
    modelo.eval(); saida = []
    for lote in carregador:
        lote = {k: v.cuda() for k, v in lote.items() if k != "labels"}
        saida.append(torch.softmax(modelo(**lote).logits.float(), -1)[:, 1].cpu())
    return torch.cat(saida).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modelo", choices=MODELOS)
    ap.add_argument("--partes", default="0,1,2,3,4")
    ap.add_argument("--rapido", action="store_true", help="teste de fumaça com poucos dados")
    ap.add_argument("--semente", type=int, default=SEMENTE)
    a = ap.parse_args()
    sem = a.semente
    rotulo = a.modelo if sem == SEMENTE else f"{a.modelo}_semente{sem}"
    fixa = None
    if sem != SEMENTE:  # configuração já escolhida com a semente 42
        fixa = pd.read_csv(RESULTADOS / f"escolhas_{a.modelo}.csv").set_index("parte")

    df = carregar()
    escores = np.full(len(df), np.nan)
    limiares, escolhas = {}, []
    partes = [int(p) for p in a.partes.split(",")]

    for k in partes:
        pronto = RESULTADOS / "partes" / f"{rotulo}_parte{k}.json"
        if not a.rapido and pronto.exists():
            r = json.load(open(pronto))
            escores[np.array(r["idx_teste"])] = r["escores_teste"]
            limiares[k] = r["escolha"]["limiar"]; escolhas.append(r["escolha"])
            print(f"[{a.modelo}] parte {k} já pronta, pulando", flush=True); continue
        caminho = MODELOS[a.modelo] or str(RESULTADOS / "tapt" / f"parte{k}")
        tok = carregar_tokenizador(a.modelo, caminho)
        col = DataCollatorWithPadding(tok)
        papel = df[f"papel_parte{k}"]
        idx = {p: np.where(papel == p)[0] for p in ["treino", "validacao", "teste"]}
        if a.rapido:
            idx = {p: v[:400] for p, v in idx.items()}
        dados = {p: preparar(tok, df.text.values[v], df.y.values[v]) for p, v in idx.items()}
        yva, yte = df.y.values[idx["validacao"]], df.y.values[idx["teste"]]
        dl_va = DataLoader(dados["validacao"], batch_size=128, collate_fn=col)
        dl_te = DataLoader(dados["teste"], batch_size=128, collate_fn=col)
        # Textos do teste contrafactual (AM-01b): pontuados pelo mesmo modelo escolhido para esta parte
        extra = pd.read_csv(PASTA / "textos_extra.csv")
        if a.rapido:
            extra = extra.head(64)
        dl_ex = DataLoader(preparar(tok, extra.texto.values, np.zeros(len(extra), int)), batch_size=128, collate_fn=col)

        melhor = None
        taxas = TAXAS if fixa is None else [float(fixa.loc[k, "taxa"])]
        ultima = EPOCAS if fixa is None else int(fixa.loc[k, "epoca"])
        for taxa in taxas:
            fixar_semente(sem)
            modelo = AutoModelForSequenceClassification.from_pretrained(caminho, num_labels=2).cuda()
            g = torch.Generator().manual_seed(sem)
            dl_tr = DataLoader(dados["treino"], batch_size=LOTE, shuffle=True, collate_fn=col, generator=g)
            sem_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
            grupos = [{"params": [p for n, p in modelo.named_parameters() if not any(s in n for s in sem_decay)], "weight_decay": 0.01},
                      {"params": [p for n, p in modelo.named_parameters() if any(s in n for s in sem_decay)], "weight_decay": 0.0}]
            opt = torch.optim.AdamW(grupos, lr=taxa)
            total = EPOCAS * len(dl_tr)
            sch = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
            for ep in range(1, ultima + 1):  # o agendamento da taxa continua sendo o de 4 épocas
                t0 = time.time(); modelo.train()
                for lote in dl_tr:
                    lote = {k2: v.cuda() for k2, v in lote.items()}
                    perda = modelo(**lote).loss
                    perda.backward(); opt.step(); sch.step(); opt.zero_grad()
                s_va = escorar(modelo, dl_va)
                lim, f1v = melhor_limiar(yva, s_va)
                prv = pr_auc(yva, s_va)
                rocv = roc_auc(yva, s_va)
                # O escore do teste é guardado junto, como um checkpoint; a escolha usa só a validação.
                s_te = escorar(modelo, dl_te)
                s_ex = escorar(modelo, dl_ex)
                print(f"[{rotulo}] parte {k} taxa {taxa:g} época {ep}: ROC-AUC val {rocv:.3f} PR-AUC val {prv:.3f} F1 val {f1v:.3f} ({time.time()-t0:.0f}s)", flush=True)
                # ROC-AUC na validação interna, desempate PR-AUC.
                # Com --semente, usa a época já fixada (a última do laço).
                if fixa is not None and ep < ultima:
                    continue
                if melhor is None or (rocv, prv) > (melhor["rocauc_validacao"], melhor["prauc_validacao"]):
                    melhor = {"parte": k, "taxa": taxa, "epoca": ep, "semente": sem, "limiar": lim, "rocauc_validacao": rocv,
                              "prauc_validacao": prv, "f1_validacao": f1v, "_s_te": s_te, "_s_ex": s_ex}
            del modelo, opt; torch.cuda.empty_cache()

        s_te = melhor.pop("_s_te")
        if not a.rapido:
            extra.assign(parte=k, escore=melhor.pop("_s_ex")).to_csv(RESULTADOS / f"extra_{rotulo}_parte{k}.csv", index=False)
        else:
            melhor.pop("_s_ex")
        escores[idx["teste"]] = s_te
        limiares[k] = melhor["limiar"]
        melhor["f1_teste"] = f1_no_limiar(yte, s_te, melhor["limiar"])
        melhor["prauc_teste"] = pr_auc(yte, s_te)
        melhor["rocauc_teste"] = roc_auc(yte, s_te)
        escolhas.append(melhor)
        if not a.rapido:
            pronto.parent.mkdir(exist_ok=True)
            json.dump({"escolha": melhor, "idx_teste": idx["teste"].tolist(), "escores_teste": s_te.tolist()}, open(pronto, "w"))
        print(f"[{rotulo}] parte {k} ESCOLHA: {json.dumps(melhor)}", flush=True)

    if not a.rapido:
        sufixo = "" if partes == [0, 1, 2, 3, 4] else "_partes" + "".join(map(str, partes))
        salvar_predicoes(rotulo + sufixo, df, escores, limiares, escolhas)
        print(f"[{rotulo}] F1 médio no teste: {np.mean([e['f1_teste'] for e in escolhas]):.3f}")


if __name__ == "__main__":
    main()
