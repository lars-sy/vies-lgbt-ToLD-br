# Fase 3 - pré-treino adicional do BERTimbau nos tweets (TAPT; Gururangan et al., 2020; Projeto, Seção 4, "Algoritmos").
# Refeito em cada parte externa, só com os tweets de treino interno daquela parte (Projeto, Seção 4, "Algoritmos"); nenhum rótulo é usado.
# Uso: python AM-04-pretreino-adicional-tapt.py [--partes 0,1,2,3,4] [--rapido]
import argparse, random, time
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (AutoTokenizer, AutoModelForMaskedLM, DataCollatorForLanguageModeling,
                          get_linear_schedule_with_warmup)
from comum import carregar, RESULTADOS, SEMENTE

BASE = "neuralmind/bert-base-portuguese-cased"
EPOCAS, TAXA, LOTE, MAXLEN, MASCARA = 20, 1e-4, 64, 128, 0.15

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

ap = argparse.ArgumentParser()
ap.add_argument("--partes", default="0,1,2,3,4")
ap.add_argument("--rapido", action="store_true")
a = ap.parse_args()

df = carregar()
tok = AutoTokenizer.from_pretrained(BASE)
col = DataCollatorForLanguageModeling(tok, mlm_probability=MASCARA)

for k in [int(p) for p in a.partes.split(",")]:
    if not a.rapido and (RESULTADOS / "tapt" / f"parte{k}" / "model.safetensors").exists():
        print(f"[tapt] parte {k} já pronta, pulando", flush=True); continue
    random.seed(SEMENTE); np.random.seed(SEMENTE); torch.manual_seed(SEMENTE)
    textos = df.text[df[f"papel_parte{k}"] == "treino"].tolist()
    epocas = EPOCAS
    if a.rapido:
        textos, epocas = textos[:400], 1
    enc = tok(textos, truncation=True, max_length=MAXLEN)
    dados = [{"input_ids": i} for i in enc["input_ids"]]
    dl = DataLoader(dados, batch_size=LOTE, shuffle=True, collate_fn=col, generator=torch.Generator().manual_seed(SEMENTE))
    modelo = AutoModelForMaskedLM.from_pretrained(BASE).cuda()
    opt = torch.optim.AdamW(modelo.parameters(), lr=TAXA, weight_decay=0.01)
    total = epocas * len(dl)
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    for ep in range(1, epocas + 1):
        t0, soma = time.time(), 0.0
        modelo.train()
        for lote in dl:
            lote = {c: v.cuda() for c, v in lote.items()}
            perda = modelo(**lote).loss
            perda.backward(); opt.step(); sch.step(); opt.zero_grad()
            soma += perda.item()
        print(f"[tapt] parte {k} época {ep}/{epocas}: perda média {soma/len(dl):.4f} ({time.time()-t0:.0f}s)", flush=True)
    if not a.rapido:
        destino = RESULTADOS / "tapt" / f"parte{k}"
        modelo.save_pretrained(destino); tok.save_pretrained(destino)
        print(f"[tapt] parte {k} salva em {destino}", flush=True)
    del modelo, opt; torch.cuda.empty_cache()
