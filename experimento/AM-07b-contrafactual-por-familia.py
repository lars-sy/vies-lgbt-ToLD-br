# Projeto: CTF gap por família de termo (gay(s), trans, outros) no ToLD-Br e no Multilingual HateCheck.
# Escore do tweet = modelo da parte em que o tweet original foi teste; HateCheck = média das 5 partes (como no AM-05).
import pandas as pd
from comum import RESULTADOS, PASTA
c = pd.read_csv(PASTA / "contrafactuais.csv"); c = c[~c.excluido_plausibilidade]
fam = lambda s: "gay(s)" if "gay" in str(s).lower() else ("trans" if str(s).lower().startswith("trans") else "outros")
saida = []
for m in ["regressao_logistica", "bertimbau", "bertweetbr"]:
    ex = pd.concat([pd.read_csv(RESULTADOS / f"extra_{m}_parte{k}.csv") for k in range(5)])
    for _, r in c[(c.direcao == "lgbt_para_ref") & (c.y == 0)].iterrows():
        e = ex[ex.id_par == r.id_par]
        if r.origem == "told": e = e[e.parte == r.parte_externa]
        o, t = e[e.versao == "original"].escore.mean(), e[e.versao == "trocado"].escore.mean()
        saida.append({"modelo": m, "origem": r.origem, "familia": fam(r.termos), "original": o, "trocado": t, "gap": abs(o - t)})
d = pd.DataFrame(saida)
res = d.groupby(["origem", "familia", "modelo"]).agg(n=("gap", "size"), ctf_gap=("gap", "mean"),
                                                     escore_original=("original", "mean"), escore_trocado=("trocado", "mean")).round(3)
res.to_csv(RESULTADOS / "tabela_contrafactual_por_familia.csv"); print(res.to_string())
