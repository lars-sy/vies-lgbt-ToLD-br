#!/bin/bash
# Executa o pipeline completo na ordem usada no trabalho.
# Uso: PY=/caminho/do/python ./rodar_tudo.sh   (padrão: python do ambiente ativo)
set -e
cd "$(dirname "$0")/experimento"
PY=${PY:-python}
$PY AM-01-preparar-dados-e-divisoes.py          # dados, grupos A/B e partições
$PY AM-01b-construir-contrafactuais.py          # pares contrafactuais (ToLD-Br e HateCheck)
$PY AM-02-regressao-logistica.py                # algoritmo 1
$PY AM-04-pretreino-adicional-tapt.py           # TAPT do candidato BERTimbau + TAPT
for m in bertimbau bertweetbr bertabaporu bertimbau_tapt; do
  $PY AM-03-modelos-linguagem.py $m             # algoritmo 2 e candidatos ao algoritmo 3 (semente 42)
done
V3=$($PY -c "from comum import escolher_vaga3; print(escolher_vaga3()[0])")
echo "Terceiro algoritmo escolhido: $V3"
for s in $(cat sementes_extras.txt); do
  for m in bertimbau $V3; do
    $PY AM-03-modelos-linguagem.py $m --semente $s   # robustez à semente
  done
done
$PY AM-05-analise-resultados.py                 # métricas, viés, contrafactual, sensibilidade, sementes
$PY AM-07-figura-sensibilidade-limiar.py        # Figura 1
$PY AM-07b-contrafactual-por-familia.py         # Tabela 4
# Artigo Individual (LIME/SHAP): AM-06 e AM-08
