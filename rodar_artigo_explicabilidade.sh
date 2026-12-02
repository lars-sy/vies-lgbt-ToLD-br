#!/bin/bash
# Rodada v5 do Artigo (02/12/2026): 5.000 amostras; GPU em sequência, RL em paralelo na CPU; temperaturas a cada minuto.
cd "$(dirname "$0")"
PY=${PY:-python}
LOG=resultados/explicabilidade/log_v5.txt; TEMP=resultados/explicabilidade/temperaturas_v5.txt
mkdir -p resultados/explicabilidade
echo "início $(date)" >> $LOG
( while true; do echo "$(date +%H:%M:%S) $(sensors 2>/dev/null | grep -E '^(junction|edge|mem|Tctl|Composite):' | tr -s ' ' | tr '\n' ' ')" >> $TEMP; sleep 60; done ) &
VIGIA=$!
$PY AM-06-explicabilidade-lime-shap.py regressao_logistica > resultados/explicabilidade/saida_v5_rl.txt 2>&1 &
RL=$!
for m in bertweetbr bertimbau; do
  echo "$m apagar início $(date)" >> $LOG
  $PY AM-06-explicabilidade-lime-shap.py $m > resultados/explicabilidade/saida_v5_${m}.txt 2>&1 || echo "ERRO $m apagar $(date)" >> $LOG
done
for m in bertweetbr bertimbau; do
  echo "$m mascara início $(date)" >> $LOG
  $PY AM-06-explicabilidade-lime-shap.py $m --remocao mascara --categorias FP_grupoA,FP_grupoB > resultados/explicabilidade/saida_v5_${m}_mascara.txt 2>&1 || echo "ERRO $m mascara $(date)" >> $LOG
done
wait $RL && echo "RL ok $(date)" >> $LOG || echo "ERRO RL $(date)" >> $LOG
kill $VIGIA

# Exemplo à mão (Seção 6) e concordância entre explicações (Seção 7)
$PY AM-08-exemplo-a-mao-shapley.py > resultados/explicabilidade/saida_exemplo_a_mao.txt 2>&1
$PY AM-08b-exemplo-a-mao-lime-x-shapley.py > resultados/explicabilidade/saida_T3.txt 2>&1
$PY AM-09-concordancia-explicacoes.py > resultados/explicabilidade/v5/saida_T4_T2.txt 2>&1
echo "fim $(date)" >> $LOG
