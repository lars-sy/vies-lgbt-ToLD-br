# Viés contra termos de identidade LGBTQIAPN+ na detecção de LGBTQ+fobia em português

Código do Projeto Individual da disciplina SIN5016 (Aprendizado de Máquina, PPgSI/EACH-USP, 2026) e do Artigo Individual que o acompanha (tutorial sobre LIME e SHAP).

O trabalho compara três algoritmos na detecção binária de LGBTQ+fobia (categoria LGBTQ+fobia da base) no ToLD-Br (regressão logística com TF-IDF, BERTimbau e BERTweet.BR) e mede o viés contra termos de identidade LGBTQIAPN+ por meio de taxas de erro por grupo, métricas de Borkan et al. (2019), um teste contrafactual e o Multilingual HateCheck em português.

## Estrutura

```
experimento/        scripts do pipeline (ordem numérica)
revisao_manual/     decisões da leitura manual dos termos ambíguos
ToLD-Br-main/       pasta vazia: coloque aqui o ToLD-BR.csv baixado (ver "Dados")
dados_externos/     pasta vazia: coloque aqui o test.csv do HateCheck em português (ver "Dados")
escrita/figuras/    saída da Figura 1
rodar_tudo.sh       executa o pipeline completo
```

## Dados

Os dados de terceiros não são redistribuídos aqui. Para reproduzir:

1. **ToLD-Br** (Leite et al., 2020; licença CC BY-SA 4.0): baixar `ToLD-BR.csv` de <https://github.com/JAugusto97/ToLD-Br> e colocar em `ToLD-Br-main/ToLD-BR.csv`.
2. **Multilingual HateCheck, português** (Röttger et al., 2022): baixar o `test.csv` do conjunto `Paul/hatecheck-portuguese` no Hugging Face (<https://huggingface.co/datasets/Paul/hatecheck-portuguese>) e colocar em `dados_externos/multilingual_hatecheck_pt/test.csv`.

O arquivo `revisao_manual/AM-revisao-manual-grupoC-2026.csv` contém, para os textos com termos ambíguos, a linha do texto no CSV original do ToLD-Br e o grupo a que ele foi atribuído após a leitura (A: termo neutro de identidade; B: termo pejorativo ou ressignificado). Textos lidos e não atribuídos a nenhum grupo não constam no arquivo.

## Ambiente

- Python 3.14.4, Ubuntu 26.04, GPU AMD Radeon RX 9070 XT (16 GB) com ROCm 10.2.0.
- Dependências e versões em `requirements.txt`. Em GPU NVIDIA, instalar a versão CUDA do PyTorch.
- Precisão FP32 (TF32 desativado). Semente principal 42; sementes adicionais 43 e 44 (`experimento/sementes_extras.txt`).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PY=python ./rodar_tudo.sh
```

Os modelos de linguagem levam cerca de 50 minutos cada na GPU acima (cinco partições, grade completa); o pré-treino adicional (TAPT), cerca de 2 horas. A regressão logística roda em CPU em poucos minutos.

## Scripts

### Projeto Individual: viés na detecção de LGBTQ+fobia

Execução completa: `rodar_tudo.sh`.

| Script | O que faz | Seção do Projeto |
|---|---|---|
| `AM-01-preparar-dados-e-divisoes.py` | Corrige a codificação, remove duplicados, define o rótulo binário, os grupos A e B e as partições da validação cruzada aninhada | 3 e 4 |
| `AM-01b-construir-contrafactuais.py` | Constrói os pares contrafactuais do ToLD-Br e do HateCheck e aplica o filtro de plausibilidade | 3 |
| `AM-02-regressao-logistica.py` | Regressão logística com TF-IDF, seleção por ROC-AUC e limiar por F1 na validação interna | 4 |
| `AM-03-modelos-linguagem.py` | Ajuste fino dos modelos de linguagem (BERTimbau, BERTweet.BR, BERTabaporu, BERTimbau + TAPT); `--semente S` repete com outra semente | 4 |
| `AM-04-pretreino-adicional-tapt.py` | Pré-treino adicional na tarefa (modelagem de língua mascarada) por partição | 4 |
| `AM-05-analise-resultados.py` | Escolha do terceiro algoritmo, métricas de desempenho e de viés, intervalos por bootstrap, teste contrafactual, sensibilidade ao limiar e robustez à semente | 4 e 5 |
| `AM-07-figura-sensibilidade-limiar.py` | Figura 1 | 5 |
| `AM-07b-contrafactual-por-familia.py` | Diferença contrafactual por termo (Tabela 4) | 5 |
| `comum.py` | Funções compartilhadas (limiar por F1, ROC-AUC, PR-AUC, escolha do terceiro algoritmo) | 4 |

### Artigo Individual: tutorial sobre LIME e SHAP

Depende das saídas do Projeto (modelos, limiares e predições), que devem ser geradas antes. Execução completa: `rodar_artigo_explicabilidade.sh`.

| Script | O que faz | Seção do Artigo |
|---|---|---|
| `AM-06-explicabilidade-lime-shap.py` | LIME e Kernel SHAP sobre os erros dos modelos do Projeto (5.000 amostras), com remoção da palavra por apagar ou por token de máscara (`--remocao`), fidelidade (abrangência e suficiência) com as duas remoções e linha de base aleatória | 7 e 8 |
| `AM-08-exemplo-a-mao-shapley.py` | Valores de Shapley exatos de uma frase curta | 6 |
| `AM-08b-exemplo-a-mao-lime-x-shapley.py` | No exemplo à mão, compara LIME padrão, a regressão ponderada com o peso de Shapley e os valores de Shapley exatos, e varia a largura de banda do LIME | 6 |
| `AM-09-concordancia-explicacoes.py` | Concordância entre explicações (métricas de Krishna et al., 2024) e frequência do termo de identidade como palavra de maior peso | 7 |

Todos os resultados são gravados em `experimento/resultados/`.

## Aviso de conteúdo

Os dados contêm discurso de ódio e xingamentos contra pessoas LGBTQIAPN+. Eles são usados apenas para medir o comportamento dos classificadores.

## Referências dos dados

- Leite, J. A.; Silva, D. F.; Bontcheva, K.; Scarton, C. 2020. Toxic Language Detection in Social Media for Brazilian Portuguese: New Dataset and Multilingual Analysis. In *Proceedings of AACL-IJCNLP*, 914–924.
- Röttger, P.; Seelawi, H.; Nozza, D.; Talat, Z.; Vidgen, B. 2022. Multilingual HateCheck: Functional Tests for Multilingual Hate Speech Detection Models. In *Proceedings of the Sixth Workshop on Online Abuse and Harms (WOAH)*, 154–169.

## Licença

O código está sob a licença MIT (ver `LICENSE`). Os dados de terceiros seguem as licenças das fontes originais.
