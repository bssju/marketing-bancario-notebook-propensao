# Quem Vai Assinar? Propensão de Clientes em Campanhas Bancárias

Análise completa de um problema de classificação para responder à pergunta: **quais clientes têm maior chance de aceitar um produto numa campanha telefônica, e como usar isso para priorizar quem ligar primeiro?**

Dataset público **Bank Marketing** (Moro et al., 2014), disponível no [Kaggle](https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset) e no [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing): 45.211 contatos reais de um banco português, com 16 atributos por cliente.

---

## A pergunta central

Campanhas por telefone custam caro e a maioria dos contatos não resulta em adesão (apenas 11,7% dos clientes assinam). A questão prática é: dá para prever, **antes da ligação**, quem tem mais chance de aceitar, de modo a concentrar o esforço da equipe nos contatos mais promissores?

A resposta é sim. Ordenando os clientes pela probabilidade estimada pelo modelo, é possível capturar **44,9% de todas as adesões ligando para apenas 10% da base** (eficiência 4,5x maior que ligar na ordem aleatória).

---

## Resultados

### Comparação de modelos (conjunto de teste)

| Modelo | AUC-ROC | AUC-PR | F1 |
|---|---|---|---|
| Baseline (sempre "não") | 0,500 | 0,117 | 0,000 |
| Regressão Logística | 0,778 | 0,412 | 0,395 |
| Random Forest | 0,792 | 0,426 | 0,332 |
| **LightGBM (otimizado)** | **0,808** | **0,475** | **0,469** |

O LightGBM apresentou o melhor desempenho em todas as métricas. Como o alvo é fortemente desbalanceado, a métrica principal de comparação é o **AUC-PR** (mais sensível à classe minoritária que o AUC-ROC), e o desbalanceamento foi tratado por **ponderação de classes** (não por reamostragem sintética).

### Análise de lift: o valor para o negócio

| Ligar para o top | Adesões capturadas | % das adesões totais | Conversão na faixa | Lift |
|---|---|---|---|---|
| **10% da base** | 475 | **44,9%** | 52,5% | **4,5x** |
| 20% da base | 674 | 63,7% | 37,3% | 3,2x |
| 30% da base | 771 | 72,9% | 28,4% | 2,4x |
| 50% da base | 886 | 83,7% | 19,6% | 1,7x |

Esse é o resultado que se traduz em decisão prática: a equipe liga primeiro para os clientes de maior probabilidade e captura a maior parte das adesões com uma fração do esforço.

> Para a comunicação com a área de negócio, o repositório inclui um **resumo executivo de uma página** (`OnePager_Resultados_Negocio.pdf`): uma versão sem termos técnicos que traduz estes resultados em linguagem de ligações e vendas, voltada a gestores de campanha.

### Validação temporal: robustez e concept drift

Além do split aleatório padrão, o modelo foi reavaliado com um **split temporal** (treino nos períodos antigos, teste nos recentes), simulando o cenário real de produção: aprender com o passado e prever o futuro.

| Avaliação | AUC-ROC | AUC-PR | Responde à pergunta |
|---|---|---|---|
| Split aleatório | 0,808 | 0,475 | Qual o poder preditivo geral? |
| **Split temporal** | **0,677** | **0,468** | O modelo generaliza para o futuro? |

A queda de desempenho revelou um **concept drift real**: a taxa de adesão passou de 6,7% no passado para 31,6% no período recente, e a fração de clientes já contatados antes foi de 10,6% para 49,1%. A própria estratégia da campanha mudou ao longo do tempo (passou a reabordar clientes com histórico, que convertem mais). Esse achado dá base empírica à necessidade de monitoramento e retreino em produção.

---

## A decisão central: vazamento de dados

A variável `duration` (duração da ligação) é a mais preditiva do dataset, mas foi **deliberadamente removida** do modelo. O motivo: ela só é conhecida **depois** que a ligação termina, e o modelo precisa decidir para quem ligar **antes** de discar. Usá-la seria um vazamento de dados (data leakage).

O impacto foi quantificado:

| Cenário | AUC-ROC | AUC-PR |
|---|---|---|
| COM `duration` (ilusório) | 0,908 | 0,538 |
| **SEM `duration` (honesto)** | **0,772**\* | 0,409 |

\*Demonstração com Regressão Logística. O modelo final (LightGBM) atinge 0,808 sem a variável.

Um modelo que parece excelente no papel (0,908) mas falha em produção vale menos que um modelo honesto (0,808) que funciona de verdade. Esta foi a decisão metodológica mais importante do projeto.

---

## Etapas do projeto

### 1. Análise exploratória (EDA)

Exploração das 16 variáveis e do alvo desbalanceado (11,7% de adesão), com atenção aos padrões mais preditivos:

* **Resultado de campanha anterior** (`poutcome`): clientes que já assinaram antes voltam a aceitar em cerca de 65% das vezes.
* **Sazonalidade** (`month`): a taxa de adesão varia de 7% (maio) a mais de 50% (março), e o maior volume de contatos acontece justamente no pior mês.
* **Tratamento de "unknown"**: a categoria foi mantida em vez de descartada, porque na maioria dos casos representa informação real (ausência de contato anterior), não dado faltante.

### 2. Vazamento de dados

Identificação e remoção da variável `duration`, com quantificação do impacto (descrito acima). Ponto central de rigor metodológico do projeto.

### 3. Pré-processamento e engenharia de atributos

Três atributos derivados foram criados a partir dos dados originais: `contatado_antes` (a partir de `pdays`), `faixa_idade` (discretização de `age`) e `mes_x_poutcome` (interação entre as duas variáveis mais preditivas). One-Hot Encoding nas categóricas, padronização nas numéricas, tudo encapsulado num `Pipeline` para evitar vazamento entre treino e teste. Split estratificado 80/20.

Nota de honestidade analítica: das três features criadas, apenas a interação `mes_x_poutcome` agregou sinal relevante. As outras duas tiveram importância próxima de zero, porque a árvore já capturava aquela informação a partir das variáveis originais. Saber distinguir o que agrega do que é redundante faz parte do trabalho.

### 4. Modelagem

Comparação de complexidade crescente (baseline, Regressão Logística, Random Forest, LightGBM), todos sob as mesmas regras. Otimização de hiperparâmetros por `RandomizedSearchCV` com validação cruzada estratificada de 5 folds, maximizando o AUC-PR.

### 5. Avaliação e threshold como decisão de negócio

Em vez de impor o limiar de 0,5, o projeto entrega uma tabela de trade-off: thresholds mais baixos aumentam a cobertura (mais clientes contatados), mais altos aumentam a eficiência (foco nos mais prováveis). A escolha do ponto de operação depende da capacidade da equipe, e essa decisão é devolvida ao negócio.

### 6. Validação temporal

Reavaliação com split temporal que expôs o concept drift (descrito acima). Ponto de maior senioridade técnica do projeto.

### 7. Interpretação

A importância nativa do modelo, enviesada, apontava variáveis contínuas (saldo, dia, idade). A **permutation importance** revelou os drivers reais:

| Variável | Importância (permutation) |
|---|---|
| poutcome (campanha anterior) | 0,121 |
| contact (canal) | 0,082 |
| day (dia do mês) | 0,067 |
| month (sazonalidade) | 0,061 |
| mes_x_poutcome (interação criada) | 0,035 |

Os drivers reais confirmam exatamente o que a EDA havia sugerido, dando confiança de que o modelo aprendeu padrões legítimos, não ruído. A análise foi complementada com **SHAP**, que mostra a direção do efeito de cada variável.

### 8. Caminho para produção

Discussão sobre operacionalização: o volume (45 mil linhas) não justifica Spark, e o caso de uso natural é inferência em lote (gerar periodicamente a lista priorizada para a equipe), com o pipeline salvo como artefato único versionado. A implementação dessa API está em [repositório separado](https://github.com/bssju/marketing-bancario-api-propensao).

O experimento também é registrado com **MLflow**, que funciona como um caderno de laboratório automático: a cada treino, guarda os hiperparâmetros, as métricas e o próprio artefato do modelo, associados a um identificador único. Isso permite comparar experimentos, reproduzir qualquer versão e rastrear exatamente qual modelo foi para produção. No notebook o MLflow roda em modo local (cria a pasta `mlruns/`); em produção, o mesmo código apontaria para um servidor de tracking compartilhado pela equipe.

---

## Por que LightGBM neste problema

Para dados tabulares mistos, com não linearidades e interações, o gradient boosting é uma escolha forte e foi confirmada pela comparação empírica. Vale notar o contraste com problemas de outra natureza: em dados espectrais de alta dimensão, por exemplo, modelos lineares costumam superar o boosting. Não existe modelo universalmente melhor; a estrutura dos dados decide, e por isso a abordagem foi testar e comparar, não assumir.

---

## Estrutura

```
marketing-bancario-notebook-propensao/
├── case_marketing_bancario_julianaburato.ipynb
├── OnePager_Resultados_Negocio.pdf
└── README.md
```

---

## Reprodutibilidade

Todo o pipeline usa semente aleatória fixa (`random_state=42`). O notebook foi executado de ponta a ponta no Google Colab, e os resultados são idênticos aos descritos aqui. Basta abrir no Colab, subir o arquivo `bank-full.csv` e executar todas as células em ordem.

---

## Tecnologias

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02457A?style=flat)
![SHAP](https://img.shields.io/badge/SHAP-7B2D8E?style=flat)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=flat&logo=mlflow&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat)

---

*Juliana Burato, 2026*
