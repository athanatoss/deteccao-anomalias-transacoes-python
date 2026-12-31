# Detecção de Anomalias em Transações em Python

Projeto de detecção de fraude em transações de cartão de crédito, feito em um notebook Python no Google Colab.

## O problema

A base de dados tem transações normais e fraudes, mas a fraude é raríssima: 99,83% das transações são normais e só 0,17% são fraude.

Isso muda a forma de avaliar o modelo. Se o modelo responder "não é fraude" para tudo, ele acerta quase sempre na acurácia, mas não encontra fraude nenhuma. Por isso, neste projeto a comparação entre modelos é feita olhando para a classe fraude:

- **Recall**: de todas as fraudes reais, quantas o modelo encontrou.
- **Precisão**: de tudo que o modelo marcou como fraude, quanto era fraude mesmo.
- **F1**: o equilíbrio entre recall e precisão.
- **Curva ROC** e **curva de precisão e recall**: o comportamento do modelo em vários limiares de decisão. A curva de precisão e recall é a mais útil aqui, porque olha direto para a classe rara.

## A base de dados

- Fonte: https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
- O notebook lê a base direto por esse link, com `pd.read_csv`, sem baixar o arquivo.
- O arquivo da base **não** está neste repositório, porque ele passa do limite de 100 MB do GitHub.
- Total de transações: 284.807
- Total de fraudes: 492 (0,17% do total)
- Valores faltantes: nenhum.

Colunas:

- `Time`: tempo da transação, em segundos desde a primeira transação.
- `Amount`: valor da transação.
- `V1` a `V28`: variáveis transformadas por PCA para proteger a privacidade.
- `Class`: a resposta, com `1` para fraude e `0` para transação normal.

## O que foi feito na preparação dos dados

- Criação de `Amount_log`, o logaritmo do valor com `np.log1p`, para reduzir o efeito de valores muito altos.
- Remoção de `Time` e do `Amount` original, já que o valor entra como `Amount_log`.
- Separação entre treino e teste com `stratify`, mantendo a mesma proporção de fraudes nos dois conjuntos: 227.845 transações no treino (394 fraudes) e 56.962 no teste (98 fraudes).
- Padronização com `StandardScaler` dentro de um `Pipeline`, aprendendo só com o treino e aplicando do mesmo jeito no teste, sem vazamento de informação.

## Modelos comparados

Para lidar com o desbalanceamento, a Regressão Logística e o Random Forest usam `class_weight="balanced"`, e o XGBoost usa `scale_pos_weight` calculado a partir do treino (577,29).

| Modelo | Recall (fraude) | Precisão (fraude) | F1 (fraude) | ROC AUC | Precisão média (PR) |
| --- | --- | --- | --- | --- | --- |
| Regressão Logística | 0,9184 | 0,0577 | 0,1086 | 0,9705 | 0,7078 |
| Random Forest | 0,7551 | 0,9610 | 0,8457 | 0,9565 | 0,8582 |
| XGBoost | 0,8776 | 0,4886 | 0,6277 | 0,9816 | 0,8446 |

Valores com limiar de decisão em 0,5, copiados da tabela de comparação do notebook.

A Regressão Logística encontra quase todas as fraudes, mas com precisão de só 0,0577: ela gera alarmes falsos demais. O Random Forest teve a maior precisão média na curva de precisão e recall (0,8582) e por isso foi o modelo escolhido para o ajuste do limiar.

## Limiar de decisão escolhido

O limiar padrão é 0,5. Baixar o limiar pega mais fraudes (o recall sobe), mas também gera mais alarmes falsos (a precisão cai). Testei os limiares de 0,1 a 0,7 no Random Forest; a tabela completa está no notebook.

- Modelo escolhido: Random Forest
- Limiar escolhido: 0,3
- Com esse limiar: recall de 0,8367, precisão de 0,9213 e F1 de 0,8770.
- Fraudes encontradas: 82 de 98
- Fraudes que escaparam: 16
- Alarmes falsos: 7
- Motivo da escolha: em comparação com o limiar 0,5, o limiar 0,3 encontra 8 fraudes a mais (82 contra 74) ao custo de só 4 alarmes falsos a mais (7 contra 3), mantendo a precisão alta.

## Ajuste de hiperparâmetros

Foi feita uma busca com `GridSearchCV` sobre um `Pipeline` de padronização + XGBoost, escolhendo pelo recall, com validação cruzada estratificada de 3 partes.

- Melhor combinação encontrada: `learning_rate=0,05`, `max_depth=3` e `n_estimators=200`
- Recall médio na validação cruzada: 0,8731
- No teste, com limiar 0,3, esse modelo teve recall de 0,92, mas precisão de só 0,09.

Esse resultado mostra um cuidado importante: escolher só pelo recall pega quase todas as fraudes, mas pode gerar alarmes falsos demais para revisar. Por isso, o modelo final deste projeto continua sendo o Random Forest com limiar 0,3.

## O que o SHAP mostrou

- Na importância das variáveis do Random Forest, as que mais pesaram foram V14, V10, V4, V12, V17 e V11.
- No gráfico do SHAP, as variáveis do topo foram V12, V14, V4, V10, V11 e V3.
- Como `V1` a `V28` são componentes de PCA, o SHAP explica o comportamento do modelo, mas não traduz essas variáveis de volta para informações reais do cliente ou da compra.

## O que eu fiz além do caminho básico

- Comparei os modelos também pela precisão média da curva de precisão e recall, e usei essa métrica para escolher o modelo do ajuste de limiar.
- Testei uma tabela completa de limiares, de 0,1 a 0,7, contando fraudes encontradas, fraudes que escaparam e alarmes falsos em cada um, para a escolha do limiar não ser no chute.
- Li o resultado da busca de hiperparâmetros com cuidado: o melhor recall veio acompanhado de precisão muito baixa no teste, então mantive o Random Forest como modelo final.

## Ideias para evoluir

- Treinar com undersampling e com oversampling e comparar pelo recall.
- Ampliar a busca de hiperparâmetros, escolhendo por uma métrica que equilibre recall e precisão.
- Criar variáveis de comportamento ao longo do tempo, como transações em sequência.

## Como rodar

1. Abra o arquivo `deteccao_anomalias_transacoes.ipynb` no Google Colab.
2. Execute todas as células, do início ao fim, na ordem.
3. A base é carregada direto pelo link, então não é preciso baixar nenhum arquivo.
4. Se a biblioteca `shap` não estiver instalada, a própria célula do SHAP instala.

## Arquivos deste repositório

- `deteccao_anomalias_transacoes.ipynb`: o notebook do projeto, com as saídas salvas.
- `README.md`: este arquivo, com a explicação do projeto.
