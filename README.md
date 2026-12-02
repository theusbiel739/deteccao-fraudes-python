# Detecção de Anomalias em Transações em Python

Projeto de **Matheus da Silva Santos**, desenvolvido para o desafio da DIO. Compara regressão logística, Random Forest e XGBoost em transações reais de cartão de crédito, com foco em fraude rara, explicabilidade e prevenção de vazamento de dados.

[Ver notebook com saídas](deteccao_fraudes_cartao.ipynb) · [Abrir no Google Colab](https://colab.research.google.com/github/theusbiel739/deteccao-fraudes-python/blob/main/deteccao_fraudes_cartao.ipynb)

## Problema e base de dados

A base original contém **284,807 transações e 492 fraudes** (0.1727%). Quase todas as transações são normais. Prever sempre “normal” tem acurácia alta, mas deixa todas as fraudes passarem. Por isso, o projeto avalia principalmente **precisão, recall e F1 da classe 1**, além de curvas ROC e precisão-recall, AP e contagens de erros.

Apesar do nome do desafio, a solução é uma **classificação supervisionada**: `Class` contém o rótulo. `Time` registra segundos desde a primeira transação; `Amount`, o valor; `V1` a `V28` são componentes anonimizadas por PCA na origem. Não há identificação de clientes/cartões nem significado comercial acessível para essas componentes.

- [CSV oficial indicado pela DIO](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv).
- [Contexto e origem da base no TensorFlow](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data).

O CSV tem aproximadamente 144 MiB, é baixado automaticamente para `dados/creditcard.csv` e **não é versionado**. O hash SHA-256 esperado é `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`. Uma mudança no arquivo interrompe a execução para revisão, em vez de gerar resultados silenciosamente diferentes.

## Preparação e prevenção de vazamento

A auditoria encontrou **0 ausentes** e **1,081 duplicatas exatas**. As cópias foram removidas antes da divisão, preservando a primeira ocorrência. Restaram **283,726 transações e 473 fraudes**. Também verificamos que entradas iguais não têm rótulos conflitantes e que os conjuntos não compartilham atributos idênticos.

A divisão estratificada usa semente 42:

| Conjunto | Transações | Fraudes | Uso |
|---|---:|---:|---|
| Treino (60%) | 170,235 | 284 | Exploração e busca com validação cruzada |
| Validação (20%) | 56,745 | 94 | Escolha de algoritmo e limiar |
| Teste (20%) | 56,746 | 95 | Avaliação final após congelar a decisão |

A exploração usa somente o treino. `Amount` recebe `np.log1p` e padronização; os demais atributos recebem padronização. A imputação por mediana fica no Pipeline para tratar eventuais ausentes em novas entradas. **Imputador e scaler são ajustados dentro de cada dobra de treino**. Não se aplica SMOTE ou reamostragem antes da divisão.

Regressão logística e Random Forest usam `class_weight='balanced'`. XGBoost compara `scale_pos_weight` fixo em 1 e 100, sem calcular pesos a partir da validação ou teste.

![Exploração do conjunto de treino](resultados/distribuicao_treino.png)

## Treinamento e decisão antes do teste

Cada algoritmo é encapsulado em um `Pipeline` com o pré-processamento. `GridSearchCV` usa três dobras estratificadas no treino e escolhe hiperparâmetros pelo **recall**, com limiar padrão 0,5. São duas configurações por algoritmo: `C` em 0,1/1,0; profundidade da floresta em 8/14; peso positivo do XGBoost em 1/100. A busca é deliberadamente pequena e reproduzível: 18 ajustes de dobras e três reajustes no treino completo.

Depois da busca, os dois limiares pré-definidos, **0,5 e 0,3**, são comparados na validação. O critério fixado antes dos resultados é maior recall, com desempate por precisão, F1 e maior limiar. Trata-se de uma prioridade didática de detecção; uma aplicação real precisaria definir o custo dos erros e o volume aceitável de revisão humana.

### Resultados da validação

| Modelo              | Limiar   | Precisão   | Recall   | F1     | ROC-AUC   | AP     | Falsos alertas   | Fraudes perdidas   |
|:--------------------|:---------|:-----------|:---------|:-------|:----------|:-------|:-----------------|:-------------------|
| Regressão logística | 0.5      | 0.0533     | 0.9043   | 0.1007 | 0.9801    | 0.7897 | 1510             | 9                  |
| Regressão logística | 0.3      | 0.0265     | 0.9149   | 0.0516 | 0.9801    | 0.7897 | 3156             | 8                  |
| Random Forest       | 0.5      | 0.6288     | 0.8830   | 0.7345 | 0.9785    | 0.8496 | 49               | 11                 |
| Random Forest       | 0.3      | 0.2718     | 0.8936   | 0.4169 | 0.9785    | 0.8496 | 225              | 10                 |
| XGBoost             | 0.5      | 0.6241     | 0.8830   | 0.7313 | 0.9728    | 0.8681 | 50               | 11                 |
| XGBoost             | 0.3      | 0.4565     | 0.8936   | 0.6043 | 0.9728    | 0.8681 | 100              | 10                 |

**Decisão fixada na validação: Regressão logística, limiar 0.3.** Recall de 91.49%, precisão de 2.65% e F1 de 0.0516. O registro está em [decisao_validacao.json](resultados/decisao_validacao.json), gravado antes da abertura do teste.

Os modelos permanecem ajustados no treino de 60%; não são reajustados na validação depois da escolha. Isso conserva exatamente os Pipelines e limiares que foram comparados.

### Resultados finais do teste reservado

Os números abaixo foram calculados em uma execução completa com a base real. **Nenhuma configuração foi alterada após observar o teste.** Cada modelo gera probabilidades uma única vez; os seis cenários pré-definidos são relatados para comparação, sem escolher um novo vencedor pelo teste.

| Modelo              | Limiar   | Precisão   | Recall   | F1     | ROC-AUC   | AP     | Falsos alertas   | Fraudes perdidas   |
|:--------------------|:---------|:-----------|:---------|:-------|:----------|:-------|:-----------------|:-------------------|
| Regressão logística | 0.5      | 0.0499     | 0.8737   | 0.0945 | 0.9617    | 0.6765 | 1579             | 12                 |
| Regressão logística | 0.3      | 0.0254     | 0.8737   | 0.0493 | 0.9617    | 0.6765 | 3187             | 12                 |
| Random Forest       | 0.5      | 0.6000     | 0.7895   | 0.6818 | 0.9754    | 0.7731 | 50               | 20                 |
| Random Forest       | 0.3      | 0.2597     | 0.8421   | 0.3970 | 0.9754    | 0.7731 | 228              | 15                 |
| XGBoost             | 0.5      | 0.6441     | 0.8000   | 0.7136 | 0.9716    | 0.8154 | 42               | 19                 |
| XGBoost             | 0.3      | 0.4624     | 0.8421   | 0.5970 | 0.9716    | 0.8154 | 93               | 15                 |

AP é `average_precision_score`, um resumo da curva precisão-recall. Não é a área trapezoidal PR; essa segunda medida também está nos CSVs completos. Para precisão, recall, F1, ROC-AUC e AP, valores mais altos indicam melhor desempenho na respectiva dimensão. Precisão e recall precisam ser interpretados junto ao volume de alertas.

O cenário escolhido anteriormente detectou **83 de 95 fraudes**, perdeu **12** e produziu **3,187 falsos alertas**. O recall foi **87.37%**, com intervalo de Wilson de 95% de **79.21% a 92.62%**. O baseline “sempre normal” perdeu todas as fraudes e teve precisão, recall e F1 iguais a zero.

Reduzir o limiar aumenta ou mantém o recall, mas pode aumentar bastante os falsos positivos. A tabela permite avaliar esse compromisso sem mascarar o custo da prioridade de recall. Probabilidades produzidas com pesos de classe não são necessariamente calibradas.

![Curvas ROC e precisão-recall no teste](resultados/curvas_teste.png)

![Matrizes de confusão dos seis cenários](resultados/matrizes_confusao_teste.png)

## O que o SHAP mostrou

O modelo escolhido, **Regressão logística**, é explicado com uma referência de 200 entradas do treino. A importância global usa uma amostra aleatória de 500 entradas da validação. Os cinco maiores valores absolutos médios SHAP foram **V4, V14, V10, V12, V1**. Essa importância descreve a amostra e o modelo, não causas de fraude ou o conjunto de teste.

As contribuições estão na escala **log-odds**. A soma do valor de referência com todas as contribuições foi comparada numericamente à saída do modelo para as 502 explicações. Contribuições positivas aumentam a saída; negativas a reduzem. Na escala log-odds, elas não são pontos percentuais de probabilidade.

![Importância SHAP global](resultados/shap_global.png)

Dois exemplos locais da validação foram selecionados por regra fixa, sem usar o teste:

| Rótulo real | Probabilidade de fraude do modelo | Previsão no limiar escolhido |
|---|---:|---|
| Fraude | 66.7695% | Fraude |
| Normal | 1.6487% | Normal |

[Explicação local de uma fraude](resultados/shap_local_fraude.png) · [Explicação local de uma transação normal](resultados/shap_local_normal.png) · [Valores de referência, contribuições e previsões](resultados/shap_exemplos.json).

Os gráficos locais mostram as dez maiores contribuições absolutas; a verificação aditiva usa todas as variáveis. `V1`–`V28` não permitem inferir justificativas comerciais como localização, renda ou tipo de compra. SHAP explica o comportamento aprendido pelo modelo, não a causa de uma transação ser fraudulenta.

## Como reproduzir

A execução de referência foi feita em **Python 3.12.13 no macOS com Apple Silicon**. Use Python 3.12 e as versões fixadas em [requirements.txt](requirements.txt). Outros sistemas e o Google Colab não foram executados nesta validação. Reserve alguns minutos para a busca e uma conexão para o download inicial. O tempo varia conforme a máquina.

```bash
git clone https://github.com/theusbiel739/deteccao-fraudes-python.git
cd deteccao-fraudes-python
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name python3 --display-name "Python 3.12"
```

No macOS, se o XGBoost informar que falta `libomp.dylib`, instale a dependência oficial com `brew install libomp`. No Windows, a ativação do ambiente é `.venv\Scripts\activate`.

Abra o notebook no VS Code ou em uma interface Jupyter e escolha o ambiente criado. Para executar tudo sem interface, a partir da raiz do repositório:

```bash
python - <<'PYTHON'
from pathlib import Path
import nbformat
from nbclient import NotebookClient

arquivo = Path("deteccao_fraudes_cartao.ipynb")
notebook = nbformat.read(arquivo, as_version=4)
NotebookClient(
    notebook,
    timeout=3600,
    kernel_name="python3",
    allow_errors=False,
    resources={"metadata": {"path": str(Path.cwd())}},
).execute()
nbformat.write(notebook, arquivo)
print("Notebook executado integralmente e salvo com as saídas.")
PYTHON
```

O download só ocorre quando `dados/creditcard.csv` não existe; sua integridade é verificada em todas as execuções. Não é necessário editar caminhos absolutos. O notebook grava novamente as tabelas, figuras e o resumo; esta tabela do README registra a execução de referência. Não altere decisões depois de olhar o teste para tentar reproduzir uma métrica melhor.

## Arquivos da entrega

- [Notebook completo](deteccao_fraudes_cartao.ipynb): análise, treinamento, avaliação, SHAP, saídas e verificações.
- [Dependências fixadas](requirements.txt) e [.gitignore](.gitignore): ambiente reproduzível e exclusão do CSV original, caches e credenciais.
- [Auditoria da base](resultados/auditoria_dados.json), [partições de desenvolvimento](resultados/particoes_desenvolvimento.csv) e [estatísticas do treino](resultados/estatisticas_treino.csv).
- [Busca de hiperparâmetros](resultados/busca_hiperparametros.csv), [validação](resultados/metricas_validacao.csv) e [teste](resultados/metricas_teste.csv).
- [Relatórios completos de classificação](resultados/relatorios_classificacao.json), [baseline](resultados/baseline_teste.json) e [resumo da execução](resultados/resumo.json).
- [Importância SHAP](resultados/importancia_shap.csv) e [importância convencional do modelo](resultados/importancia_modelo.csv), além das figuras e contribuições locais em `resultados/`.

## O que mudou em relação à aula

O roteiro informado da Expert inclui exploração, log do valor, padronização, estratificação, três modelos, pesos de classe, curvas, ajuste de limiar, GridSearchCV e SHAP. Esta entrega mantém esse caminho e acrescenta:

- Conjunto de validação separado para escolher modelo e limiar, conservando o teste para o final.
- Remoção e auditoria de duplicatas antes da divisão, com verificação de ausência de entradas idênticas entre conjuntos.
- Pipeline para os três algoritmos, com pré-processamento dentro da busca em cada dobra.
- Comparação dos dois limiares nos três modelos, critério explícito de escolha e registro da decisão antes do teste.
- Hash da base, versões fixadas, resultados exportados, baseline, contagens de erros e intervalo de incerteza do recall.
- SHAP global e local, com teste numérico da reconstrução da saída e referência extraída somente do treino.

As ideias opcionais de undersampling, oversampling, variáveis de sequência e uma busca maior não foram implementadas. Prioriza-se uma execução completa verificável.

## Limitações

A divisão aleatória estratificada estima desempenho sob a hipótese de transações semelhantes às da amostra. Ela não demonstra generalização temporal. A origem do ajuste do PCA não é auditável, os dados são antigos, não há identificadores de cartão/cliente e há poucas fraudes no teste. Duplicatas exatas foram tratadas; correlações entre transações diferentes podem continuar existindo.

A escolha pelo maior recall pode gerar uma carga de falsos alertas inviável. Não há custos financeiros reais, calibração de probabilidades, monitoramento ou política operacional de bloqueio. A implantação exigiria validação temporal, análise de custos e revisão humana. Este projeto é educacional.

## Conferência dos critérios DIO

- [x] Base real lida pela URL indicada, com cache local e integridade verificada.
- [x] Exploração, tratamento de desbalanceamento por pesos e preparação em Pipeline.
- [x] Regressão logística, Random Forest e XGBoost treinados e comparados.
- [x] Precisão, recall, F1 da fraude, curvas ROC e precisão-recall e relatórios completos.
- [x] GridSearchCV no treino e comparação entre limiares 0,5 e 0,3 na validação.
- [x] Modelo e limiar definidos antes da avaliação final do teste.
- [x] Importância de variáveis, SHAP global e local e explicações em português.
- [x] Notebook executado integralmente com saídas reais salvas e nenhuma célula com erro.
- [x] README explica o problema, preparação, comparação, decisão, SHAP e diferenças em relação à aula.
- [x] CSV original excluído do versionamento.
- [x] Repositório público na conta `theusbiel739`, com nome legível, em minúsculas e sem acentos.
- [x] 28 arquivos publicados e 31 links da entrega e das referências conferidos com resposta HTTP 200.
- [x] Notebook remoto idêntico ao validado, com saídas exibidas no GitHub; CSV original ausente.

Validação concluída em 02/12/2026: duas execuções completas, 11 células de código, oito figuras e nenhum erro. A segunda execução reproduziu as mesmas métricas e decisão; as contribuições SHAP também passaram na verificação aditiva.

O envio do link dentro da plataforma DIO será feito pelo autor. Link a submeter: **https://github.com/theusbiel739/deteccao-fraudes-python**.

## Referências técnicas

- [scikit-learn: prevenção de vazamento com Pipeline](https://scikit-learn.org/stable/common_pitfalls.html).
- [scikit-learn: GridSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html).
- [scikit-learn: average_precision_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).
- [XGBoost: parâmetros de treinamento](https://xgboost.readthedocs.io/en/stable/parameter.html).
- [SHAP: LinearExplainer](https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html) e [TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html).
