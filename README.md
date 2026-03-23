
#  Modelo Predição de Churn com Machine Learning

##  Sobre o projeto

Este projeto tem como objetivo prever o **churn de clientes** (cancelamento) utilizando técnicas de Machine Learning.

Foi desenvolvido um pipeline completo, desde a análise exploratória até a validação **out-of-time (OOT)**, simulando um cenário real de produção.

---

## Problema de Negócio

Empresas que trabalham com clientes recorrentes (ex: telecom, bancos, SaaS) precisam identificar **quem tem maior chance de cancelar**.

Este modelo ajuda a:

* Reduzir churn
* Direcionar campanhas de retenção
* Melhorar receita



## Pipeline de Machine Learning

O projeto segue um fluxo completo:

### 1. Separação temporal (OOT)

* Treino: dados históricos
* OOT: última safra (simula produção)

### 2. Feature Selection

* Árvore de decisão para importância das variáveis
* Seleção baseada em 96% da importância acumulada

### 3. Feature Engineering

* Discretização com árvore
* One Hot Encoding

### 4. Modelagem

* Random Forest
* Otimização com GridSearchCV

### 5. Avaliação

* ROC AUC
* Acurácia
* Curva ROC (Treino, Teste, OOT)


##  Resultados

| Base   | AUC  |
| ------ | ---- |
| Treino | 0.84 |
| Teste  | 0.82 |
| OOT    | 0.83 |


✅ Modelo com **boa generalização**
✅ Baixo overfitting
✅ Estável ao longo do tempo


## Dados

O dataset utilizado neste projeto **não foi disponibilizado neste repositório**, pois trata-se de um arquivo de uso pessoal.

Para execução, recomenda-se utilizar um dataset de churn com estrutura semelhante.


## Tecnologias utilizadas

* Python
* Pandas
* Scikit-learn
* Feature-engine
* Matplotlib


## Como executar

```bash
pip install -r requirements.txt
python train_model.py
```


## Output

O modelo final é salvo em:

```
model.pkl
```


## Aprendizados

Neste projeto foram aplicados conceitos importantes como:

* Validação temporal (OOT)
* Feature selection baseada em importância
* Pipeline de Machine Learning
* Otimização de hiperparâmetros
* Avaliação robusta de modelos


##  Autor

Projeto desenvolvido por [Bruna Ritielli]

Este projeto foi construído durante meus estudos em Machine Learning, com base na metodologia ensinada por Teo Me Why, sendo adaptado e estruturado por mim como um pipeline completo voltado para problemas reais de negócio.
