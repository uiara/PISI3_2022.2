# Previsão de Sobrevivência de Pacientes em UTI

Projeto da disciplina **Projeto Interdisciplinar para Sistemas de Informação III (PISI3)**, semestre 2022.2, do curso de Sistemas de Informação da UFRPE.

O objetivo é prever se um paciente internado em uma Unidade de Terapia Intensiva (UTI) sobrevive à internação, a partir de dados clínicos coletados antes e durante as primeiras 24 horas na unidade. Esse tipo de previsão pode apoiar decisões sobre a continuidade do tratamento ou a opção por cuidados paliativos.

## Dados

Usamos o dataset **Patient Survival Prediction**, disponível no [Kaggle](https://www.kaggle.com/competitions/patient-survival-prediction/data). Ele traz cerca de 90 mil internações com idade, histórico médico, sinais vitais, exames laboratoriais e escores APACHE. A variável alvo é `hospital_death`.

O descritivo de cada coluna está em [`data/dicionario_dados.md`](data/dicionario_dados.md).

A pasta `data/dataset/` já traz as versões tratadas em Parquet que o app usa: colunas renomeadas, valores nulos tratados, One Hot Encoding, preenchimento pela média ou mediana e balanceamento com SMOTEENN. O CSV original não está no repositório: para rodar os notebooks a partir dele, baixe-o no Kaggle e salve como `data/dataset/dataset.csv`.

## Técnicas utilizadas

- Análise exploratória e de correlação
- Clusterização (método do cotovelo para escolher o número de grupos)
- Classificação com KNN, Árvore de Decisão, Random Forest, Gradient Boosting, Naive Bayes, Regressão Logística, SVM e Redes Neurais
- Balanceamento de classes com SMOTEENN

## Como rodar o app

O app em Streamlit reúne a análise exploratória e os modelos em páginas interativas.

```bash
git clone https://github.com/uiara/PISI3_2022.2.git
cd PISI3_2022.2
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_/app.py
```

O app abre em `http://localhost:8501`. As páginas dos modelos treinam os classificadores na hora, então podem levar alguns minutos para carregar.

## Estrutura do repositório

```
data/          notebooks e scripts de tratamento e análise dos dados
  dataset/     datasets tratados (Parquet)
model/         scripts de treino dos modelos
streamlit_/    aplicação Streamlit (app.py é o ponto de entrada)
```

## Equipe

- Bianka Uiara ([@uiara](https://github.com/uiara))
- Arquimedes
- Leonardo Jorge ([@LEONARDOJORGE98](https://github.com/LEONARDOJORGE98))
- Wanderson Moura
