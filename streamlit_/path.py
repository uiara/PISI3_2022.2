from pathlib import Path

import pandas as pd

# Pasta com os datasets, calculada a partir deste arquivo:
# o app funciona de qualquer diretório em que for executado.
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "dataset"


def data_path(nome_arquivo):
    return DATA_DIR / nome_arquivo


def load_data():
    return pd.read_parquet(data_path("dataset_streamlit.parquet"))
