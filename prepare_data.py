"""Descarga CDC Diabetes Health Indicators (UCI, id 891) y lo guarda en data/cdc_diabetes.csv.gz.

Se ejecuta una vez (necesita internet); train_model.py y la app solo leen el CSV comprimido.
Uso: python prepare_data.py
"""
import os

import certifi
from ucimlrepo import fetch_ucirepo

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(HERE, "data", "cdc_diabetes.csv.gz")


def main():
    # El Python de python.org en macOS no trae certificados raíz: se usan los de certifi para la descarga HTTPS
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    dataset = fetch_ucirepo(id=891).data
    # Mismas X e y que el notebook: las 21 características y Diabetes_binary (sin el identificador ID)
    data = dataset.features.assign(Diabetes_binary=dataset.targets.values.ravel())
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    data.to_csv(OUTPUT, index=False, compression="gzip")
    print(f"{len(data):,} registros guardados en {OUTPUT}")


if __name__ == "__main__":
    main()
