# Arquitectura


1. **Fuera de línea (scripts):** se descargan los datos, se entrenan los modelos y se guardan como artefactos en
   `data/` y `model/`.
2. **En línea (app):** `app.py` solo **carga** esos artefactos y predice. Nunca entrena. Los resultados de validación
   cruzada, de `GridSearchCV` y del análisis de threshold vienen de `LogisticRegresion_395699.ipynb` y viven como
   constantes en `app.py`.

```
DiabetesClassification/
├── app.py                 # App de Streamlit: dos pestañas (producto y reporte técnico)
├── components.py          # Componentes de interfaz reutilizables (tema, CSS, tablas, tarjetas, gráficas)
├── i18n.py                # Idioma de la interfaz (inglés/español): t("español", "English")
├── references.py          # Referencias del reporte
├── prepare_data.py        # Descarga CDC Diabetes Health Indicators de UCI (ucimlrepo) a data/cdc_diabetes.csv.gz
├── train_model.py         # Partición y entrenamiento de los clasificadores
├── requirements.txt
├── .streamlit/config.toml # Tema (colores claro/oscuro, fuentes IBM Plex)
├── notebooks/
│   └── LogisticRegresion_395699.ipynb  # Práctica: regresión logística y SGD, GridSearchCV y threshold
├── data/
│   └── cdc_diabetes.csv.gz  # Dataset de UCI: 21 características y Diabetes_binary (entrada de train_model.py y de la app)
└── model/
    └── classifiers.joblib   # Dummy, SGD y regresión logística (iniciales y optimizados) ajustados con todo Train
```

## `train_model.py`

| Función | Responsabilidad |
|---|---|
| `load_raw()` | Lee `data/cdc_diabetes.csv.gz`. |
| `split_data()` | Partición estratificada 80/20 del notebook (`random_state = 42`); devuelve los índices de Train y Test. |
| `make_sgd()`, `make_logistic()` | `Pipeline` de `StandardScaler` + `SGDClassifier(loss="log_loss")` o `LogisticRegression`. |
| `make_models()` | Los cinco modelos: `dummy`, `sgd_default`, `sgd`, `lr_default` y `lr` (el seleccionado). |

Los hiperparámetros son constantes (`BEST_SGD`, `BEST_LR`) elegidas con `GridSearchCV` en el notebook. El artefacto
pesa unos KB, porque los modelos lineales solo guardan coeficientes.

La app vuelve a calcular la partición con `split_data()`. Por eso sus métricas de Test coinciden con las del notebook
(regresión logística: accuracy 0.862, ROC-AUC 0.819, matriz `[[42635, 1032], [5954, 1115]]`).

## `app.py`

- **Carga cacheada:** `load_artifact()` (`@st.cache_resource`) y `load_data()` (`@st.cache_data`). `load_data()`
  marca cada fila como Train o Test y agrega las probabilidades de los modelos.
- **Pestaña Predicción:** contexto, threshold ajustable con su matriz de confusión en Test, casos al azar, calculadora
  de riesgo y alcance. La calculadora arranca con la moda de Train y la mediana del IMC, y muestra la contribución de
  cada respuesta al log-odds.
- **Pestaña Reporte técnico:** 17 secciones definidas en `SECTIONS`. `heading()` las numera y la barra lateral
  muestra el índice.

## Idiomas

La interfaz está en inglés y español. Cada texto visible se escribe en los dos idiomas junto al código que lo usa:
`t("texto", "text")` (`i18n.py`). El idioma por defecto es inglés. El selector está en la barra lateral y el idioma
queda en la URL (`?lang=es`). Los widgets usan claves estables (`key=`) y opciones independientes del idioma
(`format_func`), para que cambiar de idioma no reinicie la selección. Al agregar o cambiar un texto, escribir ambas
versiones.

## Qué regenerar cuando algo cambia

| Cambio | Ejecutar | Actualizar a mano en `app.py` |
|---|---|---|
| Partición o preprocesamiento | `train_model.py` | Constantes de CV, de tuning y de threshold |
| Hiperparámetros | `train_model.py` | Constantes de tuning |
| Versión de scikit-learn | `train_model.py` | — |
