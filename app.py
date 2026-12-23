"""App de Streamlit: clasificación del riesgo de diabetes con los CDC Diabetes Health Indicators.

Solo carga los artefactos de model/ y data/ (generados por prepare_data.py y train_model.py) y predice.
Los textos están en español e inglés: t("español", "English"), ver i18n.py.
Uso: streamlit run app.py
"""
import os
from functools import partial

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)

from components import callout, caption, cards, heading, inject_styles, pdf_button, references, table, theme_tokens, toc
from i18n import init_language, language_selector, t
from references import REFERENCES
from train_model import FEATURES, TARGET, load_raw, split_data

HERE = os.path.dirname(os.path.abspath(__file__))
UCI_URL = "https://doi.org/10.24432/C53919"

init_language()
st.set_page_config(page_title=t("Riesgo de diabetes — clasificación", "Diabetes risk — classification"),
                   layout="centered")

tokens = theme_tokens()
inject_styles(tokens)

SECTIONS = [
    ("introduccion", t("Introducción", "Introduction")),
    ("inspeccion", t("Inspección inicial", "Initial inspection")),
    ("objetivo", t("Variable objetivo y desbalance", "Target variable and imbalance")),
    ("particion", t("Partición Train/Test", "Train/Test split")),
    ("eda", t("Análisis exploratorio (Train)", "Exploratory analysis (Train)")),
    ("preprocesamiento", t("Preprocesamiento y Pipelines", "Preprocessing and Pipelines")),
    ("modelos", t("Modelos", "Models")),
    ("cv", t("Validación cruzada inicial", "Initial cross-validation")),
    ("confusion", t("Matriz de confusión", "Confusion matrix")),
    ("roc", t("Curva ROC y ROC-AUC", "ROC curve and ROC-AUC")),
    ("tuning", t("Ajuste de hiperparámetros", "Hyperparameter tuning")),
    ("seleccion", t("Selección del modelo final", "Final model selection")),
    ("threshold", t("Análisis del threshold", "Threshold analysis")),
    ("test", t("Evaluación final en Test", "Final evaluation on Test")),
    ("errores", t("Análisis de errores", "Error analysis")),
    ("conclusiones", t("Conclusiones", "Conclusions")),
    ("referencias", t("Referencias", "References")),
]
heading = partial(heading, sections=SECTIONS)
TUNED = t("optimizado", "tuned")
MODEL_NAMES = {
    "dummy": "DummyClassifier", "sgd_default": t("SGDClassifier (inicial)", "SGDClassifier (initial)"),
    "sgd": f"SGDClassifier ({TUNED})", "lr_default": t("LogisticRegression (inicial)", "LogisticRegression (initial)"),
    "lr": f"LogisticRegression ({TUNED})",
}
CLASS_NAMES = {0: t("Sin diabetes", "No diabetes"), 1: t("Prediabetes o diabetes", "Prediabetes or diabetes")}
METRIC_HEADER = [t("Modelo", "Model"), "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]

# Etiquetas de las variables (descripciones de UCI y del codebook de BRFSS)
FEATURE_LABELS = {
    "HighBP": t("Presión arterial alta", "High blood pressure"),
    "HighChol": t("Colesterol alto", "High cholesterol"),
    "CholCheck": t("Revisión de colesterol en 5 años", "Cholesterol check in 5 years"),
    "BMI": t("Índice de masa corporal (BMI)", "Body mass index (BMI)"),
    "Smoker": t("Fumó al menos 100 cigarrillos", "Smoked at least 100 cigarettes"),
    "Stroke": t("Ha tenido un derrame cerebral", "Has had a stroke"),
    "HeartDiseaseorAttack": t("Enfermedad coronaria o infarto", "Coronary heart disease or heart attack"),
    "PhysActivity": t("Actividad física (30 días)", "Physical activity (30 days)"),
    "Fruits": t("Fruta al menos 1 vez al día", "Fruit at least once a day"),
    "Veggies": t("Verdura al menos 1 vez al día", "Vegetables at least once a day"),
    "HvyAlcoholConsump": t("Consumo excesivo de alcohol", "Heavy alcohol consumption"),
    "AnyHealthcare": t("Cuenta con seguro médico", "Has health care coverage"),
    "NoDocbcCost": t("No fue al médico por el costo", "Skipped a doctor because of cost"),
    "GenHlth": t("Salud general (1 excelente – 5 mala)", "General health (1 excellent – 5 poor)"),
    "MentHlth": t("Días de mala salud mental (30 días)", "Days of poor mental health (30 days)"),
    "PhysHlth": t("Días de mala salud física (30 días)", "Days of poor physical health (30 days)"),
    "DiffWalk": t("Dificultad para caminar o subir escaleras", "Difficulty walking or climbing stairs"),
    "Sex": t("Sexo (1 = hombre)", "Sex (1 = male)"),
    "Age": t("Edad (13 categorías)", "Age (13 categories)"),
    "Education": t("Escolaridad (1–6)", "Education (1–6)"),
    "Income": t("Ingreso (1–8)", "Income (1–8)"),
}
AGE_BANDS = ["18–24", "25–29", "30–34", "35–39", "40–44", "45–49", "50–54", "55–59", "60–64", "65–69", "70–74", "75–79",
             t("80 o más", "80 or older")]
GENHLTH = t(["Excelente", "Muy buena", "Buena", "Regular", "Mala"], ["Excellent", "Very good", "Good", "Fair", "Poor"])
EDUCATION = t(["Nunca asistió o solo kínder", "Primaria (grados 1–8)", "Secundaria incompleta (grados 9–11)",
               "Preparatoria terminada (grado 12 o GED)", "Universidad o técnica, 1 a 3 años", "Universidad, 4 años o más"],
              ["Never attended or kindergarten only", "Elementary (grades 1–8)", "Some high school (grades 9–11)",
               "High school graduate (grade 12 or GED)", "Some college or technical school (1–3 years)",
               "College graduate (4 years or more)"])
INCOME = [t("Menos de $10,000", "Less than $10,000"), "$10,000–$15,000", "$15,000–$20,000", "$20,000–$25,000",
          "$25,000–$35,000", "$35,000–$50,000", "$50,000–$75,000", t("$75,000 o más", "$75,000 or more")]


def scores(y_true, y_pred, y_prob):
    return {"accuracy": accuracy_score(y_true, y_pred), "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred), "f1": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_prob)}


@st.cache_resource
def load_artifact():
    return joblib.load(os.path.join(HERE, "model", "classifiers.joblib"))


@st.cache_data
def load_data():
    """Dataset con la columna split y la probabilidad de cada modelo (prob_<modelo>)."""
    df = load_raw()
    train_idx, _ = split_data(df)
    df["split"] = "test"
    df.loc[train_idx, "split"] = "train"
    for name, model in load_artifact()["models"].items():
        df[f"prob_{name}"] = model.predict_proba(df[FEATURES])[:, 1]
    return df


def confusion_chart(cm, height=220):
    """Matriz de confusión como mapa de calor con los conteos."""
    labels = [t("Negativo (0)", "Negative (0)"), t("Positivo (1)", "Positive (1)")]
    cells = pd.DataFrame([(labels[i], labels[j], int(cm[i, j])) for i in range(2) for j in range(2)],
                         columns=["actual", "predicted", "count"])
    base = alt.Chart(cells).encode(
        x=alt.X("predicted:N", title=t("Predicción", "Predicted"), sort=labels, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("actual:N", title=t("Real", "Actual"), sort=labels),
    )
    return (base.mark_rect().encode(color=alt.Color("count:Q", scale=alt.Scale(scheme="purples"), legend=None))
            + base.mark_text(fontSize=15, fontWeight=600).encode(
                text=alt.Text("count:Q", format=","),
                color=alt.condition(alt.datum.count > cells["count"].max() / 2, alt.value("white"), alt.value("black")),
            )).properties(height=height)


artifact = load_artifact()
models, threshold = artifact["models"], artifact["threshold"]
selected = models[artifact["selected"]]
df = load_data()
train, test = df[df["split"] == "train"], df[df["split"] == "test"]
y_test = test[TARGET].to_numpy()
test_pred = (test["prob_lr"] >= threshold).astype(int).to_numpy()
lr_test = scores(y_test, test_pred, test["prob_lr"])
cm_test = confusion_matrix(y_test, test_pred)
prevalence = float(train[TARGET].mean())

with st.sidebar:
    language_selector()
    st.divider()
    toc(SECTIONS, t("Reporte técnico", "Technical report"))
    st.divider()
    pdf_button(t("Descargar PDF", "Download PDF"), tokens)
    st.caption(t("Abre la pestaña Reporte técnico y elige «Guardar como PDF» en el diálogo de impresión: portada y una "
                 "sección por página, en horizontal.",
                 "Open the Technical report tab and choose “Save as PDF” in the print dialog: a cover page and one "
                 "section per page, in landscape."))

tab_product, tab_report = st.tabs([t("Predicción", "Prediction"), t("Reporte técnico", "Technical report")])

with tab_report:
    st.html(t("""
    <header>
      <h1 class="nb-title">Clasificando el riesgo de diabetes con indicadores de salud</h1>
      <p class="nb-description">Regresión logística y un clasificador SGD sobre 21 indicadores de salud y estilo de vida
      de una encuesta de los CDC para identificar a las personas con prediabetes o diabetes.</p>
      <p class="nb-meta"><span>Andrea Rodríguez · 395699</span><span>Universidad Autónoma de Chihuahua</span><span>Machine Learning</span></p>
      <ul class="nb-tags"><li>machine learning</li><li>clasificación</li><li>regresión logística</li><li>clases desbalanceadas</li><li>scikit-learn</li></ul>
    </header>
    """, """
    <header>
      <h1 class="nb-title">Classifying diabetes risk with health indicators</h1>
      <p class="nb-description">Logistic regression and an SGD classifier on 21 health and lifestyle indicators from a
      CDC survey to identify people with prediabetes or diabetes.</p>
      <p class="nb-meta"><span>Andrea Rodríguez · 395699</span><span>Universidad Autónoma de Chihuahua</span><span>Machine Learning</span></p>
      <ul class="nb-tags"><li>machine learning</li><li>classification</li><li>logistic regression</li><li>imbalanced classes</li><li>scikit-learn</li></ul>
    </header>
    """))

    heading("introduccion")
    st.markdown(t(
        "La diabetes suele avanzar sin síntomas durante años. Una herramienta que, a partir de respuestas sencillas sobre "
        "salud y hábitos, señale a quién conviene hacerle una prueba de glucosa permitiría detectarla antes. El objetivo "
        "es **clasificar** a cada persona en una de dos clases, sin diabetes (0) o con prediabetes o diabetes (1), a "
        "partir de 21 indicadores: un problema de **clasificación binaria** supervisada, porque cada registro ya tiene "
        "su etiqueta.\n\n"
        "Flujo: Datos → Inspección → Variable objetivo → Partición estratificada → EDA solo en Train → Pipeline → "
        "Modelos → Validación cruzada → Matriz de confusión y ROC → Ajuste de hiperparámetros → Threshold → Test → "
        "Análisis de errores.",
        "Diabetes often progresses without symptoms for years. A tool that, from simple answers about health and "
        "habits, flags who should get a glucose test would make earlier detection possible. The goal is to "
        "**classify** each person into one of two classes, no diabetes (0) or prediabetes or diabetes (1), from 21 "
        "indicators: a supervised **binary classification** problem, because every record already has its label.\n\n"
        "Workflow: Data → Inspection → Target variable → Stratified split → EDA on Train only → Pipeline → Models → "
        "Cross-validation → Confusion matrix and ROC → Hyperparameter tuning → Threshold → Test → Error analysis.",
    ))
    callout(
        "result", t("Resultado", "Result"),
        t(f"La regresión logística optimizada (C = {artifact['params']['lr']['C']}) obtiene en Test un ROC-AUC de "
          f"<mark>{lr_test['roc_auc']:.3f}</mark>: separa bien las clases. Con el threshold estándar de 0.5, sin "
          f"embargo, solo detecta {lr_test['recall']:.0%} de los casos positivos (Recall), y bajar el threshold a 0.3 "
          "lo eleva a 43% en validación cruzada. El accuracy (86%) apenas supera al de predecir siempre «sin diabetes».",
          f"The tuned logistic regression (C = {artifact['params']['lr']['C']}) reaches a Test ROC-AUC of "
          f"<mark>{lr_test['roc_auc']:.3f}</mark>: it separates the classes well. With the standard 0.5 threshold, "
          f"however, it only detects {lr_test['recall']:.0%} of the positive cases (Recall), and lowering the threshold "
          "to 0.3 raises that to 43% in cross-validation. Accuracy (86%) barely beats always predicting “no diabetes”."),
    )

    heading("inspeccion")
    duplicated = int(df[FEATURES].duplicated().sum())
    binary_cols = [c for c in FEATURES if df[c].nunique() == 2]
    other_cols = [c for c in FEATURES if c not in binary_cols]
    st.markdown(t(
        f"- **Dataset:** CDC Diabetes Health Indicators (UCI, id 891): {len(df):,} personas encuestadas por el "
        "Behavioral Risk Factor Surveillance System (BRFSS) de los CDC, con 21 características, todas enteras.\n"
        "- **Faltantes:** ninguno.\n"
        f"- **Filas idénticas:** {duplicated:,} ({duplicated / len(df):.1%}). No son necesariamente duplicados: cada "
        "registro original tiene su propio identificador, y con 21 respuestas casi todas binarias o en escalas cortas "
        "es esperable que personas distintas den las mismas respuestas. Se conservan.\n"
        f"- **Binarias ({len(binary_cols)}):** {', '.join(f'`{c}`' for c in binary_cols)}.\n"
        f"- **Ordinales o discretas ({len(other_cols)}):** `BMI` (entero), `GenHlth` (1–5), `MentHlth` y `PhysHlth` "
        "(días, 0–30), `Age` (13 categorías de 5 años, no la edad exacta), `Education` (1–6) e `Income` (1–8).",
        f"- **Dataset:** CDC Diabetes Health Indicators (UCI, id 891): {len(df):,} people surveyed by the CDC's "
        "Behavioral Risk Factor Surveillance System (BRFSS), with 21 features, all integers.\n"
        "- **Missing values:** none.\n"
        f"- **Identical rows:** {duplicated:,} ({duplicated / len(df):.1%}). They are not necessarily duplicates: "
        "each original record has its own identifier, and with 21 answers that are almost all binary or on short "
        "scales, different people giving the same answers is expected. They are kept.\n"
        f"- **Binary ({len(binary_cols)}):** {', '.join(f'`{c}`' for c in binary_cols)}.\n"
        f"- **Ordinal or discrete ({len(other_cols)}):** `BMI` (integer), `GenHlth` (1–5), `MentHlth` and `PhysHlth` "
        "(days, 0–30), `Age` (13 five-year categories, not the exact age), `Education` (1–6) and `Income` (1–8).",
    ))

    heading("objetivo")
    counts = df[TARGET].value_counts().sort_index()
    st.markdown(t(
        f"`Diabetes_binary`: **0** = sin diabetes ({counts[0]:,}, {counts[0] / len(df):.1%}) y **1** = prediabetes o "
        f"diabetes ({counts[1]:,}, {counts[1] / len(df):.1%}). La clase positiva agrupa prediabetes y diabetes.",
        f"`Diabetes_binary`: **0** = no diabetes ({counts[0]:,}, {counts[0] / len(df):.1%}) and **1** = prediabetes or "
        f"diabetes ({counts[1]:,}, {counts[1] / len(df):.1%}). The positive class combines prediabetes and diabetes.",
    ))
    callout(
        "warning", t("Clases desbalanceadas", "Imbalanced classes"),
        t(f"Un modelo que predijera siempre «sin diabetes» tendría un accuracy de {counts[0] / len(df):.1%} sin detectar "
          "un solo caso. Por eso se evalúan también Precision, Recall, F1 y ROC-AUC, y el ROC-AUC es la métrica para "
          "elegir hiperparámetros.",
          f"A model that always predicted “no diabetes” would have an accuracy of {counts[0] / len(df):.1%} without "
          "detecting a single case. That is why Precision, Recall, F1 and ROC-AUC are also evaluated, and ROC-AUC is "
          "the metric used to choose hyperparameters."),
    )

    heading("particion")
    st.markdown(t(
        f"Partición **estratificada** 80/20 (`stratify=y`, `random_state=42`): Train con {len(train):,} personas y Test "
        f"con {len(test):,}. La proporción de positivos es la misma en ambos ({train[TARGET].mean():.2%} y "
        f"{test[TARGET].mean():.2%}). A partir de aquí, Test queda aislado: no se usa para el EDA, para elegir modelos o "
        "hiperparámetros ni para fijar el threshold.",
        f"**Stratified** 80/20 split (`stratify=y`, `random_state=42`): Train with {len(train):,} people and Test with "
        f"{len(test):,}. The share of positives is the same in both ({train[TARGET].mean():.2%} and "
        f"{test[TARGET].mean():.2%}). From here on, Test is held out: it is not used for the EDA, to choose models or "
        "hyperparameters, or to set the threshold.",
    ))

    heading("eda")
    RATE = t("Proporción de positivos", "Share of positives")
    bmi = train.assign(bmi_bin=train["BMI"].clip(upper=60) // 2 * 2)
    bmi_density = (bmi.groupby([TARGET, "bmi_bin"]).size().rename("n").reset_index()
                   .assign(share=lambda d: d["n"] / d.groupby(TARGET)["n"].transform("sum"),
                           cls=lambda d: d[TARGET].map(CLASS_NAMES)))
    st.altair_chart(
        alt.Chart(bmi_density).mark_line(interpolate="step-after").encode(
            x=alt.X("bmi_bin:Q", title=t("BMI (valores > 60 agrupados en 60)", "BMI (values > 60 grouped at 60)")),
            y=alt.Y("share:Q", title=t("Proporción dentro de la clase", "Share within class"), axis=alt.Axis(format="%")),
            color=alt.Color("cls:N", legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("cls:N", title=t("Clase", "Class")), alt.Tooltip("bmi_bin:Q", title="BMI"),
                     alt.Tooltip("share:Q", format=".1%", title=t("Proporción", "Share"))],
        ).properties(height=240),
        width="stretch",
    )
    bmi_median = train.groupby(TARGET)["BMI"].median()
    caption(t(f"Distribución del BMI por clase (Train). La mediana es de {bmi_median[0]:.0f} sin diabetes y "
              f"{bmi_median[1]:.0f} con prediabetes o diabetes. Hay {int((train['BMI'] > 60).sum())} personas con BMI "
              f"mayor que 60 (máximo {int(train['BMI'].max())}); no se eliminan automáticamente, porque pueden ser "
              "valores válidos. La asociación no implica que el BMI cause diabetes.",
              f"BMI distribution by class (Train). The median is {bmi_median[0]:.0f} without diabetes and "
              f"{bmi_median[1]:.0f} with prediabetes or diabetes. There are {int((train['BMI'] > 60).sum())} people with "
              f"BMI above 60 (maximum {int(train['BMI'].max())}); they are not removed automatically, because they can "
              "be valid values. The association does not mean that BMI causes diabetes."))

    col_a, col_b = st.columns(2)
    with col_a:
        age_rate = train.groupby("Age")[TARGET].mean().rename("rate").reset_index().assign(band=lambda d: d["Age"].map(
            lambda a: AGE_BANDS[a - 1]))
        st.altair_chart(
            alt.Chart(age_rate).mark_bar().encode(
                x=alt.X("band:N", sort=AGE_BANDS, title=t("Edad", "Age"), axis=alt.Axis(labelAngle=-45)),
                y=alt.Y("rate:Q", title=RATE, axis=alt.Axis(format="%")),
                tooltip=[alt.Tooltip("band:N", title=t("Edad", "Age")), alt.Tooltip("rate:Q", format=".1%", title=RATE)],
            ).properties(height=260),
            width="stretch",
        )
    with col_b:
        gen_rate = train.groupby("GenHlth")[TARGET].mean().rename("rate").reset_index().assign(
            label=lambda d: d["GenHlth"].map(lambda g: GENHLTH[g - 1]))
        st.altair_chart(
            alt.Chart(gen_rate).mark_bar().encode(
                x=alt.X("label:N", sort=GENHLTH, title=t("Salud general percibida", "Self-rated general health"),
                        axis=alt.Axis(labelAngle=-45)),
                y=alt.Y("rate:Q", title=RATE, axis=alt.Axis(format="%")),
                tooltip=[alt.Tooltip("label:N", title="GenHlth"), alt.Tooltip("rate:Q", format=".1%", title=RATE)],
            ).properties(height=260),
            width="stretch",
        )
    age_values = train.groupby("Age")[TARGET].mean()
    caption(t(f"Izquierda: proporción de positivos por categoría de edad; crece de {age_values[1]:.1%} (18–24) a "
              f"{age_values.max():.1%} ({AGE_BANDS[age_values.idxmax() - 1]}) y baja ligeramente después. Derecha: por "
              f"salud general percibida, de {gen_rate['rate'].iloc[0]:.1%} («excelente») a {gen_rate['rate'].iloc[-1]:.1%} "
              "(«mala»). Ambas relaciones son monótonas o casi, así que un modelo lineal puede aprovecharlas.",
              f"Left: share of positives by age category; it rises from {age_values[1]:.1%} (18–24) to "
              f"{age_values.max():.1%} ({AGE_BANDS[age_values.idxmax() - 1]}) and dips slightly afterwards. Right: by "
              f"self-rated general health, from {gen_rate['rate'].iloc[0]:.1%} (“excellent”) to "
              f"{gen_rate['rate'].iloc[-1]:.1%} (“poor”). Both relationships are monotonic or nearly so, so a linear "
              "model can use them."))

    binary_rates = pd.DataFrame([{"feature": FEATURE_LABELS[c], "value": v, "rate": train.loc[train[c] == v, TARGET].mean()}
                                 for c in binary_cols for v in (0, 1)])
    binary_rates["answer"] = binary_rates["value"].map({0: t("No (0)", "No (0)"), 1: t("Sí (1)", "Yes (1)")})
    order = (binary_rates.pivot(index="feature", columns="value", values="rate").pipe(lambda p: p[1] - p[0])
             .sort_values(ascending=False).index.tolist())
    st.altair_chart(
        alt.Chart(binary_rates).mark_bar().encode(
            x=alt.X("rate:Q", title=RATE, axis=alt.Axis(format="%")), y=alt.Y("feature:N", sort=order, title=None),
            yOffset="answer:N", color=alt.Color("answer:N", legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("feature:N", title=t("Variable", "Variable")),
                     alt.Tooltip("answer:N", title=t("Respuesta", "Answer")),
                     alt.Tooltip("rate:Q", format=".1%", title=RATE)],
        ).properties(height=460),
        width="stretch",
    )
    bp = train.groupby("HighBP")[TARGET].mean()
    chol = train.groupby("HighChol")[TARGET].mean()
    act = train.groupby("PhysActivity")[TARGET].mean()
    caption(t(f"Proporción de positivos según cada variable binaria (Train). Con presión arterial alta, la proporción "
              f"pasa de {bp[0]:.1%} a {bp[1]:.1%}; con colesterol alto, de {chol[0]:.1%} a {chol[1]:.1%}. Quienes hacen "
              f"actividad física tienen menos casos ({act[1]:.1%} frente a {act[0]:.1%}). Son asociaciones, no causas, "
              "pero una variable puede ser útil para predecir aunque no sea causal.",
              f"Share of positives by each binary variable (Train). With high blood pressure, the share goes from "
              f"{bp[0]:.1%} to {bp[1]:.1%}; with high cholesterol, from {chol[0]:.1%} to {chol[1]:.1%}. People who are "
              f"physically active have fewer cases ({act[1]:.1%} vs {act[0]:.1%}). These are associations, not causes, "
              "but a variable can be useful for prediction without being causal."))

    corr = train[FEATURES].corrwith(train[TARGET]).sort_values(ascending=False)
    corr_frame = corr.rename("r").reset_index().rename(columns={"index": "Variable"})
    st.altair_chart(
        alt.Chart(corr_frame).mark_bar().encode(
            x=alt.X("r:Q", title=t("Correlación de Pearson con Diabetes_binary", "Pearson correlation with Diabetes_binary")),
            y=alt.Y("Variable:N", sort=None, title=None),
            tooltip=["Variable", alt.Tooltip("r:Q", format=".3f")],
        ).properties(height=420),
        width="stretch",
    )
    caption(t(f"Correlación con la variable objetivo en Train. Las más asociadas son `GenHlth` ({corr['GenHlth']:.2f}), "
              f"`HighBP` ({corr['HighBP']:.2f}), `DiffWalk` ({corr['DiffWalk']:.2f}) y `BMI` ({corr['BMI']:.2f}); el "
              f"ingreso tiene la correlación negativa más fuerte ({corr['Income']:.2f}). Ninguna variable se elimina por "
              "tener una correlación baja: Pearson solo mide relaciones lineales y una variable puede aportar en "
              "combinación con otras.",
              f"Correlation with the target in Train. The most associated are `GenHlth` ({corr['GenHlth']:.2f}), "
              f"`HighBP` ({corr['HighBP']:.2f}), `DiffWalk` ({corr['DiffWalk']:.2f}) and `BMI` ({corr['BMI']:.2f}); "
              f"income has the strongest negative correlation ({corr['Income']:.2f}). No variable is dropped for a low "
              "correlation: Pearson only measures linear relationships and a variable can contribute in combination "
              "with others."))

    heading("preprocesamiento")
    st.markdown(t(
        "- **Escalamiento:** `StandardScaler` dentro de un `Pipeline`, de modo que la media y la desviación estándar se "
        "calculan solo con la parte de entrenamiento de cada fold. Ajustarlo antes de la validación cruzada filtraría "
        "información de los folds de validación.\n"
        "- **Por qué escalar:** SGD avanza por el gradiente, y con variables en escalas muy distintas (BMI hasta 98, "
        "binarias en 0/1) converge peor; la regularización de ambos modelos también penaliza los coeficientes según "
        "la escala de cada variable.\n"
        "- **Qué se escala:** el Pipeline del notebook aplica `StandardScaler` a las 21 columnas, incluidas las binarias. "
        "Escalar una variable 0/1 no cambia la información que contiene, solo la escala de su coeficiente.\n"
        "- **Sin imputación ni codificación:** no hay faltantes y todas las variables ya son numéricas.",
        "- **Scaling:** `StandardScaler` inside a `Pipeline`, so that the mean and standard deviation are computed only "
        "on the training part of each fold. Fitting it before cross-validation would leak information from the "
        "validation folds.\n"
        "- **Why scale:** SGD follows the gradient, and with variables on very different scales (BMI up to 98, binary "
        "ones at 0/1) it converges worse; the regularization of both models also penalizes coefficients according to "
        "each variable's scale.\n"
        "- **What is scaled:** the notebook's Pipeline applies `StandardScaler` to all 21 columns, including the binary "
        "ones. Scaling a 0/1 variable does not change the information it holds, only the scale of its coefficient.\n"
        "- **No imputation or encoding:** there are no missing values and every variable is already numeric.",
    ))

    heading("modelos")
    st.markdown(t(
        "- **DummyClassifier** (`strategy=\"most_frequent\"`): predice siempre la clase 0. Es el baseline: no aprende "
        "nada de las características.\n"
        "- **SGDClassifier** (`loss=\"log_loss\"`): clasificador lineal con pérdida logística entrenado con descenso de "
        "gradiente estocástico. La pérdida logística penaliza sobre todo las predicciones muy seguras de la clase "
        "equivocada.\n"
        "- **LogisticRegression** (`max_iter=2000`): estima P(y = 1 | X) aplicando la función sigmoide a una "
        "combinación lineal de las características; la clase predicha es 1 si esa probabilidad es de al menos 0.5.",
        "- **DummyClassifier** (`strategy=\"most_frequent\"`): always predicts class 0. It is the baseline: it learns "
        "nothing from the features.\n"
        "- **SGDClassifier** (`loss=\"log_loss\"`): a linear classifier with logistic loss trained by stochastic "
        "gradient descent. The logistic loss especially penalizes very confident predictions of the wrong class.\n"
        "- **LogisticRegression** (`max_iter=2000`): estimates P(y = 1 | X) by applying the sigmoid function to a "
        "linear combination of the features; the predicted class is 1 if that probability is at least 0.5.",
    ))

    heading("cv")
    st.markdown(t("`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` sobre Train: cada fold conserva la "
                  "proporción de clases.",
                  "`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on Train: each fold keeps the class "
                  "proportions."))
    # Resultados de LogisticRegresion_395699.ipynb (media ± desviación estándar de los 5 folds)
    table(METRIC_HEADER, [
        ("DummyClassifier", "0.8607 ± 0.0000", "0.0000", "0.0000", "0.0000", "0.5000"),
        ("SGDClassifier", "0.8622 ± 0.0015", "0.5234 ± 0.0265", "0.1589 ± 0.0372", "0.2405 ± 0.0422", "0.8181 ± 0.0022"),
        ("LogisticRegression", "0.8639 ± 0.0008", "0.5391 ± 0.0098", "0.1580 ± 0.0066", "0.2443 ± 0.0085",
         "0.8228 ± 0.0014"),
    ], best=2, note=t("Validación cruzada con parámetros iniciales. El Dummy tiene Precision indefinida (no predice "
                      "positivos) y se reporta como 0.",
                      "Cross-validation with initial parameters. The Dummy's Precision is undefined (it predicts no "
                      "positives) and is reported as 0."))
    st.markdown(t(
        "- **Ambos modelos superan al baseline** en todas las métricas que importan: ROC-AUC de 0.82 frente a 0.50, y "
        "Recall y F1 mayores que 0. En accuracy la diferencia es mínima (86.4% frente a 86.1%), porque el baseline ya "
        "acierta casi siempre con la clase mayoritaria.\n"
        "- **LogisticRegression es ligeramente mejor y más estable:** mayor ROC-AUC y desviaciones entre folds de 3 a 6 "
        "veces menores que SGD.\n"
        "- **El Recall es bajo en ambos (~16%)** con el threshold de 0.5: la mayoría de los positivos tienen una "
        "probabilidad estimada menor que 0.5.",
        "- **Both models beat the baseline** on every metric that matters: ROC-AUC of 0.82 vs 0.50, and Recall and F1 "
        "above 0. In accuracy the difference is minimal (86.4% vs 86.1%), because the baseline is already almost "
        "always right with the majority class.\n"
        "- **LogisticRegression is slightly better and more stable:** higher ROC-AUC and fold-to-fold deviations 3 to "
        "6 times smaller than SGD.\n"
        "- **Recall is low for both (~16%)** at the 0.5 threshold: most positives get an estimated probability below "
        "0.5.",
    ))

    heading("confusion")
    st.markdown(t("Predicciones *out-of-fold* de Train con `cross_val_predict` (threshold 0.5):",
                  "*Out-of-fold* Train predictions with `cross_val_predict` (threshold 0.5):"))
    col_a, col_b = st.columns(2)
    with col_a:
        st.altair_chart(confusion_chart(np.array([[170849, 3818], [23810, 4467]])).properties(title="LogisticRegression"),
                        width="stretch")
    with col_b:
        st.altair_chart(confusion_chart(np.array([[170476, 4191], [23783, 4494]])).properties(title="SGDClassifier"),
                        width="stretch")
    caption(t("Matrices de confusión de validación cruzada en Train con los parámetros iniciales.",
              "Cross-validation confusion matrices on Train with the initial parameters."))
    st.markdown(t(
        "- **Falso negativo:** una persona con prediabetes o diabetes que el modelo clasifica como sana. Es el error "
        "más costoso en un tamizaje, porque esa persona no recibiría la prueba de confirmación.\n"
        "- **Falso positivo:** una persona sin diabetes que el modelo señala como positiva. Su costo es una prueba de "
        "glucosa innecesaria.\n"
        "- Con threshold 0.5, la regresión logística deja pasar **23,810 de 28,277 positivos** (84%): los dos errores "
        "no tienen la misma importancia, y eso motiva el análisis del threshold.\n"
        "- **Precision** = TP / (TP + FP): de los señalados como positivos, cuántos lo son. **Recall** = TP / (TP + FN): "
        "de los positivos reales, cuántos se detectan. **F1** es su media armónica.",
        "- **False negative:** a person with prediabetes or diabetes whom the model classifies as healthy. It is the "
        "costliest error in screening, because that person would not get the confirmation test.\n"
        "- **False positive:** a person without diabetes whom the model flags as positive. Its cost is an unnecessary "
        "glucose test.\n"
        "- At the 0.5 threshold, logistic regression misses **23,810 of 28,277 positives** (84%): the two errors do not "
        "matter equally, which motivates the threshold analysis.\n"
        "- **Precision** = TP / (TP + FP): of those flagged as positive, how many are. **Recall** = TP / (TP + FN): of "
        "the actual positives, how many are detected. **F1** is their harmonic mean.",
    ))

    heading("roc")
    st.markdown(t(
        "La curva ROC relaciona la tasa de verdaderos positivos, TPR = TP / (TP + FN), con la de falsos positivos, "
        "FPR = FP / (FP + TN), para todos los thresholds posibles. La diagonal es un clasificador al azar, y el ROC-AUC "
        "resume la curva en un número: la probabilidad de que el modelo asigne a un positivo al azar una probabilidad "
        "mayor que a un negativo al azar. No depende de un único threshold.",
        "The ROC curve relates the true positive rate, TPR = TP / (TP + FN), to the false positive rate, "
        "FPR = FP / (FP + TN), across every possible threshold. The diagonal is a random classifier, and ROC-AUC "
        "summarizes the curve in one number: the probability that the model gives a random positive a higher "
        "probability than a random negative. It does not depend on a single threshold.",
    ))
    table([t("Modelo", "Model"), t("ROC-AUC (CV, out-of-fold)", "ROC-AUC (CV, out-of-fold)")],
          [("LogisticRegression", "0.823"), ("SGDClassifier", "0.818"), ("DummyClassifier", "0.500")], best=0,
          note=t("La curva ROC en Test, con los modelos finales, está en la sección de evaluación final.",
                 "The ROC curve on Test, with the final models, is in the final evaluation section."))

    heading("tuning")
    st.markdown(t(
        "`GridSearchCV` con los mismos folds, ROC-AUC como métrica y `refit=True`, solo sobre Train:\n"
        "- **SGDClassifier:** `alpha` ∈ {1e-5, 1e-4, 1e-3} (intensidad de la regularización) × `penalty` ∈ {L1, L2}. "
        "L1 puede llevar coeficientes exactamente a 0; L2 los reduce sin anularlos.\n"
        "- **LogisticRegression:** `C` ∈ {0.01, 0.1, 1, 10, 100}, el inverso de la regularización: C pequeño, "
        "regularización fuerte.",
        "`GridSearchCV` with the same folds, ROC-AUC as the metric and `refit=True`, on Train only:\n"
        "- **SGDClassifier:** `alpha` ∈ {1e-5, 1e-4, 1e-3} (regularization strength) × `penalty` ∈ {L1, L2}. L1 can "
        "drive coefficients exactly to 0; L2 shrinks them without zeroing them.\n"
        "- **LogisticRegression:** `C` ∈ {0.01, 0.1, 1, 10, 100}, the inverse of regularization: small C, strong "
        "regularization.",
    ))
    sgd_params, lr_params = artifact["params"]["sgd"], artifact["params"]["lr"]
    table([t("Modelo", "Model"), t("Configuración", "Configuration"), "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"], [
        ("DummyClassifier", "Baseline", 0.8607, 0.0000, 0.0000, 0.0000, 0.5000),
        ("SGDClassifier", t("Inicial", "Initial"), 0.8622, 0.5234, 0.1589, 0.2405, 0.8181),
        ("SGDClassifier", f"alpha = {sgd_params['alpha']}, {sgd_params['penalty'].upper()}", 0.8637, 0.5362, 0.1617,
         0.2484, 0.8224),
        ("LogisticRegression", t("Inicial (C = 1)", "Initial (C = 1)"), 0.8639, 0.5391, 0.1580, 0.2443, 0.8228),
        ("LogisticRegression", f"C = {lr_params['C']}", 0.8639, 0.5399, 0.1566, 0.2427, 0.8228),
    ], best=4, note=t("Validación cruzada antes y después del ajuste (media de los 5 folds). Valores con 4 decimales; el "
                      "ROC-AUC de la regresión logística pasa de 0.822766 a 0.822785.",
                      "Cross-validation before and after tuning (mean of the 5 folds). Values to 4 decimals; logistic "
                      "regression's ROC-AUC goes from 0.822766 to 0.822785."))
    st.markdown(t(
        "- **La mejora es marginal en ambos modelos:** +0.0043 de ROC-AUC en SGD y +0.00002 en la regresión logística. "
        "Con más de 200,000 registros y solo 21 variables, el modelo lineal no sobreajusta y la regularización casi no "
        "cambia el resultado.\n"
        "- **Las dos búsquedas eligieron la regularización más fuerte** de su rejilla (alpha máximo, C mínimo), lo que "
        "confirma que no hay sobreajuste que corregir.\n"
        "- **SGD optimizado tiene el mayor Recall y F1**, pero un ROC-AUC menor y más variable.",
        "- **The improvement is marginal for both models:** +0.0043 ROC-AUC for SGD and +0.00002 for logistic "
        "regression. With more than 200,000 records and only 21 variables, the linear model does not overfit and "
        "regularization barely changes the result.\n"
        "- **Both searches chose the strongest regularization** in their grid (maximum alpha, minimum C), which "
        "confirms there is no overfitting to correct.\n"
        "- **Tuned SGD has the highest Recall and F1**, but a lower and more variable ROC-AUC.",
    ))

    heading("seleccion")
    coef = pd.Series(selected.named_steps["model"].coef_[0], index=FEATURES).sort_values()
    coef_frame = coef.rename("coef").reset_index().rename(columns={"index": "feature"}).assign(
        label=lambda d: d["feature"].map(FEATURE_LABELS),
        direction=lambda d: np.where(d["coef"] > 0, t("Aumenta el riesgo", "Raises the risk"),
                                     t("Reduce el riesgo", "Lowers the risk")))
    callout(
        "result", t("Modelo seleccionado", "Selected model"),
        t(f"<mark>LogisticRegression con C = {lr_params['C']}</mark>, por tener el mayor ROC-AUC en validación cruzada "
          "(0.822785), además del mayor Accuracy y la mayor Precision, y la menor variabilidad entre folds. Como "
          "<code>GridSearchCV</code> usa <code>refit=True</code>, el modelo final ya está ajustado con todo Train.",
          f"<mark>LogisticRegression with C = {lr_params['C']}</mark>, for having the highest cross-validation ROC-AUC "
          "(0.822785), along with the highest Accuracy and Precision, and the lowest fold-to-fold variability. Because "
          "<code>GridSearchCV</code> uses <code>refit=True</code>, the final model is already fitted on all of Train."),
    )
    st.altair_chart(
        alt.Chart(coef_frame).mark_bar().encode(
            x=alt.X("coef:Q", title=t("Coeficiente (variables estandarizadas)", "Coefficient (standardized variables)")),
            y=alt.Y("label:N", sort=coef_frame["label"].tolist()[::-1], title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.Color("direction:N", legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("label:N", title=t("Variable", "Variable")), alt.Tooltip("coef:Q", format=".3f")],
        ).properties(height=460),
        width="stretch",
    )
    caption(t(f"Coeficientes del modelo seleccionado. Como las variables están estandarizadas, el tamaño indica cuánto "
              f"cambia el log-odds por una desviación estándar. Los mayores son la salud general "
              f"({coef['GenHlth']:+.2f}), el BMI ({coef['BMI']:+.2f}), la edad ({coef['Age']:+.2f}) y la presión arterial "
              f"alta ({coef['HighBP']:+.2f}). Son asociaciones condicionadas a las demás variables, no efectos causales.",
              f"Coefficients of the selected model. Because the variables are standardized, the size shows how much the "
              f"log-odds change per standard deviation. The largest are general health ({coef['GenHlth']:+.2f}), BMI "
              f"({coef['BMI']:+.2f}), age ({coef['Age']:+.2f}) and high blood pressure ({coef['HighBP']:+.2f}). They are "
              "associations conditional on the other variables, not causal effects."))

    heading("threshold")
    st.markdown(t("Por defecto, ŷ = 1 si P(y = 1 | X) ≥ 0.5. Con probabilidades *out-of-fold* de Train (sin usar Test):",
                  "By default, ŷ = 1 if P(y = 1 | X) ≥ 0.5. With *out-of-fold* Train probabilities (without using "
                  "Test):"))
    table(["Threshold", "Accuracy", "Precision", "Recall", "F1"], [
        (0.30, 0.8405, 0.4284, 0.4329, 0.4307), (0.50, 0.8639, 0.5400, 0.1566, 0.2427),
        (0.70, 0.8623, 0.6225, 0.0289, 0.0553)], best=1,
        note=t("Regresión logística seleccionada, validación cruzada en Train.",
               "Selected logistic regression, cross-validation on Train."))
    st.markdown(t(
        "- **Bajar el threshold a 0.3 casi triplica el Recall** (de 16% a 43%) y aumenta el F1 de 0.24 a 0.43, a cambio "
        "de una Precision menor (de 54% a 43%): se señalan más personas, con más falsos positivos.\n"
        "- **Subirlo a 0.7** eleva la Precision a 62%, pero detecta menos de 3% de los positivos.\n"
        "- **No hay un threshold universalmente correcto:** depende del costo relativo de cada error. En un tamizaje, "
        "donde un falso negativo cuesta más que una prueba extra, convendría un threshold menor que 0.5.\n"
        "- **Para la evaluación final se mantuvo 0.5**, fijado antes de ver Test. La pestaña Predicción permite explorar "
        "otros thresholds.",
        "- **Lowering the threshold to 0.3 almost triples Recall** (from 16% to 43%) and raises F1 from 0.24 to 0.43, "
        "at the cost of lower Precision (from 54% to 43%): more people are flagged, with more false positives.\n"
        "- **Raising it to 0.7** lifts Precision to 62%, but detects fewer than 3% of the positives.\n"
        "- **There is no universally correct threshold:** it depends on the relative cost of each error. In screening, "
        "where a false negative costs more than an extra test, a threshold below 0.5 would be advisable.\n"
        "- **The final evaluation kept 0.5**, set before looking at Test. The Prediction tab lets you explore other "
        "thresholds.",
    ))

    heading("test")
    st.markdown(t("Primer y único uso de Test, con el modelo seleccionado y threshold 0.5:",
                  "First and only use of Test, with the selected model and threshold 0.5:"))
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{lr_test['accuracy']:.3f}")
    c2.metric("Precision", f"{lr_test['precision']:.3f}")
    c3.metric("Recall", f"{lr_test['recall']:.3f}")
    c4.metric("F1", f"{lr_test['f1']:.3f}")
    c5.metric("ROC-AUC", f"{lr_test['roc_auc']:.3f}", f"{lr_test['roc_auc'] - 0.822785:+.3f} vs CV", delta_color="off")
    col_a, col_b = st.columns(2)
    with col_a:
        st.altair_chart(confusion_chart(cm_test, height=260), width="stretch")
    with col_b:
        roc_rows = []
        for key in ["lr", "sgd", "dummy"]:
            fpr, tpr, _ = roc_curve(y_test, test[f"prob_{key}"])
            keep = np.unique(np.linspace(0, len(fpr) - 1, 200).astype(int))
            auc = roc_auc_score(y_test, test[f"prob_{key}"])
            roc_rows.append(pd.DataFrame({"fpr": fpr[keep], "tpr": tpr[keep],
                                          "model": f"{MODEL_NAMES[key].split(' (')[0]} (AUC {auc:.3f})"}))
        roc_frame = pd.concat(roc_rows)
        st.altair_chart(
            alt.Chart(roc_frame).mark_line().encode(
                x=alt.X("fpr:Q", title="FPR"), y=alt.Y("tpr:Q", title="TPR"),
                color=alt.Color("model:N", legend=alt.Legend(orient="bottom", title=None, columns=1)),
            ).properties(height=260),
            width="stretch",
        )
    caption(t("Izquierda: matriz de confusión del modelo seleccionado en Test. Derecha: curvas ROC en Test de los "
              "modelos finales; el Dummy coincide con la diagonal.",
              "Left: confusion matrix of the selected model on Test. Right: ROC curves on Test of the final models; the "
              "Dummy matches the diagonal."))
    rows = []
    for key in ["lr", "sgd", "lr_default", "sgd_default", "dummy"]:
        pred = (test[f"prob_{key}"] >= threshold).astype(int)
        rows.append((MODEL_NAMES[key], *(round(v, 4) for v in scores(y_test, pred, test[f"prob_{key}"]).values())))
    table(METRIC_HEADER, rows, best=0,
          note=t("Métricas en Test de todos los modelos ajustados con Train, solo para la discusión: la selección ya se "
                 "hizo con validación cruzada. Coinciden con el notebook.",
                 "Test metrics of every model fitted on Train, for discussion only: the selection was already made "
                 "with cross-validation. They match the notebook."))
    st.markdown(t(
        f"- **Los resultados de Test son similares a los de validación cruzada:** ROC-AUC de {lr_test['roc_auc']:.3f} "
        f"frente a 0.823 y Accuracy de {lr_test['accuracy']:.3f} frente a 0.864. No hay una degradación importante: el "
        "modelo generaliza.\n"
        f"- **En Test hay {cm_test[1, 0]:,} falsos negativos y {cm_test[0, 1]:,} falsos positivos:** el modelo detecta "
        f"{cm_test[1, 1]:,} de los {cm_test[1].sum():,} positivos.",
        f"- **Test results are similar to cross-validation:** ROC-AUC of {lr_test['roc_auc']:.3f} vs 0.823 and "
        f"Accuracy of {lr_test['accuracy']:.3f} vs 0.864. There is no significant degradation: the model generalizes.\n"
        f"- **On Test there are {cm_test[1, 0]:,} false negatives and {cm_test[0, 1]:,} false positives:** the model "
        f"detects {cm_test[1, 1]:,} of the {cm_test[1].sum():,} positives.",
    ))

    heading("errores")
    groups = {t("Verdaderos positivos", "True positives"): (test_pred == 1) & (y_test == 1),
              t("Falsos negativos", "False negatives"): (test_pred == 0) & (y_test == 1),
              t("Falsos positivos", "False positives"): (test_pred == 1) & (y_test == 0),
              t("Verdaderos negativos", "True negatives"): (test_pred == 0) & (y_test == 0)}
    PROFILE = ["HighBP", "HighChol", "HeartDiseaseorAttack", "DiffWalk", "PhysActivity", "BMI", "GenHlth", "PhysHlth",
               "Age", "Income"]
    profile = pd.DataFrame({name: test.loc[mask, PROFILE].mean() for name, mask in groups.items()})
    pct = {"HighBP", "HighChol", "HeartDiseaseorAttack", "DiffWalk", "PhysActivity"}
    table([t("Variable", "Variable"), *[f"{name} ({int(mask.sum()):,})" for name, mask in groups.items()]],
          [(FEATURE_LABELS[v], *((f"{x:.0%}" if v in pct else f"{x:.1f}") for x in profile.loc[v])) for v in PROFILE],
          note=t("Perfil promedio de cada tipo de resultado en Test. Las variables binarias se muestran como el "
                 "porcentaje con respuesta «sí»; Age, Income y GenHlth son los códigos de sus escalas.",
                 "Mean profile of each outcome type on Test. Binary variables are shown as the percentage answering "
                 "“yes”; Age, Income and GenHlth are their scale codes."))
    fn, fp = profile.iloc[:, 1], profile.iloc[:, 2]
    st.markdown(t(
        f"- **Los falsos negativos parecen personas sanas:** BMI medio de {fn['BMI']:.1f}, salud general de "
        f"{fn['GenHlth']:.1f} y {fn['HighBP']:.0%} con presión alta. Tienen diabetes o prediabetes, pero sus respuestas "
        "se parecen más a las de la clase 0, así que el modelo no tiene con qué distinguirlos.\n"
        f"- **Los falsos positivos tienen el perfil de mayor riesgo:** BMI medio de {fp['BMI']:.1f}, salud general de "
        f"{fp['GenHlth']:.1f}, {fp['HighBP']:.0%} con presión alta y {fp['DiffWalk']:.0%} con dificultad para caminar. "
        "Muchos podrían tener una diabetes no diagnosticada, que la encuesta no registra.\n"
        "- **Implicación:** con estas 21 variables autorreportadas hay positivos que el modelo no puede detectar con "
        "ningún threshold sin señalar también a muchos negativos; mejorarlo requeriría más información (por ejemplo, "
        "antecedentes familiares o glucosa).",
        f"- **False negatives look like healthy people:** mean BMI of {fn['BMI']:.1f}, general health of "
        f"{fn['GenHlth']:.1f} and {fn['HighBP']:.0%} with high blood pressure. They have diabetes or prediabetes, but "
        "their answers look more like class 0, so the model has nothing to tell them apart with.\n"
        f"- **False positives have the highest-risk profile:** mean BMI of {fp['BMI']:.1f}, general health of "
        f"{fp['GenHlth']:.1f}, {fp['HighBP']:.0%} with high blood pressure and {fp['DiffWalk']:.0%} with difficulty "
        "walking. Many of them could have undiagnosed diabetes, which the survey does not record.\n"
        "- **Implication:** with these 21 self-reported variables there are positives the model cannot detect at any "
        "threshold without also flagging many negatives; improving it would require more information (for example, "
        "family history or glucose).",
    ))

    heading("conclusiones")
    st.markdown(t(
        f"- **Mejor modelo:** regresión logística con C = {lr_params['C']}, con ROC-AUC de {lr_test['roc_auc']:.3f} en "
        "Test y resultados casi iguales a los de validación cruzada.\n"
        "- **Los modelos superan claramente al baseline** en ROC-AUC, Precision, Recall y F1, aunque no en Accuracy, que "
        "con clases desbalanceadas es una métrica engañosa.\n"
        "- **El ajuste de hiperparámetros aportó poco:** el modelo lineal no sobreajusta con este volumen de datos.\n"
        "- **El threshold es la decisión más importante:** con 0.5 se detecta 16% de los positivos; con 0.3, 43%. Para "
        "un tamizaje convendría un threshold menor, elegido con validación cruzada según el costo de cada error.\n"
        "- **Trabajo futuro:** modelos no lineales (Random Forest, Gradient Boosting, SVM), pesos de clase "
        "(`class_weight=\"balanced\"`) y elegir el threshold con una curva Precision–Recall.",
        f"- **Best model:** logistic regression with C = {lr_params['C']}, with a Test ROC-AUC of "
        f"{lr_test['roc_auc']:.3f} and results almost identical to cross-validation.\n"
        "- **The models clearly beat the baseline** on ROC-AUC, Precision, Recall and F1, though not on Accuracy, "
        "which is misleading with imbalanced classes.\n"
        "- **Hyperparameter tuning added little:** the linear model does not overfit with this volume of data.\n"
        "- **The threshold is the most important decision:** at 0.5, 16% of positives are detected; at 0.3, 43%. For "
        "screening, a lower threshold chosen with cross-validation according to the cost of each error would be "
        "advisable.\n"
        "- **Future work:** non-linear models (Random Forest, Gradient Boosting, SVM), class weights "
        "(`class_weight=\"balanced\"`) and choosing the threshold with a Precision–Recall curve.",
    ))

    heading("referencias")
    references(REFERENCES.values())

with tab_product:
    st.html(t("""
    <section class="pd-hero">
      <p class="pd-kicker">Tamizaje de diabetes</p>
      <h1 class="pd-title">¿Quién debería hacerse una prueba de glucosa?</h1>
      <p class="pd-lead">La prediabetes y la diabetes pueden pasar años sin diagnosticarse. Esta herramienta estima, a
      partir de <b>21 preguntas sencillas sobre salud y hábitos</b>, la probabilidad de que una persona tenga
      prediabetes o diabetes, para decidir a quién conviene hacerle una prueba. No es un diagnóstico.</p>
    </section>
    """, """
    <section class="pd-hero">
      <p class="pd-kicker">Diabetes screening</p>
      <h1 class="pd-title">Who should get a glucose test?</h1>
      <p class="pd-lead">Prediabetes and diabetes can go undiagnosed for years. From <b>21 simple
      questions about health and habits</b>, this tool estimates the probability that a person has prediabetes or
      diabetes, to decide who should get a test. It is not a diagnosis.</p>
    </section>
    """))
    bp_rate = train.groupby("HighBP")[TARGET].mean()
    gen_rates = train.groupby("GenHlth")[TARGET].mean()
    obese = train.loc[train["BMI"] >= 30, TARGET].mean()
    IMPACT_STATS = t([
        (f"{prevalence:.1%}", "de las personas encuestadas tiene prediabetes o diabetes."),
        (f"{bp_rate[1] / bp_rate[0]:.1f}×", f"más casos entre quienes tienen presión arterial alta ({bp_rate[1]:.0%} "
                                            f"frente a {bp_rate[0]:.0%})."),
        (f"{obese:.0%}", "de las personas con BMI de 30 o más (obesidad) tiene prediabetes o diabetes."),
        (f"{gen_rates[5]:.0%}", "de quienes califican su salud como «mala», frente a "
                                f"{gen_rates[1]:.0%} de quienes la califican como «excelente»."),
    ], [
        (f"{prevalence:.1%}", "of the people surveyed have prediabetes or diabetes."),
        (f"{bp_rate[1] / bp_rate[0]:.1f}×", f"more cases among people with high blood pressure ({bp_rate[1]:.0%} vs "
                                            f"{bp_rate[0]:.0%})."),
        (f"{obese:.0%}", "of people with a BMI of 30 or more (obesity) have prediabetes or diabetes."),
        (f"{gen_rates[5]:.0%}", "of those who rate their health as “poor”, vs "
                                f"{gen_rates[1]:.0%} of those who rate it “excellent”."),
    ])
    SOLUTION_STEPS = t([
        ("1 · Las respuestas", "Presión arterial, colesterol, BMI, actividad física, salud general, edad e ingreso, "
                               "entre otras."),
        ("2 · El modelo", "Una regresión logística entrenada con más de 200,000 personas estima la probabilidad."),
        ("3 · La decisión", "Si la probabilidad supera el threshold, se recomienda una prueba de glucosa."),
    ], [
        ("1 · The answers", "Blood pressure, cholesterol, BMI, physical activity, general health, age and income, "
                            "among others."),
        ("2 · The model", "A logistic regression trained on more than 200,000 people estimates the probability."),
        ("3 · The decision", "If the probability exceeds the threshold, a glucose test is recommended."),
    ])
    st.html(t(f"""
    <h2 class="pd-h2"><small>El reto</small>La diabetes avanza en silencio</h2>
    <p class="pd-text">La prediabetes y la diabetes tipo 2 suelen no dar síntomas durante años. Hacerle una prueba de
    glucosa a toda la población es costoso; una encuesta breve permite priorizar a quién hacérsela.</p>
    {cards("stat", IMPACT_STATS)}
    <p class="nb-caption">Cifras calculadas con los datos de entrenamiento del dataset CDC Diabetes Health Indicators
    (UCI). Son respuestas autorreportadas de una encuesta.</p>

    <h2 class="pd-h2"><small>La solución</small>Cómo se calcula el riesgo</h2>
    {cards("step", SOLUTION_STEPS)}
    """, f"""
    <h2 class="pd-h2"><small>The challenge</small>Diabetes progresses silently</h2>
    <p class="pd-text">Prediabetes and type 2 diabetes often cause no symptoms for years. Testing everyone's glucose is
    expensive; a short survey makes it possible to prioritize who gets tested.</p>
    {cards("stat", IMPACT_STATS)}
    <p class="nb-caption">Figures computed from the training data of the CDC Diabetes Health Indicators dataset (UCI).
    They are self-reported survey answers.</p>

    <h2 class="pd-h2"><small>The solution</small>How the risk is computed</h2>
    {cards("step", SOLUTION_STEPS)}
    """))

    st.html(t('<h2 class="pd-h2"><small>La prueba</small>Evaluación con personas que el modelo no vio</h2>',
              '<h2 class="pd-h2"><small>The test</small>Evaluation on people the model never saw</h2>'))
    st.markdown(t(
        f"El modelo se evaluó con **{len(test):,} personas** de la encuesta que no usó para entrenar<sup>1</sup>. Mueve el "
        "threshold para ver el compromiso: un threshold bajo detecta más casos, pero recomienda más pruebas a personas "
        "sanas.",
        f"The model was evaluated on **{len(test):,} survey respondents** it did not use for training<sup>1</sup>. Move "
        "the threshold to see the trade-off: a low threshold detects more cases, but recommends more tests to healthy "
        "people.",
    ), unsafe_allow_html=True)
    chosen = st.slider(t("Threshold de probabilidad", "Probability threshold"), 0.05, 0.95, 0.5, 0.05, key="threshold",
                       help=t("Se recomienda la prueba si la probabilidad estimada es de al menos este valor. El "
                              "reporte técnico evalúa con 0.5, fijado antes de usar Test.",
                              "The test is recommended if the estimated probability is at least this value. The "
                              "technical report evaluates with 0.5, set before using Test."))
    chosen_pred = (test["prob_lr"] >= chosen).astype(int).to_numpy()
    chosen_cm = confusion_matrix(y_test, chosen_pred)
    detected, flagged = chosen_cm[1, 1] / chosen_cm[1].sum(), chosen_pred.mean()
    precision_c = chosen_cm[1, 1] / max(chosen_pred.sum(), 1)
    k1, k2, k3 = st.columns(3)
    k1.metric(t("Casos detectados", "Cases detected"), f"{detected:.0%}",
              help=t("Recall: proporción de las personas con prediabetes o diabetes que el modelo señala.",
                     "Recall: share of people with prediabetes or diabetes that the model flags."))
    k2.metric(t("Personas enviadas a prueba", "People sent for testing"), f"{flagged:.0%}")
    k3.metric(t("De ellas, con diabetes o prediabetes", "Of those, with diabetes or prediabetes"), f"{precision_c:.0%}",
              help=t("Precision.", "Precision."))
    st.altair_chart(confusion_chart(chosen_cm, height=240), width="stretch")
    st.html(t(
        f'<p class="nb-caption">Resultados en las personas de prueba con threshold {chosen:.2f}: de cada 1,000 personas, '
        f'se enviaría a prueba a unas {flagged * 1000:,.0f}, y se detectarían {chosen_cm[1, 1] / len(test) * 1000:,.0f} '
        f'de los {chosen_cm[1].sum() / len(test) * 1000:,.0f} casos. Fuente: <sup>1</sup> CDC Diabetes Health '
        f'Indicators [Dataset] (2017), UCI Machine Learning Repository. <a href="{UCI_URL}" target="_blank" '
        f'rel="noreferrer">{UCI_URL.removeprefix("https://")}</a>.</p>',
        f'<p class="nb-caption">Results on the test respondents at threshold {chosen:.2f}: out of every 1,000 people, '
        f'about {flagged * 1000:,.0f} would be sent for testing, and {chosen_cm[1, 1] / len(test) * 1000:,.0f} of the '
        f'{chosen_cm[1].sum() / len(test) * 1000:,.0f} cases would be detected. Source: <sup>1</sup> CDC Diabetes '
        f'Health Indicators [Dataset] (2017), UCI Machine Learning Repository. <a href="{UCI_URL}" target="_blank" '
        f'rel="noreferrer">{UCI_URL.removeprefix("https://")}</a>.</p>',
    ))

    st.html(t('<h2 class="pd-h2"><small>Casos reales</small>Prueba el modelo con personas de la encuesta</h2>',
              '<h2 class="pd-h2"><small>Real cases</small>Try the model on survey respondents</h2>'))
    st.markdown(t("Elige personas de prueba al azar y compara la probabilidad estimada con su respuesta real. Ningún caso "
                  "está elegido a mano.",
                  "Pick random test respondents and compare the estimated probability with their actual answer. No "
                  "case is hand-picked."))
    case_a, case_b = st.columns([2, 1])
    with case_a:
        n_cases = st.slider(t("Número de personas", "Number of people"), 1, 20, 6, key="n_cases")
    with case_b:
        if st.button(t("Generar nuevos casos", "Generate new cases"), type="primary", key="new_cases") \
                or "case_seed" not in st.session_state:
            st.session_state.case_seed = int(np.random.default_rng().integers(1_000_000))
    cases = test.sample(min(n_cases, len(test)), random_state=st.session_state.case_seed)

    def outcome(actual, predicted):
        return {(1, 1): t("Detectado", "Detected"), (0, 0): t("Correcto", "Correct"),
                (1, 0): t("Caso no detectado", "Missed case"), (0, 1): t("Prueba innecesaria", "Unnecessary test")}[
            (actual, predicted)]

    table(t(["Edad", "BMI", "Presión alta", "Salud general", "Probabilidad", "Real", "Resultado"],
            ["Age", "BMI", "High BP", "General health", "Probability", "Actual", "Result"]),
          [(AGE_BANDS[int(r["Age"]) - 1], int(r["BMI"]), t("Sí", "Yes") if r["HighBP"] else "No",
            GENHLTH[int(r["GenHlth"]) - 1], f"{r['prob_lr']:.0%}", CLASS_NAMES[int(r[TARGET])],
            outcome(int(r[TARGET]), int(r["prob_lr"] >= chosen)))
           for _, r in cases.iterrows()],
          note=t(f"Resultado con el threshold elegido arriba ({chosen:.2f}).",
                 f"Result with the threshold chosen above ({chosen:.2f})."))

    st.html(t('<h2 class="pd-h2"><small>Calculadora</small>Estima el riesgo de un perfil</h2>',
              '<h2 class="pd-h2"><small>Calculator</small>Estimate the risk of a profile</h2>'))
    st.markdown(t("Responde las preguntas para ver la probabilidad que estima el modelo. Los valores iniciales son los "
                  "más frecuentes en los datos de entrenamiento.",
                  "Answer the questions to see the probability the model estimates. The starting values are the most "
                  "common ones in the training data."))
    defaults = train[FEATURES].mode().iloc[0].astype(int).to_dict()
    defaults["BMI"] = int(train["BMI"].median())
    for feature, value in defaults.items():
        st.session_state.setdefault(f"calc_{feature}", value)
    yes_no = {0: "No", 1: t("Sí", "Yes")}
    col_a, col_b = st.columns(2)
    with col_a:
        st.selectbox(t("Edad", "Age"), range(1, 14), format_func=lambda a: AGE_BANDS[a - 1], key="calc_Age")
        st.radio(t("Sexo", "Sex"), [0, 1], format_func={0: t("Mujer", "Female"), 1: t("Hombre", "Male")}.get,
                 horizontal=True, key="calc_Sex")
        st.slider(FEATURE_LABELS["BMI"], 12, 98, key="calc_BMI")
        st.select_slider(t("Salud general", "General health"), range(1, 6), format_func=lambda g: GENHLTH[g - 1],
                         key="calc_GenHlth")
        st.slider(FEATURE_LABELS["PhysHlth"], 0, 30, key="calc_PhysHlth")
        st.slider(FEATURE_LABELS["MentHlth"], 0, 30, key="calc_MentHlth")
        st.selectbox(t("Escolaridad", "Education"), range(1, 7), format_func=lambda e: EDUCATION[e - 1],
                     key="calc_Education")
        st.selectbox(t("Ingreso anual del hogar (USD)", "Annual household income (USD)"), range(1, 9),
                     format_func=lambda i: INCOME[i - 1], key="calc_Income")
    with col_b:
        for feature in ["HighBP", "HighChol", "CholCheck", "HeartDiseaseorAttack", "Stroke", "DiffWalk", "Smoker",
                        "HvyAlcoholConsump", "PhysActivity", "Fruits", "Veggies", "AnyHealthcare", "NoDocbcCost"]:
            st.radio(FEATURE_LABELS[feature], [0, 1], format_func=yes_no.get, horizontal=True, key=f"calc_{feature}")

    profile_row = pd.DataFrame([{f: st.session_state[f"calc_{f}"] for f in FEATURES}])[FEATURES]
    probability = float(selected.predict_proba(profile_row)[0, 1])
    flag = probability >= chosen
    st.html(f"""
    <div class="pd-result">
      <span class="nb-callout-label">{t("Probabilidad estimada de prediabetes o diabetes",
                                        "Estimated probability of prediabetes or diabetes")}</span>
      <div class="pd-big">{probability:.0%}</div>
      <p><b>{t(f"{probability / prevalence:.1f} veces la proporción de la población ({prevalence:.0%}).",
               f"{probability / prevalence:.1f} times the population rate ({prevalence:.0%}).")}</b>
      {t(f"Con el threshold de {chosen:.2f}, se recomendaría una prueba de glucosa."
         if flag else f"Con el threshold de {chosen:.2f}, no se recomendaría una prueba.",
         f"With the {chosen:.2f} threshold, a glucose test would be recommended."
         if flag else f"With the {chosen:.2f} threshold, a test would not be recommended.")}</p>
    </div>
    """)
    scaler, lr = selected.named_steps["scaler"], selected.named_steps["model"]
    contributions = pd.Series(scaler.transform(profile_row)[0] * lr.coef_[0], index=FEATURES)
    top = contributions.reindex(contributions.abs().sort_values(ascending=False).index).head(6)
    contrib_frame = pd.DataFrame({"label": [FEATURE_LABELS[f] for f in top.index], "value": top.to_numpy()}).assign(
        direction=lambda d: np.where(d["value"] > 0, t("Aumenta el riesgo", "Raises the risk"),
                                     t("Reduce el riesgo", "Lowers the risk")))
    st.altair_chart(
        alt.Chart(contrib_frame).mark_bar().encode(
            x=alt.X("value:Q", title=t("Contribución al log-odds frente a una persona promedio",
                                       "Contribution to the log-odds versus an average person")),
            y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.Color("direction:N", legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("label:N", title=t("Variable", "Variable")), alt.Tooltip("value:Q", format="+.2f")],
        ).properties(height=220),
        width="stretch",
    )
    st.html(t('<p class="nb-caption">Las seis respuestas que más mueven la estimación de este perfil, comparadas con una '
              'persona con los valores promedio de Train (coeficiente × valor estandarizado). Esta calculadora es una '
              'demostración educativa y no sustituye una evaluación médica.</p>',
              '<p class="nb-caption">The six answers that move this profile’s estimate the most, compared with a person '
              'with the mean Train values (coefficient × standardized value). This calculator is an educational '
              'demonstration and does not replace a medical evaluation.</p>'))

    st.html(t("""
    <h2 class="pd-h2"><small>Alcance</small>Consideraciones importantes</h2>
    <ul class="pd-list">
      <li><b>No es un diagnóstico.</b> Estima una probabilidad a partir de una encuesta; solo una prueba de glucosa o de
      hemoglobina glucosilada confirma la diabetes.</li>
      <li><b>Las respuestas son autorreportadas.</b> La clase positiva incluye a quienes dijeron tener prediabetes o
      diabetes; las personas con diabetes no diagnosticada aparecen como negativas.</li>
      <li><b>Con el threshold de 0.5 detecta pocos casos.</b> Para un tamizaje conviene un threshold menor, a cambio de
      más pruebas innecesarias.</li>
      <li><b>Refleja a la población de la encuesta.</b> Se entrenó con adultos de Estados Unidos; en otra población las
      probabilidades podrían no estar bien calibradas.</li>
    </ul>
    <p class="pd-text">Encontrarás la metodología completa en la pestaña <b>Reporte técnico</b>.</p>
    """, """
    <h2 class="pd-h2"><small>Scope</small>Important considerations</h2>
    <ul class="pd-list">
      <li><b>It is not a diagnosis.</b> It estimates a probability from a survey; only a glucose or glycated hemoglobin
      test confirms diabetes.</li>
      <li><b>The answers are self-reported.</b> The positive class includes those who said they have prediabetes or
      diabetes; people with undiagnosed diabetes appear as negatives.</li>
      <li><b>At the 0.5 threshold it detects few cases.</b> For screening a lower threshold is advisable, at the cost
      of more unnecessary tests.</li>
      <li><b>It reflects the survey population.</b> It was trained on adults in the United States; in another
      population the probabilities might not be well calibrated.</li>
    </ul>
    <p class="pd-text">You will find the full methodology in the <b>Technical report</b> tab.</p>
    """))
