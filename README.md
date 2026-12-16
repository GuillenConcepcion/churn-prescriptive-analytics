![Customer Churn & Profitable Retention — Decision Science & MLOps](reports/figures/00_project_banner.png)

# Customer Churn & Profitable Retention Decision Science

[![Live Dashboard](https://img.shields.io/badge/Live_Dashboard-GitHub_Pages-0ea5e9?style=for-the-badge&logo=githubpages&logoColor=white)](https://guillenconcepcion.github.io/churn-prescriptive-analytics/)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776ab?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![uv](https://img.shields.io/badge/Managed_with-uv-10b981?style=for-the-badge)](pyproject.toml)
[![License: All Rights Reserved](https://img.shields.io/badge/License-All_Rights_Reserved-f59e0b?style=for-the-badge)](LICENSE)

> **De la Predicción de Abandono a la Optimización Prescriptiva de Valor (CLV)** — Sistema integral y reproducible de Data Science, Decision Intelligence y MLOps fundamentado en los **Capítulos 3 y 4** de *Analytical Skills for AI and Data Science* (Daniel Vaughan) y el estándar operativo **Proyecto Odysseus**.

---

## Motivación Técnica y Roadmap (Por qué este proyecto importa en producción)

En la mayoría de los equipos de analítica, los proyectos de *Churn* se estancan en una métrica técnica aislada (`ROC-AUC`) dentro de un notebook estático. En producción, **predecir quién se va no genera valor si no se responde con rigor matemático a quién conviene intervenir, con qué palanca, bajo qué restricciones operativas y con qué garantía de incertidumbre**.

Este repositorio fue diseñado como un **sistema de referencia *end-to-end* de nivel Senior / Staff** que cierra la brecha entre la investigación estadística y el impacto auditable en el estado de resultados (*P&L*):

* **Impacto financiero medible, no heurísticas:** demuestra cómo pasar de un enfoque *Predictive-Only* a personalización prescriptiva con `NO_ACTION` explícito **duplica el beneficio neto (`+107%`, \$45,691 vs. \$22,068)** gastando **`33.7%` menos** presupuesto.
* **Rigor metodológico sin atajos:** combina control estricto *zero-leakage*, calibración probabilística (`ECE = 0.0180`), supervivencia **Weibull MLE**, inferencia causal **AIPW Doubly Robust + Test Placebo**, incertidumbre certificada **Mondrian Conformal** (`91.06%` cobertura) y optimización exacta **MILP** bajo restricciones de presupuesto y capacidad operativa.
* **Ingeniería lista para operar:** paquete modular en `src/`, gestión reproducible con `uv`, suite `pytest` (`18/18`) + `ruff` + **GitHub Actions CI**, servicio REST **FastAPI + Pydantic V2**, **Containerfile** multi-stage (Podman/Docker), contrato semántico YAML, Star Schema Power BI, Dashboard HTML offline y video ejecutivo reproducible.

### Roadmap Técnico de Evolución

| Fase | Estado | Hitos Técnicos y de Negocio | Valor para Organización / Equipo |
| :--- | :---: | :--- | :--- |
| **Fase 1 · Fundamento Analítico y Prescriptivo** | ✅ **Completado** | Auditoría inferencial (`BH-FDR`, Wilson CI), modelado calibrado *zero-leakage* (`Platt`, `SHAP`), motor de 6 palancas Vaughan Cap. 4 con `NO_ACTION`, auditoría multivariante Odysseus (`VIF`, `Mardia`, `KMO`, `Mahalanobis`), Split Conformal y Star Schema Power BI. | Establece una línea base auditable conectada al P&L y elimina el *Error Tipo III*. |
| **Fase 2 · Blindaje Senior y *Production Readiness*** | ✅ **Completado** | Supervivencia **Weibull MLE** (`+27.24%` corrección CLV en `0–6m`), **Mondrian Conformal** por cohorte, causalidad **AIPW 5-Fold + Placebo**, solver exacto **MILP** + **Tornado OAT**, CLI idempotente, API **FastAPI + Pydantic V2**, `Containerfile` (Podman/Docker), CI en GitHub Actions, Dashboard HTML autocontenido y Video MP4. | Permite operar bajo restricciones reales de CRM/Call Center con latencia `< 20 ms / 1k` y gobernanza de drift (`PSI/KS`). |
| **Fase 3 · Escala Enterprise & Aprendizaje Continuo (v2.0)** | 🗺️ **Roadmap** | • **Experimentación Online & Uplift Dinámico:** ingestión de logs A/B/n reales y *Causal Forest / Contextual Bandits* para recalibrar CATE continuamente.<br>• **Observabilidad y *Continuous Training* (CT):** tracking/registry en **MLflow**, *Feature Store* (`Feast` + `Redis`) y reentrenamiento automático disparado por `PSI >= 0.25`.<br>• **Despliegue Cloud-Native & FinOps:** orquestación en Kubernetes / Cloud Run con *canary releases*, telemetría OpenTelemetry y monitoreo de costo por inferencia. | Evoluciona el sistema hacia una plataforma autónoma de *Decision Intelligence* multi-canal con retroalimentación causal cerrada. |

> **Lectura rápida para reclutadores y líderes técnicos:** revisa el [Video Ejecutivo MP4](reports/video/churn_prescriptive_executive_showcase.mp4) (`~65s`), abre el [**Dashboard Interactivo Live (GitHub Pages)**](https://guillenconcepcion.github.io/churn-prescriptive-analytics/) *(o localmente vía `GET /dashboard` en FastAPI / [`docs/index.html`](docs/index.html))* y consulta la [Comparativa con el Estado del Arte](docs/COMPARATIVA_Y_ESTADO_DEL_ARTE.md) y la [Revisión Arquitectónica C4](docs/ARQUITECTURA_Y_REVISION_SENIOR.md).

---

## 1. Resumen Ejecutivo y Entregables Principales

| Entregable | Ubicación | Descripción |
| :--- | :--- | :--- |
| **Dashboard HTML Interactivo** | [**Live (GitHub Pages)**](https://guillenconcepcion.github.io/churn-prescriptive-analytics/) · [`docs/index.html`](docs/index.html) | Cockpit autocontenido de 4 pestañas (offline, GitHub Pages y `GET /dashboard` en FastAPI) con filtros cruzados, simulador de presupuesto y explorador contrafactual. |
| **Video Ejecutivo MP4 (HD)** | [`reports/video/churn_prescriptive_executive_showcase.mp4`](reports/video/churn_prescriptive_executive_showcase.mp4) | Showcase animado (`1280×720`, 24 fps, ~65s) en 3 Actos con métricas reales y figuras editoriales. Guion en [`docs/GUION_VIDEO_EJECUTIVO.md`](docs/GUION_VIDEO_EJECUTIVO.md). |
| **Notebooks Analíticos (01–05)** | [`notebooks/`](notebooks/) | Ciclo completo ejecutado: EDA Inferencial, Modelado Calibrado, Motor Prescriptivo, Odysseus/Power BI y Mejoras Senior (Weibull, Mondrian, AIPW, MILP). |
| **Power BI Star Schema** | [`data/powerbi/`](data/powerbi/) · [`powerbi/`](powerbi/) | 8 tablas Dim/Fact exportadas, medidas DAX ([`dax_measures.dax`](powerbi/dax_measures.dax)) y especificación de 4 páginas ([`POWERBI_DASHBOARD_SPEC.md`](powerbi/POWERBI_DASHBOARD_SPEC.md)). |
| **API REST, CLI & Contenedor** | [`src/churn_decision/api.py`](src/churn_decision/api.py) · [`cli.py`](src/churn_decision/cli.py) · [`Containerfile`](Containerfile) | Servicio FastAPI + Pydantic V2 con triaje Conformal HITL, pipeline CLI idempotente y contenedor multi-stage para Podman/Docker. |
| **Documentación Técnica y Glosario** | [`docs/`](docs/) | Manual de operación ([`MANUAL_OPERACION_Y_DASHBOARD.md`](docs/MANUAL_OPERACION_Y_DASHBOARD.md)), glosario técnico ([`GLOSARIO_TECNICO.md`](docs/GLOSARIO_TECNICO.md)), comparativa y estado del arte ([`COMPARATIVA_Y_ESTADO_DEL_ARTE.md`](docs/COMPARATIVA_Y_ESTADO_DEL_ARTE.md)), arquitectura C4 ([`ARQUITECTURA_Y_REVISION_SENIOR.md`](docs/ARQUITECTURA_Y_REVISION_SENIOR.md)) y formulación matemática ([`INTERPRETACION_PEDAGOGICA_Y_FORMULACION_MATEMATICA.md`](docs/INTERPRETACION_PEDAGOGICA_Y_FORMULACION_MATEMATICA.md)). |

---

## 2. Marco Teórico y Formulación del Problema (Vaughan Cap. 3 y 4)

La mayoría de los proyectos de *Churn* se detienen en la capa predictiva (*"¿quién va a cancelar?"*) y aplican reglas heurísticas ingenuas como otorgar descuentos masivos al decil superior de riesgo. Siguiendo la metodología de Daniel Vaughan, este proyecto parte del **objetivo de negocio hacia atrás** (*Start with the business and work backward*):

### 2.1 Secuencia de los "Por qué" (*Sequence of Why Questions*)
1. **Acción intuitiva:** *"¿Cómo bajamos el churn?"* → Riesgo de destruir margen reteniendo clientes no rentables.
2. **Propósito comercial:** *"¿Por qué?"* → Proteger el **MRR** (*Monthly Recurring Revenue*), dado que el costo de adquisición ($CAC \approx \$320$) supera el costo de retención focalizada.
3. **Objetivo real (Hard KPI):** **Maximizar el Beneficio Neto Esperado ($\Delta \text{CLV} - \text{Costo}$)** mediante personalización de palancas, incluyendo explícitamente **`NO_ACTION`** cuando intervenir destruye valor.

### 2.2 Arquitectura Analítica en Tres Capas + Gobernanza MLOps

```mermaid
flowchart LR
    A["1. Descriptiva e Inferencial\n(Notebook 01 · BH-FDR)"] --> B["2. Predictiva Calibrada\n(Notebook 02 · Platt / SHAP)"]
    B --> C["3. Prescriptiva y Palancas\n(Notebook 03 · 6 Levers)"]
    C --> D["4. Odysseus & BI\n(Notebook 04 · Conformal / PSI)"]
    D --> E["5. Senior Upgrades\n(Notebook 05 · Weibull / AIPW / MILP)"]
    E --> F["Producción\n(FastAPI · CLI · HTML · MP4)"]
```

| Capa | Pregunta Clave | Implementación en el Proyecto |
| :--- | :--- | :--- |
| **Descriptiva e Inferencial** | ¿Qué drivers separan significativamente el abandono y dónde están las colas de riesgo? | Pruebas paramétricas (Welch *t*-test) y no paramétricas (Mann-Whitney *U*, $\chi^2$), tamaños del efecto (Cohen's $d$, *Rank-Biserial* $r$, Cramér's $V$), IC 95% de Wilson y corrección múltiple **Benjamini-Hochberg FDR**. |
| **Predictiva Calibrada** | ¿Cuál es la probabilidad calibrada $\hat{P}(\text{Churn}_i = 1 \mid X_i)$? | *Feature engineering* guiado por hipótesis conductuales, benchmarking 5-fold CV de 8 familias de modelos, *tuning* en train, calibración Platt/Isotónica en validación, **IC 95% Bootstrap** en test, auditoría por *slices* e interpretabilidad **SHAP**. |
| **Prescriptiva & Causal (Cap. 4)** | ¿Qué palanca física o humana maximiza el beneficio neto esperado bajo restricciones? | Evaluación contrafactual de **6 acciones** (Físicas/UX y Humanas: Restricciones y Preferencias/*Loss-Aversion*), optimización heurística y **MILP exacta**, supervivencia **Weibull MLE**, estimación causal **AIPW Doubly Robust + Placebo** y análisis **Tornado OAT**. |
| **Gobernanza MLOps (Odysseus)** | ¿Es fiable la predicción en producción y cuándo escalar a revisión humana? | Auditoría multivariante (VIF, Mardia, Bartlett, KMO, Mahalanobis), **Split & Mondrian Conformal** ($\alpha = 0.10$), monitoreo **PSI / KS**, contrato semántico YAML, FastAPI y `Containerfile`. |

---

## 3. Hallazgos Principales (Resultados Verificados)

### 3.1 Auditoría de Datos y Estadística Inferencial ([Notebook 01](notebooks/01_marco_teorico_y_eda_inferencial.ipynb))
* **Dataset público reproducible:** IBM Telco Customer Churn (`7,043` registros, `21` columnas; tasa base de churn **26.54%** / `1,869` bajas, concentrando **30.50%** del MRR total: `\$139,130.85` de `\$456,116.60`).
* **Calidad de datos:** `11` valores en blanco en `TotalCharges` correspondientes exactamente a clientes con `tenure == 0`, preservados con indicador explícito `total_charges_was_missing` e imputación `0.0`.
* **Drivers con mayor tamaño del efecto (BH-FDR $q < 0.05$):**
  * Numéricos: `avg_charge_per_service` ($d = 0.9677$, Spearman $\rho = 0.4096$), `tenure` ($d = -0.8522$), `TotalCharges` ($d = -0.4582$) y `MonthlyCharges` ($d = 0.4463$).
  * Categóricos: `Contract` ($\chi^2 = 1,184.60$), `is_fiber_no_support` ($\chi^2 = 977.78$), `tenure_cohort` ($\chi^2 = 927.33$), `OnlineSecurity`, `TechSupport`, `InternetService` y `PaymentMethod`.
  * **Microsegmento crítico en las colas:** `Month-to-month + Fiber optic + Electronic check` (`n = 1,307`) alcanza **60.37%** de churn (IC 95% Wilson `[57.69%, 62.98%]`).
* **Diseño de A/B Test (Cap. 4):** Para detectar una caída de 4 pp con 80% de poder estadístico y $\alpha = 0.05$, se requieren **1,814 clientes por brazo** (`3,628` totales).

![Distribuciones Numéricas](reports/figures/01_numeric_distributions_by_churn.png)
![Tasas de Churn con IC Wilson](reports/figures/02_categorical_churn_rates_wilson_ci.png)

### 3.2 Modelado Predictivo Robusto y Calibración ([Notebook 02](notebooks/02_feature_engineering_y_modelado_robusto.ipynb))
* **Split estricto sin *data leakage*:** `Train (4,225)` / `Val (1,409)` / `Test (1,409)` estratificado antes de cualquier transformación o ajuste.
* **Validación de hipótesis de negocio en Train:** `is_early_tenure_high_bill` (`73.07%` vs `22.34%`, **+50.72 pp**) e `is_fiber_no_support` (`55.39%` vs `16.89%`, **+38.49 pp**).
* **Benchmarking 5-Fold CV (8 familias):** Gracias al *feature engineering* guiado por hipótesis, `LogisticRegression` obtuvo el mejor desempeño en CV (`ROC-AUC = 0.8517 ± 0.0127`, *overfit gap* de apenas `0.0074`, `Brier = 0.1324`) y en Validación (`ROC-AUC = 0.8394`, latencia `19.8 ms / 1k filas`), superando a `XGBoost` (`0.8377`), `RandomForest` (`0.8374`), `HistGradientBoosting` (`0.8356`) y `LightGBM` (`0.8354`).
* **Métricas en Test Set intacto (Platt `Calibrated_sigmoid`, 1,000 réplicas Bootstrap):**
  * **ROC-AUC:** `0.8500` (IC 95% `[0.8288, 0.8697]`)
  * **PR-AUC:** `0.6717` (IC 95% `[0.6289, 0.7146]`)
  * **Brier Score:** `0.1334` (IC 95% `[0.1254, 0.1421]`)
  * **ECE (Expected Calibration Error):** `0.0180` (IC 95% `[0.0167, 0.0440]`)

![Diagnósticos de Test y Calibración](reports/figures/06_test_roc_pr_calibration_cm.png)
![Top Drivers SHAP](reports/figures/07_shap_top_drivers.png)

### 3.3 Capa Prescriptiva: Palancas y ROI ([Notebook 03](notebooks/03_analisis_prescriptivo_y_palancas.ipynb))
Evaluación sobre la cohorte Test (`1,409` clientes, CLV base total `\$894,550.30`):

| Política Evaluada | Clientes Intervenidos | Costo Total | Beneficio Neto Incremental | ROI | Caída de Churn |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Status Quo (`NO_ACTION`) | 0 (0.0%) | \$0.00 | \$0.00 | 0.0% | 0.00 pp |
| 2. *Predictive-Only* (15% Descuento al Top 30% Riesgo) | 400 (28.4%) | \$23,364.56 | \$22,067.66 | 94.5% | 3.39 pp |
| 3. Nudge Conductual Uniforme (*Loss-Frame*) | 980 (69.6%) | \$3,430.00 | \$21,229.01 | 618.9% | 1.96 pp |
| **4. Vaughan Prescriptiva Personalizada (Sin Límite)** | **980 (69.6%)** | **\$15,495.28** | **\$45,690.83** | **294.9%** | **4.54 pp** |
| **5. Prescriptiva con Presupuesto ($\le \$15,000$)** | **890 (63.2%)** | **\$14,997.08** | **\$45,545.09** | **303.7%** | **4.49 pp** |

> **Conclusión clave:** La personalización prescriptiva duplica con creces el beneficio neto del enfoque puramente predictivo (**\$45,690.83 vs. \$22,067.66**) gastando **33.7% menos** y dejando explícitamente en `NO_ACTION` al **30.45%** (`429` clientes de bajo riesgo/margen donde intervenir no es rentable).

![Políticas Prescriptivas y Frontera de Presupuesto](reports/figures/08_prescriptive_policies_and_budget_frontier.png)
![Sensibilidad Causal y Margen](reports/figures/09_causal_uplift_margin_sensitivity.png)

### 3.4 Criterios Proyecto Odysseus y Capa Semántica Power BI ([Notebook 04](notebooks/04_odysseus_powerbi_y_marco_matematico.ipynb))
* **Business Objectives vs. Business Questions (Prevención de Error Tipo III):** Contrato estratégico **CoNVO** y matriz alineada al ciclo de vida de 10 etapas de Odysseus.
* **Auditoría Multivariante (Odysseus Etapa 5):** VIF (`MonthlyCharges = 15.95`, `service_count = 14.83`, `TotalCharges = 10.29`), Test de Mardia ($b_{1,p} = 17.533, b_{2,p} = 38.290, p < 0.0001$), Esfericidad de Bartlett ($\chi^2 = 38,848.07, p < 0.0001$), KMO (`0.4993`) y Distancia de Mahalanobis (`12` outliers = `0.17%` al $\chi^2_{0.999}(5)$).
* **Predicción Conforme ($\alpha = 0.10$, Etapa 6):** Cobertura empírica en Test del **`91.06%`** (superando el objetivo $\ge 90\%$), con `75.09%` de predicciones unívocas y `24.91%` en zona de revisión (`Uncertain / Review`).
* **Monitoreo MLOps PSI & KS (Etapa 10):** Estabilidad total entre Train y Test (`PSI <= 0.0151` en todas las variables y score calibrado).

![Cockpit Ejecutivo Power BI Preview](reports/figures/10_powerbi_executive_cockpit_preview.png)

### 3.5 Mejoras Senior Implementadas y Análisis Sensitivo Analítico ([Notebook 05](notebooks/05_mejoras_y_analisis_sensitivo.ipynb))
* **Supervivencia Weibull MLE (`shape k = 0.6400 < 1`, `lambda = 222.3m`):** Demuestra mortalidad temprana (*decreasing hazard*); el CLV exponencial subestimaba un **`+27.24%`** el valor de la cohorte `0-6m` (`\$348.99` vs `\$438.71` Weibull condicional).
* **Mondrian Conformal ($\alpha = 0.10$):** Corrige el déficit de cobertura del Conformal Global en `7-12m` (`84.06%` → **`89.86%`**, `+5.80 pp`) y `0-6m` (`88.42%` → **`90.03%`**, `+1.61 pp`).
* **Estimación Causal Doubly Robust (AIPW 5-Fold + Placebo):** Controlando sesgo de selección (`-14` a `-18.5 pp`), estima reducciones causales relativas de `24.87%` (`TechSupport`), `25.78%` (`OnlineSecurity`) y `16.03%` (`Auto-Pay`); **Test Placebo (`gender == Female`) superado** (`+0.22 pp`, IC 95% `[-1.52, +1.96]`).
* **Optimización Exacta MILP + Tornado OAT:** Bajo `\$15k` y `400` cupos operativos, MILP alcanza **`\$44,487.13`** netos (`ROI 338.29%`); el Tornado OAT identifica `CLV Horizon` (`\$59.2k` swing) y `Uplift Causal` (`\$48.2k` swing) como los drivers financieros dominantes.

![Tornado OAT y Sensibilidad MILP](reports/figures/12_sensitivity_tornado_and_milp.png)
![Supervivencia Weibull y Mondrian Conformal](reports/figures/13_survival_mondrian_comparison.png)

---

## 4. Estructura del Proyecto

```text
churn-prescriptive-analytics/
├── pyproject.toml                  # Gestión de dependencias y build con uv + hatchling
├── Containerfile                   # Imagen multi-stage Podman/Docker para FastAPI
├── README.md
├── config/
│   └── semantic_contract.yaml      # Contrato semántico de KPIs, palancas y umbrales MLOps
├── data/
│   ├── raw/                        # telco_customer_churn.csv (descarga reproducible)
│   ├── processed/                  # Splits 60/20/20, predicciones calibradas y artefacto joblib
│   └── powerbi/                    # Esquema estrella (8 CSVs Dim/Fact) para Power BI y Dashboard HTML
├── docs/
│   ├── ARQUITECTURA_Y_REVISION_SENIOR.md
│   ├── COMPARATIVA_Y_ESTADO_DEL_ARTE.md
│   ├── GLOSARIO_TECNICO.md
│   ├── GUION_VIDEO_EJECUTIVO.md
│   ├── INTERPRETACION_PEDAGOGICA_Y_FORMULACION_MATEMATICA.md
│   └── MANUAL_OPERACION_Y_DASHBOARD.md
├── images/
│   └── guillen_logo.png            # Logo/avatar de autoría para README y documentación
├── powerbi/
│   ├── dax_measures.dax            # Medidas DAX (CLV, ROI Prescriptivo, Uplift, PSI, Conformal)
│   └── POWERBI_DASHBOARD_SPEC.md   # Modelo relacional ER y diseño de 4 páginas (Storytelling 3 Actos)
├── reports/
│   ├── dashboard/
│   │   └── churn_prescriptive_dashboard.html       # Dashboard interactivo autocontenido (sin servidor)
│   ├── figures/                                    # 13 visualizaciones de calidad editorial (PNG 180 DPI)
│   └── video/
│       └── churn_prescriptive_executive_showcase.mp4  # Video ejecutivo HD (1280x720, 24 fps)
├── src/
│   └── churn_decision/
│       ├── config.py               # Rutas y supuestos explícitos de unit economics (BusinessEconomics)
│       ├── data.py                 # Descarga, auditoría de calidad, limpieza y split estratificado
│       ├── features.py             # HypothesisFeatureBuilder compatible con sklearn Pipeline
│       ├── statistics.py           # Estadística descriptiva, pruebas paramétricas/no paramétricas, FDR y poder
│       ├── modeling.py             # Benchmarking CV, RandomizedSearchCV, calibración, bootstrap y slices
│       ├── prescriptive.py         # Motor de CLV, catálogo de palancas Cap. 4, frontera ROI y sensibilidad
│       ├── causal.py               # Estimación causal Doubly Robust (AIPW 5-Fold) + Test Placebo
│       ├── survival.py             # Supervivencia Weibull MLE y CLV condicional
│       ├── optimization.py         # Optimización exacta MILP bajo restricciones de presupuesto y capacidad
│       ├── odysseus.py             # VIF, Mardia, Bartlett, KMO, Mahalanobis, Split/Mondrian Conformal y PSI/KS
│       ├── powerbi_export.py       # Exportador dimensional Star Schema para Power BI
│       ├── dashboard.py            # Generador del Dashboard HTML autocontenido
│       ├── video_generator.py      # Generador del Video Ejecutivo MP4 (Pillow + imageio-ffmpeg)
│       ├── api.py                  # Servicio REST FastAPI + Pydantic V2 con triaje Conformal HITL
│       ├── cli.py                  # Entrypoint CLI idempotente de entrenamiento y exportación
│       └── visualization.py        # Utilidades editoriales de visualización
├── notebooks/
│   ├── 01_marco_teorico_y_eda_inferencial.ipynb
│   ├── 02_feature_engineering_y_modelado_robusto.ipynb
│   ├── 03_analisis_prescriptivo_y_palancas.ipynb
│   ├── 04_odysseus_powerbi_y_marco_matematico.ipynb
│   └── 05_mejoras_y_analisis_sensitivo.ipynb
└── tests/
    ├── test_data.py
    ├── test_statistics.py
    ├── test_modeling.py
    ├── test_prescriptive.py
    ├── test_odysseus_powerbi.py
    ├── test_improvements.py
    └── test_deliverables.py
```

---

## 5. Reproducibilidad, Ejecución y Despliegue

Proyecto gestionado con **`uv`** y validado con **`pytest`** y **`ruff`**:

```powershell
# 1. Instalar entorno reproducible
uv sync

# 2. Ejecutar suite de pruebas unitarias y linter
uv run pytest -v
uv run ruff check src tests

# 3. Ejecutar pipeline end-to-end headless (CLI)
uv run python -m churn_decision.cli --budget 15000 --ops-cap 450

# 4. Regenerar Dashboard HTML autocontenido y Video Ejecutivo MP4
uv run python -m churn_decision.dashboard
uv run python -m churn_decision.video_generator

# 5. Levantar servicio REST de decisión (FastAPI) o construir contenedor Podman/Docker
uv run uvicorn churn_decision.api:app --host 0.0.0.0 --port 8000
podman build -f Containerfile -t churn-prescriptive-api:1.0.0 .
```

### 5.1 Acceso al Dashboard Interactivo (`github.io`, Local y FastAPI)

Dado que GitHub muestra el código fuente de los archivos `.html` en la vista de repositorio, el proyecto publica el dashboard interactivo en tres modalidades:

1. **En vivo con 1 clic (GitHub Pages):**  
   👉 **https://guillenconcepcion.github.io/churn-prescriptive-analytics/**  
   *(Activación en GitHub: `Settings → Pages → Source: Deploy from a branch → Branch: main → Folder: /docs`, servido desde [`docs/index.html`](docs/index.html)).*
2. **Local directo en navegador (sin servidor):**
   ```powershell
   Start-Process docs\index.html
   ```
3. **Servido desde la API REST FastAPI:**
   Levanta `uv run uvicorn churn_decision.api:app --port 8000` y abre `http://127.0.0.1:8000/dashboard`.

Para la guía detallada de operación, ejemplos de petición a la API y uso de los filtros del dashboard, consulta [`docs/MANUAL_OPERACION_Y_DASHBOARD.md`](docs/MANUAL_OPERACION_Y_DASHBOARD.md).

---

## 6. Autor

<table>
  <tr>
    <td width="115" align="center" valign="middle">
      <img src="images/guillen_logo.png" alt="Guillén Concepción" width="96" />
    </td>
    <td valign="middle">
      <strong>Guillén Concepción</strong> — <em>Senior Data Scientist &amp; MLOps Engineer</em><br/>
      Experto en diseño, desarrollo y despliegue de soluciones integrales de Inteligencia Artificial. Pragmático y centrado en el valor de negocio, abarcando desde la fase de investigación (CRISP-DM) hasta sistemas de producción escalables, resilientes y auditables utilizando arquitecturas Cloud-Native y prácticas MLOps.<br/><br/>
      <strong>LinkedIn:</strong> <a href="https://www.linkedin.com/in/guillen-concepcion-25266b127">linkedin.com/in/guillen-concepcion-25266b127</a> ·
      <strong>GitHub:</strong> <a href="https://github.com/GuillenConcepcion">github.com/GuillenConcepcion</a> ·
      <strong>Email:</strong> <a href="mailto:guillenconcepcion@gmail.com">guillenconcepcion@gmail.com</a>
    </td>
  </tr>
</table>
