# Glosario Técnico — Decision Science, Estadística, Causalidad y MLOps

> Referencia terminológica oficial del proyecto **`churn-prescriptive-analytics`**. Cada definición conecta el fundamento matemático/teórico con su implementación concreta en `src/churn_decision/` y los notebooks analíticos (`01`–`05`).

---

## 1. Estrategia de Negocio y Marco Vaughan (Cap. 3 y 4)

| Término | Definición Técnica y Relevancia de Negocio | Referencia en el Proyecto |
| :--- | :--- | :--- |
| **Secuencia de los "Por qué" (*Sequence of Why Questions*)** | Técnica propuesta por Daniel Vaughan para ir desde el objetivo de negocio hacia atrás (*work backward*) evitando optimizar métricas proxy engañosas (e.g., bajar el churn a costa de destruir margen). | `README.md`, Notebook `01` |
| **Hard KPI vs. Soft KPI** | Un **Hard KPI** mide impacto financiero directo y auditable (e.g., *Beneficio Neto Esperado* = $\Delta\text{CLV} - \text{Costo}$); un **Soft KPI** mide señales intermedias o conductuales (e.g., tasa de apertura, *churn rate* bruto) que no garantizan rentabilidad por sí solos. | `config.py`, Notebook `01` y `03` |
| **Error Tipo III** | Resolver con excelencia técnica la **pregunta de negocio equivocada**. Se previene separando formalmente *Business Objectives* de *Business Questions* mediante el contrato estratégico **CoNVO**. | Notebook `04`, `semantic_contract.yaml` |
| **MRR (*Monthly Recurring Revenue*)** | Ingreso mensual recurrente generado por la base activa de clientes. En este dataset, el `26.54%` de clientes que abandonan concentra el `30.50%` del MRR total (`$139,130.85`). | `data.py`, Notebook `01` |
| **CAC (*Customer Acquisition Cost*)** | Costo promedio de adquirir un nuevo cliente (parametrizado explícitamente en `$320.00` dentro de `BusinessEconomics`). Justifica invertir en retención focalizada cuando el costo de intervención es inferior al CLV recuperable. | `config.py` (`BusinessEconomics`) |
| **CLV (*Customer Lifetime Value*)** | Valor presente neto de los márgenes futuros esperados de un cliente durante un horizonte finito $H$ (24 meses por defecto) descontados a una tasa mensual $r$ (`WACC` mensual `1%`). | `prescriptive.py`, `survival.py` |
| **Palancas Físicas vs. Humanas (Cap. 4)** | Taxonomía de Vaughan para clasificar intervenciones accionables: **Físicas/UX** (cambios de producto o fricción, como soporte técnico o autopago) y **Humanas** (restricciones contractuales o preferencias/economía conductual como *Loss-Aversion Nudge*). | `prescriptive.py`, `dim_lever.csv` |
| **`NO_ACTION` Explícito** | Palanca de decisión válida y obligatoria en todo motor prescriptivo: cuando ninguna intervención ofrece beneficio neto esperado positivo ($\Delta\text{CLV} - \text{Costo} \le 0$), la decisión óptima es **no intervenir** (`30.45%` de la cohorte Test). | `prescriptive.py`, Notebook `03` |

---

## 2. Estadística Inferencial y Auditoría Multivariante

| Término | Definición Técnica y Relevancia de Negocio | Referencia en el Proyecto |
| :--- | :--- | :--- |
| **Welch *t*-test & Mann-Whitney *U*** | Pruebas de contraste de hipótesis para comparar variables numéricas entre *Churn* y *No-Churn*: Welch no asume varianzas iguales; Mann-Whitney *U* es no paramétrica y robusta ante asimetría y colas pesadas. | `statistics.py`, Notebook `01` |
| **Tamaño del Efecto (Cohen's $d$, Rank-Biserial $r$, Cramér's $V$)** | Cuantifica la **magnitud práctica** de una diferencia, independientemente del tamaño muestral $n$ (a diferencia del *p-value*, que siempre tiende a 0 cuando $n$ crece). | `statistics.py` |
| **Benjamini-Hochberg FDR ($q$-value)** | Procedimiento de corrección por pruebas múltiples que controla la tasa esperada de falsos descubrimientos (*False Discovery Rate*) al evaluar decenas de hipótesis simultáneamente ($\alpha = 0.05$). | `statistics.py`, Notebook `01` |
| **Intervalo de Confianza de Wilson (IC 95%)** | Intervalo de confianza para proporciones (tasas de churn por segmento) con mejor cobertura que la aproximación normal de Wald, especialmente en proporciones extremas o subgrupos pequeños. | `statistics.py`, Figura `02` |
| **Poder Estadístico y MDE (*Minimum Detectable Effect*)** | Probabilidad ($1 - \beta = 80\%$) de detectar un efecto real de magnitud al menos MDE (e.g., `-4 pp` en churn) con significancia $\alpha = 0.05$ en un experimento A/B (`1,814` clientes por brazo). | `statistics.py`, Notebook `01` |
| **VIF (*Variance Inflation Factor*)** | Mide la multicolinealidad entre predictores numéricos ($\text{VIF}_j = 1 / (1 - R_j^2)$). Valores $> 10$ (como `MonthlyCharges = 15.95`) justifican regularización L2 o selección estructural. | `odysseus.py`, Notebook `04` |
| **Test de Mardia, Bartlett y KMO** | Diagnósticos multivariantes de normalidad conjunta (asimetría y curtosis de Mardia), esfericidad de la matriz de correlación (Bartlett) y adecuación muestral para reducción dimensional (Kaiser-Meyer-Olkin). | `odysseus.py`, Notebook `04` |
| **Distancia de Mahalanobis** | Distancia multivariante que incorpora la matriz de covarianza $\Sigma^{-1}$ para detectar *outliers* combinados (e.g., clientes cuya combinación de antigüedad y factura es anómala al umbral $\chi^2_{0.999}$). | `odysseus.py`, Notebook `04` |

---

## 3. Modelado Predictivo, Calibración e Interpretabilidad

| Término | Definición Técnica y Relevancia de Negocio | Referencia en el Proyecto |
| :--- | :--- | :--- |
| ***Zero-Leakage Split*** | Separación estratificada estricta (`Train 60% / Val 20% / Test 20%`) ejecutada **antes** de cualquier imputación, escalado, *feature engineering* con estadísticas o calibración, evitando filtración de información futura. | `data.py`, `modeling.py` |
| **ROC-AUC y PR-AUC** | **ROC-AUC** evalúa la capacidad de ordenamiento global entre positivos y negativos (`0.8500` en Test); **PR-AUC** (*Precision-Recall*) es más informativa ante clases desbalanceadas (`0.6717`). | `modeling.py`, Figura `06` |
| **Calibración Probabilística (Platt Scaling / Isotónica)** | Ajuste post-entrenamiento en el conjunto de validación para garantizar que un score $\hat{p} = 0.70$ corresponda realmente a un `70%` de frecuencia empírica de abandono. **Indispensable** antes de multiplicar $\hat{p}$ por dólares (CLV). | `modeling.py` (`Calibrated_sigmoid`) |
| **Brier Score y ECE (*Expected Calibration Error*)** | Métricas de calidad probabilística: **Brier** mide el error cuadrático medio entre probabilidades y etiquetas (`0.1334`); **ECE** mide la brecha ponderada entre probabilidad predicha y tasa observada por *bins* (`0.0180`). | `modeling.py`, `test_modeling.py` |
| **Bootstrap No Paramétrico (IC 95%)** | Remuestreo con reemplazo (`1,000` réplicas sobre el conjunto Test) para estimar intervalos de confianza empíricos de todas las métricas de evaluación sin supuestos paramétricos. | `modeling.py`, `test_metrics_ci.csv` |
| **SHAP (*SHapley Additive exPlanations*)** | Marco de teoría de juegos cooperativos que descompone la predicción individual de un modelo en contribuciones aditivas de cada *feature*, garantizando consistencia y trazabilidad ante negocio. | Notebook `02`, Figura `07` |

---

## 4. Inferencia Causal, Supervivencia y Optimización Prescriptiva

| Término | Definición Técnica y Relevancia de Negocio | Referencia en el Proyecto |
| :--- | :--- | :--- |
| **Supervivencia Weibull MLE** | Modelo paramétrico de tiempo hasta el evento (*time-to-churn*) con función de riesgo $h(t) = \frac{k}{\lambda}(t/\lambda)^{k-1}$. Un parámetro de forma $k < 1$ (`0.6400`) confirma **mortalidad infantil** (*decreasing hazard*), corrigiendo la subestimación de CLV del modelo exponencial constante (`+27.24%` en `0-6m`). | `survival.py`, Notebook `05` |
| **AIPW (*Augmented Inverse Probability Weighting* / Doubly Robust)** | Estimador causal observacional que combina un modelo de propensión (*propensity score*) y un modelo de resultado (*outcome regression*) mediante *cross-fitting* (5-Fold). Es consistente si **al menos uno** de los dos modelos está correctamente especificado. | `causal.py`, Notebook `05` |
| **Test Placebo (Falsificación Causal)** | Prueba de validez interna donde se aplica el estimador causal sobre una variable que no debería causar churn (e.g., `gender == Female`). Un efecto estimado cercano a cero (`+0.22 pp`, IC 95% incluye `0`) respalda la ausencia de sesgo espurio. | `causal.py`, Notebook `05` |
| **Evaluación Contrafactual** | Simulación del resultado esperado $\mathbb{E}[Y(a) \mid X_i]$ bajo cada palanca candidata $a \in \mathcal{A}$ para un mismo cliente $i$, permitiendo comparar qué ocurriría si aplicáramos una acción distinta a la óptima. | `prescriptive.py`, `fact_lever_counterfactuals.csv` |
| **Frontera Eficiente de Presupuesto y MILP** | **Programación Lineal Entera Mixta (*Mixed-Integer Linear Programming*)**: optimización exacta que selecciona a lo sumo una palanca $x_{i,a} \in \{0,1\}$ por cliente maximizando el beneficio neto sujeto a restricciones simultáneas de presupuesto (`$15,000`) y capacidad operativa (`400` cupos). | `optimization.py`, Notebook `05` |
| **Análisis de Sensibilidad Tornado OAT (*One-At-a-Time*)** | Perturbación controlada de un supuesto económico/causal a la vez (margen bruto, horizonte CLV, *uplift* causal, costo operativo) para rankear qué incertidumbre impacta más el beneficio neto. | `optimization.py`, Figura `12` |

---

## 5. Gobernanza MLOps y Estándar Proyecto Odysseus

| Término | Definición Técnica y Relevancia de Negocio | Referencia en el Proyecto |
| :--- | :--- | :--- |
| **Split Conformal Prediction ($\alpha = 0.10$)** | Marco de cuantificación de incertidumbre **libre de distribución** que produce conjuntos de predicción con garantía matemática de cobertura marginal $\ge 1 - \alpha$ (`91.06%` en Test), derivando casos ambiguos (`{0, 1}`) a revisión **HITL** (*Human-in-the-Loop*). | `odysseus.py`, `api.py`, Notebook `04` |
| **Mondrian Conformal Prediction** | Extensión condicional por grupos (*slices*, e.g. cohortes de antigüedad) que calibra un cuantil $\hat{q}_g$ independiente por segmento, eliminando déficits de cobertura en subgrupos críticos (`7-12m`: `84.06%` → `89.86%`). | `odysseus.py`, Notebook `05` |
| **PSI (*Population Stability Index*) y Test KS** | Indicadores de monitoreo de *data drift* y *prediction drift* entre entrenamiento y producción. Umbrales Odysseus: `PSI < 0.10` (Estable), `0.10–0.25` (Alerta), `> 0.25` (Crítico / Reentrenamiento). | `odysseus.py`, `fact_drift_psi.csv` |
| **Contrato Semántico (*Semantic Contract*)** | Archivo declarativo ([`config/semantic_contract.yaml`](../config/semantic_contract.yaml)) que fija definiciones únicas de KPIs, supuestos financieros, umbrales de drift y esquemas entre Notebooks, API, Power BI y Dashboard HTML. | `config/semantic_contract.yaml` |
| **Star Schema (Esquema Estrella)** | Modelo dimensional de Business Intelligence compuesto por tablas de dimensiones (`dim_customer`, `dim_lever`) y tablas de hechos (`fact_customer_prescriptive`, `fact_lever_counterfactuals`, etc.) optimizado para DAX y filtrado analítico. | `powerbi_export.py`, `data/powerbi/` |
| **CLI Idempotente y Containerfile Multi-Stage** | Ejecución desatendida reproducible sin notebooks ([`cli.py`](../src/churn_decision/cli.py)) y empaquetado de mínimo tamaño compatible con **Podman / Docker** ([`Containerfile`](../Containerfile)) con *healthcheck* nativo sobre **FastAPI + Pydantic V2**. | `cli.py`, `api.py`, `Containerfile` |
