# Comparativa con Otros Trabajos y Evolución Técnica del Proyecto

**Autor:** Guillén Concepción — *Senior Data Scientist & MLOps Engineer*  
**Proyecto:** `churn-prescriptive-analytics` (Customer Churn & Profitable Retention Decision Science)

---

## 1. Propósito de esta Comparativa

En el ecosistema de Data Science existen cientos de implementaciones públicas sobre el dataset *IBM Telco Customer Churn* y sobre retención de clientes en telecomunicaciones y SaaS. Sin embargo, la mayoría optimiza únicamente una dimensión aislada (por ejemplo, maximizar `ROC-AUC` en un notebook o estimar un modelo de supervivencia sin conexión con el presupuesto comercial).

Este documento compara **`churn-prescriptive-analytics`** frente a cuatro arquetipos representativos de la industria, la academia y el ecosistema hermano **Proyecto Odysseus**, y documenta explícitamente **qué ideas y técnicas se adoptaron de cada referente** y **qué mejora cuantitativa verificada produjeron**.

---

## 2. Matriz Comparativa Multidimensional

| Dimensión / Capacidad | A. Notebooks Clásicos (Kaggle / *Predictive-Only*) | B. Enfoques Académicos de *Uplift / Causal ML* | C. Modelos Tradicionales de Supervivencia / CLV | D. Proyectos Hermanos *Odysseus* (Especializados) | **Presente Trabajo (`churn-prescriptive-analytics`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Formulación desde Negocio (Hard KPIs / CoNVO)** | No (métrica técnica aislada) | Parcial (CATE sin P&L completo) | Parcial (CLV sin palancas) | Alta (en cada vertical) | **Completa** (Vaughan Cap. 3–4 + CoNVO + `NO_ACTION`) |
| **Control *Zero-Leakage* y Estadística Inferencial** | Frecuentemente débil (fuga en escalado/SMOTE) | Media | Media-Alta | Alta | **Estricta** (60/20/20, Welch/MW-U, Wilson CI, BH-FDR, VIF/Mardia/KMO) |
| **Calibración Probabilística Auditada (Brier / ECE)** | Rara vez evaluada | Rara vez calibrada | N/A (curvas $S(t)$) | Alta | **Sí** (Platt Scaling en Val, `ECE = 0.0180`, Bootstrap 1,000x) |
| **Supervivencia y CLV Dinámico (*Time-to-Event*)** | No | No | **Sí** (KM / Cox / Weibull) | **Sí** (`telco_churn_intelligence`) | **Sí** (Weibull MLE $k = 0.64 < 1$, corrige `+27.24%` en `0–6m`) |
| **Inferencia Causal y Validación Placebo** | No (correlación = causalidad) | **Sí** (AIPW / DML / Causal Forest) | No | **Sí** (`causal-inference-odysseus`) | **Sí** (AIPW Doubly Robust 5-Fold + Test Placebo superado) |
| **Catálogo de Palancas Físicas y Conductuales** | No (regla heurística Top-K descuento) | Parcial (tratamiento binario $T \in \{0,1\}$) | No | Parcial (precio / bundle) | **Sí** (6 palancas físicas/UX y humanas + `NO_ACTION` en `30.45%`) |
| **Optimización Bajo Restricciones Operativas** | No | Rara vez (greedy simple) | No | Sí (SLSQP en pricing) | **Exacta (MILP)** con presupuesto (`$15k`) + capacidad (`400` cupos) |
| **Cuantificación de Incertidumbre (Conformal / HITL)** | No | Intervalos CATE | Bandas de confianza KM | Sí (Bandas bayesianas / HITL) | **Sí** (Split & **Mondrian Conformal** $\alpha = 0.10$, cobertura `91.06%`) |
| **Sensibilidad Financiera y Causal** | No | Rara vez | Escenarios manuales | Parcial | **Sí** (Matriz Margen×Uplift + **Tornado OAT** cuantitativo) |
| **Gobernanza MLOps y Monitoreo de Drift** | No | No | No | Alta (PSI / Feast / Redis) | **Sí** (PSI/KS `Max PSI = 0.0151`, contrato semántico YAML) |
| **Despliegue Productivo (CLI, API, Contenedor)** | No (solo `.ipynb`) | No (scripts de investigación) | Rara vez | Sí (FastAPI / Streamlit) | **Sí** (CLI idempotente, FastAPI + Pydantic V2, `Containerfile` Podman) |
| **Superficies de Consumo Ejecutivo (BI / Video)** | Gráficos estáticos en notebook | Gráficos estáticos | Reportes puntuales | Streamlit / Power BI | **Cuádruple**: Power BI Star Schema + Dashboard HTML offline + Video MP4 + Docs |

---

## 3. Mapa de Convergencia: De Dónde Proviene Cada Mejora

```mermaid
flowchart TD
    V["Daniel Vaughan\n(Cap. 3 y 4)"] -->|"Why Sequence · Hard KPIs\n6 Palancas · NO_ACTION"| CORE["churn-prescriptive-analytics\n(Motor Unificado End-to-End)"]
    O1["telco_churn_intelligence\n(Odysseus · Supervivencia)"] -->|"Weibull MLE (k < 1)\nCLV Condicional"| CORE
    O2["causal-inference-odysseus\n(Odysseus · Causalidad)"] -->|"AIPW Doubly Robust 5-Fold\n+ Test Placebo"| CORE
    O3["telco-causal-pricing-odysseus\n(Odysseus · Incertidumbre & HITL)"] -->|"Mondrian Conformal\n+ Triaje HITL + Guardrails"| CORE
    OR["Investigación Operativa\n(SciPy MILP / Sensibilidad)"] -->|"MILP Exacto (Presupuesto + Cupos)\n+ Tornado OAT"| CORE
    MLOPS["Estándar SEI QAW & MLOps\n(Podman / FastAPI / BI)"] -->|"Contrato Semántico YAML · PSI/KS\nCLI · API · HTML · MP4"| CORE
```

---

## 4. Catálogo de Ideas y Técnicas Adoptadas e Impacto Verificado

A continuación se detalla cada idea incorporada desde referentes externos y proyectos hermanos, la brecha específica que resolvió y su impacto medido sobre la cohorte Test (`1,409` clientes):

### 4.1 De *Analytical Skills for AI and Data Science* (Daniel Vaughan, Cap. 3 y 4)
* **Idea adoptada:** Partir del objetivo de negocio hacia atrás (*Sequence of Why Questions*), separar formalmente preguntas Descriptivas → Predictivas → Prescriptivas, clasificar intervenciones en palancas **Físicas/UX** y **Humanas (Restricciones y Preferencias/*Loss-Aversion*)**, e incluir **`NO_ACTION`** como decisión de primer nivel.
* **Brecha resuelta:** Superar la trampa de los trabajos *Predictive-Only* (Arquetipo A), que entregan descuentos uniformes al decil superior de riesgo destruyendo margen en clientes *Sure Things* o de bajo CLV.
* **Implementación:** [`src/churn_decision/prescriptive.py`](../src/churn_decision/prescriptive.py), Notebook `03`.
* **Impacto verificado:** El beneficio neto incremental se duplica con creces respecto a la política *Predictive-Only* (**`\$45,690.83`** vs **`\$22,067.66`**, **`+107.0%`**), gastando **`33.7%` menos** presupuesto (`\$15,495` vs `\$23,365`) y dejando explícitamente en `NO_ACTION` al **`30.45%`** de la base.

### 4.2 De `telco_churn_intelligence` (*Odysseus*) y Literatura de Análisis de Supervivencia
* **Idea adoptada:** Reemplazar la tasa de abandono constante (supervivencia exponencial $(1-p)^{t/12}$) por modelado paramétrico de tiempo hasta el evento (**Weibull MLE** con censura a la derecha) para calcular el **CLV condicional**.
* **Brecha resuelta:** La versión base subestimaba el valor de clientes jóvenes que sobreviven los primeros meses al ignorar la mortalidad temprana (*decreasing hazard*).
* **Implementación:** [`src/churn_decision/survival.py`](../src/churn_decision/survival.py), Notebook `05`.
* **Impacto verificado:** Weibull MLE confirma $k = 0.6400 < 1$ ($\lambda = 222.3\text{m}$), demostrando que el CLV exponencial subestimaba un **`+27.24%`** el valor de la cohorte crítica `0–6m` (`\$348.99` vs `\$438.71`).

### 4.3 De `causal-inference-counterfactuals-odysseus` y Literatura *Doubly Robust*
* **Idea adoptada:** Estimación causal observacional **AIPW (*Augmented Inverse Probability Weighting*)** con *cross-fitting* en 5 folds + **Test Placebo** de falsificación sobre una variable neutra (`gender == Female`).
* **Brecha resuelta:** En la versión inicial (Notebooks 01–03), el efecto de las palancas se apoyaba en supuestos parametrizados (`relative_risk_reduction_base`). Comparaciones ingenuas entre clientes con y sin soporte técnico sufrían fuerte sesgo de selección (`-14` a `-18.5 pp`).
* **Implementación:** [`src/churn_decision/causal.py`](../src/churn_decision/causal.py), Notebook `05`.
* **Impacto verificado:** Estima reducciones causales relativas realistas y descontaminadas de sesgo (`24.87%` en `TechSupport`, `25.78%` en `OnlineSecurity`, `16.03%` en `Auto-Pay`) y aprueba el **Test Placebo** (`+0.22 pp`, IC 95% `[-1.52, +1.96]`).

### 4.4 De `telco-causal-pricing-odysseus` y Literatura de *Conformal Prediction*
* **Idea adoptada:** Cuantificación de incertidumbre libre de distribución (**Split Conformal** y **Mondrian Conformal** condicional por cohorte de antigüedad, $\alpha = 0.10$) acoplada a un protocolo de triaje **HITL (*Human-in-the-Loop*)** en la API de decisión.
* **Brecha resuelta:** La auditoría por *slices* del Notebook 02 y el Conformal Global del Notebook 04 revelaron déficit de cobertura en cohortes tempranas (`7–12m` en `84.06%` y `0–6m` en `88.42%`, por debajo del objetivo `90%`).
* **Implementación:** [`src/churn_decision/odysseus.py`](../src/churn_decision/odysseus.py) y [`src/churn_decision/api.py`](../src/churn_decision/api.py), Notebooks `04` y `05`.
* **Impacto verificado:** **Mondrian Conformal** eleva la cobertura en `7–12m` de `84.06%` a **`89.86%`** (`+5.80 pp`) y en `0–6m` de `88.42%` a **`90.03%`** (`+1.61 pp`), manteniendo una cobertura global en Test del **`91.06%`** y derivando automáticamente el `24.91%` de casos ambiguos a revisión humana.

### 4.5 De Investigación Operativa (MILP) y Análisis de Decisión Financiera (Tornado OAT)
* **Idea adoptada:** Sustituir el heurístico *greedy* por ROI de una sola restricción por un solver exacto de **Programación Lineal Entera Mixta (`scipy.optimize.milp`)** capaz de respetar restricciones simultáneas de presupuesto y capacidad operativa, acompañado de un análisis **Tornado OAT (*One-At-a-Time*)**.
* **Brecha resuelta:** En operación real de CRM / Call Center no solo existe un techo financiero, sino cupos máximos de gestión humana y sensibilidad frente a supuestos macroeconómicos.
* **Implementación:** [`src/churn_decision/optimization.py`](../src/churn_decision/optimization.py), Notebook `05`.
* **Impacto verificado:** Bajo `\$15,000` de presupuesto y `400` cupos operativos, MILP alcanza **`\$44,487.13`** netos con un **`ROI del 338.29%`**; el Tornado OAT identifica objetivamente que `CLV Horizon` (`\$59.2k` swing) y `Uplift Causal` (`\$48.2k` swing) dominan la varianza financiera del caso de negocio.

### 4.6 Del Estándar *Odysseus / SEI QAW* y Prácticas Senior de MLOps
* **Idea adoptada:** Desacoplar la ejecución de los notebooks interactivos mediante un **CLI idempotente**, un **contrato semántico YAML**, un microservicio **FastAPI + Pydantic V2**, empaquetado **multi-stage `Containerfile` (Podman/Docker)**, monitoreo continuo **PSI/KS** y superficies de consumo ejecutivo reproducibles (**Power BI Star Schema**, **Dashboard HTML autocontenido** y **Video MP4 programático**).
* **Brecha resuelta:** Eliminar la distancia entre "notebook de investigación" y "sistema auditable listo para producción" (*Metric Drift*, falta de contratos de entrada/salida y dependencia manual de ejecución).
* **Implementación:** [`cli.py`](../src/churn_decision/cli.py), [`api.py`](../src/churn_decision/api.py), [`config/semantic_contract.yaml`](../config/semantic_contract.yaml), [`Containerfile`](../Containerfile), [`dashboard.py`](../src/churn_decision/dashboard.py), [`video_generator.py`](../src/churn_decision/video_generator.py).
* **Impacto verificado:** Estabilidad verificada (`Max PSI = 0.0151`), inferencia de `19.8 ms / 1k` clientes, `18/18` pruebas unitarias en verde (`pytest`) y `0` alertas en `ruff`.

---

## 5. Conclusión: Valor Diferencial del Proyecto

Frente a implementaciones convencionales que se detienen en un clasificador con `ROC-AUC ~ 0.84`, **`churn-prescriptive-analytics`** demuestra cómo integrar **economía de decisiones (Vaughan)**, **rigor estadístico y causal (BH-FDR, Weibull, AIPW, Placebo)**, **incertidumbre certificada (Mondrian Conformal)**, **optimización exacta (MILP)** e **ingeniería MLOps Cloud-Native (uv, FastAPI, Podman, BI)** en un único sistema cohesivo, auditable y directamente conectado al P&L de la organización.
