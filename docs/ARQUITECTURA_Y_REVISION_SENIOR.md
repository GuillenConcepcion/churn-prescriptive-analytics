# Revisión Técnica Senior, Sinergias del Ecosistema y Arquitectura C4 / Secuencia

**Proyecto Auditado:** `churn-prescriptive-analytics` (Customer Churn & Profitable Retention Decision Science)  
**Lead Architect:** Guillén Concepción — *Senior Data Scientist & MLOps Engineer*  
**Estándares de Evaluación:** *Odysseus Software Architecture Playbook (SEI 4th Ed. / ADD 3.0 / QAW)* + *Analytical Skills for AI and Data Science* (Daniel Vaughan).

---

## 1. Auditoría Técnica a Nivel Senior (Estado Actual vs. Enterprise Target)

### 1.1 Fortalezas Verificadas en el Código Actual
1. **Rigor Estadístico y Cero Fuga de Datos (*Zero-Leakage*):** Partición estratificada 60/20/20 en [`data.py`](../src/churn_decision/data.py) antes de cualquier ajuste; transformaciones encapsuladas en `sklearn.pipeline.Pipeline` ([`modeling.py`](../src/churn_decision/modeling.py)); control de multiplicidad **Benjamini-Hochberg FDR** y auditoría multivariante (**VIF, Mardia, Bartlett, KMO, Mahalanobis**) en [`odysseus.py`](../src/churn_decision/odysseus.py).
2. **Excelente Calibración e Incertidumbre Cuantificada:** `LogisticRegression` $L_2$ con *feature engineering* de dominio y calibración Platt logra `Test ROC-AUC = 0.8500`, `Brier = 0.1334`, `ECE = 0.0180` y cobertura **Split Conformal** de `91.06%` ($\alpha = 0.10$), con latencia de `19.8 ms / 1k clientes`.
3. **Puente Real hacia Valor de Negocio (P&L):** [`prescriptive.py`](../src/churn_decision/prescriptive.py) demuestra cuantitativamente que la personalización de palancas (incluyendo `NO_ACTION` en el `30.45%`) duplica el beneficio neto (`$45,690.83` vs `$22,067.66`) gastando `33.7%` menos que el enfoque *Predictive-Only*.
4. **Capa Semántica BI y Calidad de Ingeniería:** Esquema estrella exportable a Power BI ([`powerbi_export.py`](../src/churn_decision/powerbi_export.py)), medidas DAX ([`dax_measures.dax`](../powerbi/dax_measures.dax)), `11/11` pruebas unitarias aprobadas y `0` errores en `ruff`.

### 1.2 Seis Brechas Críticas Detectadas y Mejoras Priorizadas

| # | Brecha Detectada en el Código Actual | Evidencia Concreta | Mejora Propuesta (Nivel Staff/Principal) | Prioridad `(Negocio, Técnica)` | Impacto Estimado |
| :-: | :--- | :--- | :--- | :---: | :--- |
| **1** | **Efectos causales parametrizados, no estimados empíricamente** | `prescriptive.py` usa `relative_risk_reduction_base` y modificadores heurísticos (`1.15x`, `1.20x`). | Incorporar **Estimación CATE / Uplift** (Doubly Robust **AIPW**, Causal Forest / **EconML** o **DML-IV**) alimentada por logs de campañas o A/B/n tests, con *Placebo Tests*. | **(A, A)** | Elimina sesgo de supuestos causales y evita asignar incentivos a *Sure Things* o *Sleeping Dogs*. |
| **2** | **Supuesto de riesgo constante en CLV** | `compute_clv_from_churn_prob` usa supervivencia exponencial $(1-p_i)^{t/12}$, ignorando la mortalidad temprana (`0-6m`). | Reemplazar por **Análisis de Supervivencia (Kaplan-Meier + Weibull AFT / Cox PH)** con `lifelines` para integrar $S_i(t \mid X_i)$ mes a mes controlando censura a la derecha. | **(A, M)** | Mejora la precisión del CLV en clientes nuevos (`0-6m`), donde se concentra el mayor error de valoración. |
| **3** | **Sesgo residual de calibración en slices críticos** | Notebook 02 detectó subestimación en `tenure_cohort = 0-6m` (`-3.93 pp`) y `SeniorCitizen = 1` (`-2.36 pp`). | Implementar **Recalibración Jerárquica / Mondrian Conformal Prediction** (calibración condicional por grupo) para garantizar cobertura $\ge 90\%$ dentro de cada segmento crítico. | **(A, M)** | Protege la equidad algorítmica y evita sub-intervenir clientes nuevos de alto riesgo. |
| **4** | **Optimización Greedy ante una sola restricción** | `compare_retention_policies` rankea por ROI para una única cota `budget_limit`. | Escalar a **Programación Lineal Entera Mixta (MILP con `scipy.optimize.milp` / OR-Tools)** soportando restricciones simultáneas: presupuesto, capacidad de call-center, cupo de descuentos y techo de churn. | **(M, M)** | Habilita operación realista con restricciones de canales CRM y metas comerciales múltiples. |
| **5** | **Orquestación acoplada a Notebooks (sin CLI/API/Contenedor)** | Los artefactos `data/processed/` y `data/powerbi/` se generan ejecutando los 4 notebooks. | Añadir un entrypoint idempotente (`src/churn_decision/cli.py`), **contratos Pydantic V2 / Pandera**, tracking en **MLflow**, microservicio **FastAPI** y `Containerfile` (**Podman/Docker**) + CI/CD. | **(A, B)** | Reduce el *Time-to-Production* y permite reentrenamiento continuo automatizado (CT) ante `PSI >= 0.25`. |
| **6** | **Sin capa de contrato semántico gobernado para GenAI/BI** | Las métricas viven repartidas entre Python, DAX y Markdown. | Centralizar definiciones *North Star* y *Guardrails* en un contrato YAML neutral (**Apache Ossie / OSI**) consumido tanto por Power BI como por agentes analíticos. | **(M, B)** | Erradica *Metric Drift* entre Finanzas, Marketing y Data Science. |

---

## 2. Exploración de Proyectos Similares y Sinergias de Valor

### 2.1 Sinergias Directas dentro del Ecosistema `Proyecto Odysseus`
El análisis de los proyectos hermanos dentro del ecosistema *Proyecto Odysseus* revela componentes ya probados que elevan inmediatamente este proyecto:

| Proyecto Hermano / Referencia | Capacidad Clave Aportada | Cómo Agrega Valor a `churn-prescriptive-analytics` |
| :--- | :--- | :--- |
| **`telco_churn_intelligence`** *(Odysseus)* | Supervivencia (**Kaplan-Meier + Weibull AFT**), horizontes 30/60/90d, **FastAPI + Streamlit**. | Sustituye la tasa constante $(1-p)^{t/12}$ por curvas reales $S(t \mid X)$ y añade serving online de baja latencia. |
| **`telco-causal-pricing-odysseus`** *(Odysseus)* | **DML-IV** con `GroupKFold`, optimización no lineal **SLSQP**, bandas bayesianas `[P05, P95]` con **PyMC**, **HITL** y **Feast + Redis**. | Permite estimar elasticidad precio-churn sin endogeneidad y añade *guardrails* formales de techo de churn y escalamiento humano. |
| **`causal-inference-counterfactuals-odysseus`** *(Odysseus)* | Estimadores **IPW / AIPW (Doubly Robust)**, **CATE 2×2** y **Tests Placebo**. | Valida causalmente el efecto heterogéneo de cada palanca del Cap. 4 antes de escalar presupuesto. |
| **Stack Open-Source Industrial** *(EconML / CausalML / OR-Tools / MLflow / Evidently)* | Uplift Meta-Learners (*T/X-Learner, Causal Forest*), solver **MILP**, Model Registry y reportes de drift automatizados. | Posiciona el portafolio en el estándar productivo de equipos de *Decision Science* en Telco, Banca y SaaS. |

---

## 3. Escenarios de Atributos de Calidad (SEI QAW — 6 Partes)

| Atributo SEI | Escenario QAW `<Fuente, Estímulo, Artefacto, Entorno, Respuesta, Medida>` | Táctica Aplicada |
| :--- | :--- | :--- |
| **Safety (Seguridad Funcional ML)** | `<Datos Producción, Cambio de distribución en facturas/contratos, Monitor PSI, Operación continua, Bloquear actualización automática y disparar CT, PSI >= 0.25 detectado en < 5 min>` | *Condition Monitoring* (PSI/KS) + Triaje Conformal (`Uncertain / Review`). |
| **Performance (Desempeño)** | `<CRM / Batch Scoring, Solicitud de scoring de 1,000 clientes, Pipeline Calibrado, Runtime CPU estándar, Retornar probabilidad calibrada + palanca óptima, Latencia p95 < 50 ms (actual: 19.8 ms)>` | *Reduce Computational Overhead* (`LogisticRegression` $L_2$ vectorizada). |
| **Modifiability (Modificabilidad)** | `<Product Manager, Añadir nueva palanca comercial en Cap. 4, prescriptive.py, Tiempo de desarrollo, Agregar instancia en LEVER_CATALOG sin tocar ML ni Power BI, Cambio aislado en 1 módulo + 1 test>` | *Defer Binding* + *Increase Semantic Cohesion* (desacoplamiento ML vs. Prescripción). |
| **Testability (Testabilidad)** | `<Ingeniero MLOps, Commit en rama principal, Suite pytest + ruff, Pipeline CI, Validar integridad de datos, calibración, cobertura conforme y exportación BI, 100% tests en verde en < 10 s>` | *Executable Assertions* + *Zero-Leakage Pipelines*. |

---

## 4. Visualizaciones Arquitectónicas y su Impacto Estratégico

Cada vista arquitectónica responde a un *stakeholder* distinto y genera un impacto medible:

| Visualización Arquitectónica | Audiencia Principal | Pregunta de Negocio / Ingeniería que Responde | Impacto Directo |
| :--- | :--- | :--- | :--- |
| **C4 Nivel 1 (Contexto)** | C-Level, Finanzas, Producto | ¿Cómo se integra el motor de retención con CRM, Power BI y los usuarios finales? | Alineación de *stakeholders* y claridad de frontera de responsabilidad (*CoNVO*). |
| **C4 Nivel 2 (Contenedores)** | Tech Leads, MLOps, Data Eng. | ¿Dónde corren el entrenamiento, la optimización, los artefactos y el consumo BI? | Permite planificar despliegue Cloud-Native (Podman/Docker, FastAPI, MLflow) sin cuellos de botella. |
| **C4 Nivel 3 (Componentes)** | Data Scientists, QA | ¿Qué módulo es dueño de cada responsabilidad y dónde existe acoplamiento? | Reduce deuda técnica y garantiza *Zero-Leakage* y alta modificabilidad. |
| **Diagrama de Secuencia (Batch + Online/Drift)** | Arquitectos, SRE, Operaciones | ¿En qué orden exacto ocurren la calibración, el triaje conforme, la asignación de palanca y el disparo de reentrenamiento por PSI? | Previene condiciones de carrera, fugas temporales y fallos silenciosos en producción. |
| **Matriz Impacto vs. Esfuerzo & Madurez SEI** | Dirección de Analítica | ¿En qué orden invertir el próximo sprint de ingeniería para maximizar ROI? | Priorización objetiva del roadmap (Supervivencia + Causalidad CATE + CLI/FastAPI). |

![Matriz de Madurez Arquitectónica y Roadmap](../reports/figures/11_architecture_impact_roadmap.png)

---

## 5. Diagramas C4 (Contexto, Contenedores y Componentes)

### 5.1 C4 Nivel 1 — Diagrama de Contexto del Sistema

```mermaid
flowchart LR
    CLevel["Stakeholders C-Level y Finanzas\n(Aprueban presupuesto y metas CLV/ROI)"]
    CRMTeam["Equipo CRM y Retencion\n(Ejecuta campanas y A/B tests)"]
    MLOpsEng["Senior Data Scientist / MLOps\n(Entrena, audita drift y gobierna modelos)"]

    subgraph SYS ["Sistema: Churn Prescriptive Decision Intelligence"]
        Core["Motor Analitico, ML Calibrado\ny Optimizacion Prescriptiva\n(Python / uv / Odysseus)"]
    end

    Source["Fuente de Datos Telco\n(IBM Public CSV / CRM-OLTP)"]
    PowerBI["Power BI Service / Desktop\n(Cockpit Ejecutivo 4 Paginas + DAX)"]
    CRMSystem["Plataforma CRM / Campaign Engine\n(Envio de bundles, Auto-Pay, Loss-Frame)"]

    Source -->|"Ingesta reproducible"| Core
    MLOpsEng -->|"Entrena, valida y monitorea PSI"| Core
    Core -->|"Exporta Star Schema (8 CSVs)"| PowerBI
    Core -->|"Asigna palanca optima + Tier Conformal"| CRMSystem
    PowerBI -->|"Storytelling 3 Actos y Sensibilidad"| CLevel
    PowerBI -->|"Segmentos de riesgo y ROI por palanca"| CRMTeam
    CRMTeam -->|"Configura campanas y control A/B"| CRMSystem
    CRMSystem -.->|"Resultados reales de retencion (Feedback causal)"| Source
```

### 5.2 C4 Nivel 2 — Diagrama de Contenedores (Actual + Evolución Target MLOps)

```mermaid
flowchart TD
    subgraph DATA_LAYER ["Capa de Datos y Almacenamiento"]
        Raw["Data Raw Store\n(data/raw/telco_customer_churn.csv)"]
        Proc["Processed & Model Artifacts\n(Splits 60/20/20 + joblib + metrics)"]
        PBIStore["Power BI Star Schema Store\n(data/powerbi/*.csv — 8 tablas)"]
    end

    subgraph COMPUTE_LAYER ["Capa de Computo Analitico (uv / Python 3.14)"]
        CorePkg["Paquete Modular Python\n(src/churn_decision/)"]
        Notebooks["Notebooks Ejecutables 01-04\n(EDA, ML, Prescriptivo, Odysseus)"]
        TestSuite["Calidad y Verificacion\n(pytest 11 tests + ruff)"]
    end

    subgraph BI_LAYER ["Capa de Consumo Ejecutivo"]
        PBI["Power BI Desktop / Service\n(Star Schema + dax_measures.dax)"]
    end

    subgraph TARGET_OPS ["Evolucion Target Enterprise (Roadmap Fase 2)"]
        FastAPI["FastAPI Scoring & Decision API\n(Contenedor Podman/Docker)"]
        MLflow["MLflow Tracking & Registry\n(Versionado de modelos y artefactos)"]
        Monitor["Monitor PSI / KS & HITL Queue\n(Disparo Continuous Training)"]
    end

    Raw --> CorePkg
    CorePkg --> Proc
    CorePkg --> PBIStore
    Notebooks --> CorePkg
    TestSuite --> CorePkg
    PBIStore --> PBI

    Proc -.->|"Target: carga modelo calibrado"| FastAPI
    CorePkg -.->|"Target: log metricas/params"| MLflow
    FastAPI -.->|"Target: logs de inferencia"| Monitor
    Monitor -.->|"Target: PSI >= 0.25 -> retrain"| CorePkg
```

### 5.3 C4 Nivel 3 — Diagrama de Componentes (`src/churn_decision/`)

```mermaid
flowchart TD
    Config["config.py\n(Paths, RANDOM_STATE,\nBusinessEconomics)"]
    Data["data.py\n(download, audit_data_quality,\nclean_telco_data, split_data)"]
    Features["features.py\n(HypothesisFeatureBuilder,\nbuild_hypothesis_features)"]
    Stats["statistics.py\n(Wilson CI, Welch t, MW-U,\nChi2, Cramer V, BH-FDR, Power)"]
    Modeling["modeling.py\n(8 familias CV, RandomizedSearch,\nPlatt/Isotonic, Bootstrap, Slices)"]
    Prescriptive["prescriptive.py\n(LEVER_CATALOG, CLV 24m,\nevaluate_all_levers, ROI Frontier)"]
    Odysseus["odysseus.py\n(VIF, Mardia, Bartlett, KMO,\nMahalanobis, Split Conformal, PSI/KS)"]
    PBIExport["powerbi_export.py\n(export_powerbi_star_schema)"]
    Viz["visualization.py\n(Editorial Matplotlib/Seaborn plots)"]

    Data --> Config
    Modeling --> Config
    Modeling --> Features
    Modeling --> Stats
    Prescriptive --> Config
    PBIExport --> Config
    PBIExport --> Features
    PBIExport --> Prescriptive
    Viz --> Config
```

---

## 6. Diagramas de Secuencia

### 6.1 Secuencia End-to-End: Entrenamiento, Calibración, Prescripción y Refresh Power BI

```mermaid
sequenceDiagram
    autonumber
    actor DS as Data Scientist
    participant Data as data.py
    participant Stats as statistics.py & odysseus.py
    participant ML as modeling.py
    participant Presc as prescriptive.py
    participant PBI as powerbi_export.py & Power BI

    DS->>Data: download_telco_dataset() + clean_telco_data()
    Data-->>DS: Dataset limpio (7,043 filas) + Splits estratificados 60/20/20
    DS->>Stats: Pruebas inferenciales (FDR) + Auditoria Multivariante (VIF/Mardia/KMO)
    Stats-->>DS: Drivers validados + diagnostico de colinealidad
    DS->>ML: benchmark_cv_models(Train) + tune_top_models(Train)
    ML->>ML: calibrate_and_select(Train -> Val) [Platt Sigmoid]
    ML-->>DS: Modelo calibrado (ECE=0.0180) + Test Bootstrap CI (ROC-AUC=0.8500)
    DS->>Stats: split_conformal_classification(Val -> Test, alpha=0.10)
    Stats-->>DS: Cobertura 91.06% + Tiers Conformes (Retain / Churn / Uncertain)
    DS->>Presc: evaluate_all_levers(Test, p_cal) + compare_retention_policies(B=$15k)
    Presc-->>DS: Palanca optima por cliente (Net Profit=$45.7k, ROI=294.9%)
    DS->>Stats: compute_psi_and_ks_drift(Train vs Test)
    Stats-->>DS: PSI <= 0.0151 (Stable)
    DS->>PBI: export_powerbi_star_schema() -> data/powerbi/*.csv
    PBI-->>DS: 8 tablas Star Schema + DAX listas en Power BI Desktop
```

### 6.2 Secuencia Operativa Target: Inferencia Online, Triaje Conformal (HITL) y Reentrenamiento por Drift

```mermaid
sequenceDiagram
    autonumber
    participant CRM as CRM / Event Bus
    participant API as FastAPI Decision Service
    participant Model as Modelo Calibrado + Conformal
    participant Engine as Motor Prescriptivo (Cap. 4)
    participant HITL as Cola Revision Humana / A-B Test
    participant Drift as Monitor PSI (Odysseus Etapa 10)

    CRM->>API: POST /v1/recommend (perfil cliente X_i)
    API->>Model: predict_proba(X_i) + conformal_set(X_i)
    Model-->>API: p_cal, C(X_i) = {0} | {1} | {0,1}
    API->>Engine: evaluate_all_levers(X_i, p_cal) bajo presupuesto B
    Engine-->>API: a_i* (Bundle / Loss-Frame / Auto-Pay / NO_ACTION), ENG_i

    alt C(X_i) == "{0, 1}" (Zona Gris Conforme)
        API->>HITL: Priorizar nudge de bajo costo o revision analista
        HITL-->>CRM: Accion conservadora (evita descuento costoso)
    else C(X_i) singleton ("{0}" o "{1}")
        API-->>CRM: Ejecutar palanca optima a_i* (o NO_ACTION)
    end

    API->>Drift: Registrar features y p_cal en ventana movil
    Drift->>Drift: Calcular PSI cada ciclo
    alt PSI >= 0.25 (Drift Critico)
        Drift->>Model: Disparar Continuous Training + Alerta MLOps
    else PSI < 0.10 (Estable)
        Drift-->>API: Estado Healthy (sin reentrenamiento)
    end
```
