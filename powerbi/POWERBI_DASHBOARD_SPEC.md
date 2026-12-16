# Especificación de Dashboard Ejecutivo & Operativo en Power BI

**Arquitecto:** Guillén Concepción — *Senior Data Scientist & MLOps Engineer*  
**Fuente de Datos:** Tablas Star-Schema exportadas automáticamente en [`data/powerbi/`](../data/powerbi/)  
**Medidas DAX:** [`powerbi/dax_measures.dax`](dax_measures.dax)

---

## 1. Modelo Dimensional (*Star Schema*)

```mermaid
erDiagram
    dim_customer ||--|| fact_customer_prescriptive : "customerID (1:1)"
    dim_customer ||--o{ fact_lever_counterfactuals : "customerID (1:N)"
    dim_lever ||--o{ fact_customer_prescriptive : "lever_id -> optimal_lever_id (1:N)"
    dim_lever ||--o{ fact_lever_counterfactuals : "lever_id (1:N)"
```

### Relaciones recomendadas en Power BI Desktop (`Vista Modelo`)
1. `dim_customer[customerID]` (1) $\rightarrow$ `fact_customer_prescriptive[customerID]` (1 o \* — dirección de filtro único `dim_customer -> fact`).
2. `dim_customer[customerID]` (1) $\rightarrow$ `fact_lever_counterfactuals[customerID]` (\*).
3. `dim_lever[lever_id]` (1) $\rightarrow$ `fact_customer_prescriptive[optimal_lever_id]` (\*).
4. `dim_lever[lever_id]` (1) $\rightarrow$ `fact_lever_counterfactuals[lever_id]` (\*).
5. Tablas desconectadas de monitoreo y simulación (para tarjetas/matrices ejecutivas):
   * `fact_policy_comparison`
   * `fact_sensitivity_matrix`
   * `fact_model_benchmark`
   * `fact_drift_psi`

---

## 2. Arquitectura de 4 Páginas del Dashboard (Storytelling CoNVO en 3 Actos)

### Página 1: **Executive Command — Business Objectives & Acto I (Coste del Status Quo)**
* **Tarjetas KPI superiores:** `[Total Customers]`, `[Observed Churn Rate]`, `[MRR at Risk ($)]`, `[Prescriptive Net Profit ($)]`, `[Decision Uplift vs Predictive-Only ($)]`.
* **Visual 1 (Barras agrupadas):** Comparación de Políticas desde `fact_policy_comparison` (`incremental_net_profit` vs `total_cost` + tooltip `roi_pct`).
* **Visual 2 (Waterfall / Puente):** De `Naive Top30 Net Profit ($)` a `Prescriptive Net Profit ($)` resaltando cuánto margen se recupera evitando descuentos innecesarios.
* **Segmentadores:** `dim_customer[Contract]`, `dim_customer[InternetService]`, `dim_customer[tenure_cohort]`.

### Página 2: **Risk Intelligence & Microsegment Tails (Descriptiva + Inferencial)**
* **Visual 1 (Matriz / Mapa de Calor):** `tenure_cohort` (filas) × `Contract` (columnas) con valores `[Observed Churn Rate]` y `[MRR at Risk ($)]` (formato condicional rojo–azul).
* **Visual 2 (Gráfico de Dispersión — Colas de Riesgo):** Eje X = `p_churn_base`, Eje Y = `clv_base`, Tamaño = `monthly_charges`, Leyenda = `dim_customer[risk_segment_label]`. Identifica visualmente el cuadrante "Alto Riesgo × Alto CLV".
* **Visual 3 (Barras horizontales):** Churn Rate por `PaymentMethod` y `is_fiber_no_support`.

### Página 3: **Prescriptive Lever Engine & Sensitivity Simulator (Cap. 4)**
* **Visual 1 (Donut / Treemap):** Mix de palancas óptimas (`dim_lever[lever_category]` → `dim_lever[lever_name]`) mostrando el porcentaje asignado a `NO_ACTION`.
* **Visual 2 (Tabla Interactiva de Exploración Contrafactual):** Usa `dim_lever[lever_name]` como slicer conectado a `fact_lever_counterfactuals` para simular qué ocurriría con `[Selected Lever Net Gain ($)]` y `[Selected Lever ROI (%)]` si se forzara una sola palanca en el segmento filtrado.
* **Visual 3 (Matriz de Sensibilidad Causal):** Desde `fact_sensitivity_matrix` (`gross_margin_rate` vs `uplift_multiplier` con `net_profit` y `roi_pct`).

### Página 4: **MLOps Governance, Conformal Uncertainty & Drift (Criterio Odysseus)**
* **Visual 1 (Tabla de Benchmarking):** `fact_model_benchmark` (`roc_auc`, `pr_auc`, `brier_score`, `ece`, `inference_ms_per_1k`).
* **Visual 2 (Barras apiladas):** Distribución de `fact_customer_prescriptive[conformal_tier]` (`Confident Retain`, `Confident Churn`, `Uncertain / Review`) por segmento contractual.
* **Visual 3 (Monitor PSI de Drift):** `fact_drift_psi` con líneas de referencia constantes en `0.10` (amarillo) y `0.25` (rojo) y tarjeta `[Drift Governance Status]`.

---

## 3. Cómo Cargar en Power BI Desktop en 3 Minutos
1. Ejecuta el Notebook 04 (o `export_powerbi_star_schema`) para generar los CSV actualizados en `data/powerbi/`.
2. En Power BI Desktop: **Obtener datos → Texto/CSV** (o **Carpeta** apuntando a `data/powerbi/`).
3. Carga las 8 tablas, verifica las 4 relaciones del esquema estrella y crea una tabla de medidas (`Medidas_Odysseus`) pegando las expresiones de [`powerbi/dax_measures.dax`](dax_measures.dax).
