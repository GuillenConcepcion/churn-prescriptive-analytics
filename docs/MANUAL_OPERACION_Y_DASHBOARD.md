# Manual de Operación, Despliegue MLOps, Dashboard y Video

**Autor:** Guillén Concepción — *Senior Data Scientist & MLOps Engineer*  
**Proyecto:** `churn-prescriptive-analytics` (Marco Vaughan Cap. 3 y 4 + Estándar Odysseus)

---

## 1. Arquitectura de Entrega y Artefactos

Este repositorio ofrece cuatro superficies de consumo complementarias sobre la misma fuente de verdad (`src/churn_decision/` y `config/semantic_contract.yaml`):

| Superficie | Artefacto / Entrypoint | Audiencia | Caso de Uso |
| :--- | :--- | :--- | :--- |
| **Dashboard HTML Autocontenido** | [`reports/dashboard/churn_prescriptive_dashboard.html`](../reports/dashboard/churn_prescriptive_dashboard.html) | Dirección, Negocio, Stakeholders | Exploración interactiva offline/sin servidor con filtros cruzados, simulador de presupuesto y contrafactuales |
| **Power BI Desktop** | [`data/powerbi/`](../data/powerbi/) + [`powerbi/dax_measures.dax`](../powerbi/dax_measures.dax) | Equipos de BI Corporativo | Integración en modelo Star Schema de 8 tablas y storytelling CoNVO de 4 páginas |
| **Video Ejecutivo MP4** | [`reports/video/churn_prescriptive_executive_showcase.mp4`](../reports/video/churn_prescriptive_executive_showcase.mp4) | Comités Ejecutivos, LinkedIn/GitHub | Presentación de ~65s en 3 Actos con métricas reales y figuras editoriales |
| **Servicio REST & CLI** | [`src/churn_decision/api.py`](../src/churn_decision/api.py) · [`src/churn_decision/cli.py`](../src/churn_decision/cli.py) | Ingeniería, CRM, MLOps | Scoring en tiempo real (`/v1/recommend`) y ejecución batch reproducible vía Podman/Docker |

---

## 2. Dashboard HTML Autocontenido (Sin Servidor)

### 2.1 Cómo abrirlo
Haz doble clic sobre [`reports/dashboard/churn_prescriptive_dashboard.html`](../reports/dashboard/churn_prescriptive_dashboard.html) o ábrelo en cualquier navegador moderno (Chrome, Edge, Firefox). No requiere conexión a internet ni servidor local: los 8 datasets del Star Schema están serializados de forma compacta dentro del propio HTML.

### 2.2 Capacidades Interactivas (4 Pestañas)
1. **Executive Command (Acto I):**
   - Tarjetas KPI reactivas a los filtros globales (*Contrato*, *Internet*, *Cohorte*, *Nivel Conformal*).
   - Comparativa de políticas de retención (*Status Quo*, *Predictive-Only Top 30%*, *Nudge Uniforme*, *Vaughan Prescriptiva* y *Prescriptiva ≤ \$15k*).
   - **Simulador de Frontera Presupuestaria:** deslizador en tiempo real (\$1,000 – \$20,000) que prioriza clientes por ROI marginal decreciente sobre la cohorte filtrada.
   - Tabla de Top 15 clientes prioritarios por beneficio neto esperado con etiqueta de triaje conforme HITL.
2. **Risk Intelligence & Colas:**
   - Mapa de calor `tenure_cohort × Contract` con tasa de churn observada y MRR mensual en riesgo.
   - Gráfico de dispersión SVG interactivo `P(Churn) vs. CLV Base` con *tooltips* por cliente.
   - Desglose de riesgo por método de pago y fricción de fibra óptica sin soporte técnico.
3. **Motor Prescriptivo & Sensibilidad:**
   - Distribución del mix de palancas óptimas (resaltando el % en `NO_ACTION`).
   - **Explorador Contrafactual:** simula forzar una única palanca sobre el segmento filtrado y cuantifica el valor perdido respecto a la personalización óptima.
   - Matriz de sensibilidad causal (`Margen Bruto × Multiplicador de Uplift`).
4. **Gobernanza MLOps & Drift:**
   - Tabla comparativa de modelos en validación (`ROC-AUC`, `PR-AUC`, `Brier`, `ECE`, latencia `ms/1k`).
   - Monitor de estabilidad `PSI` y `Kolmogorov-Smirnov` con semáforo Odysseus (`< 0.10` Estable).
   - Distribución de triaje conforme (`Confident Retain`, `Uncertain / Review`, `Confident Churn`) por tipo de contrato.

### 2.3 Regeneración del Dashboard
```powershell
uv run python -m churn_decision.dashboard
```

---

## 3. Generación del Video Ejecutivo MP4

El video de showcase se construye de forma 100% determinista a partir de las figuras editoriales en `reports/figures/` usando `Pillow`, `NumPy` e `imageio-ffmpeg` (`libx264`, 1280×720 HD, 24 fps).

```powershell
uv run python -m churn_decision.video_generator
```

Consulta el guion completo de locución (*voice-over*) y storyboard escena por escena en [`docs/GUION_VIDEO_EJECUTIVO.md`](GUION_VIDEO_EJECUTIVO.md).

---

## 4. Operación CLI, Servicio FastAPI y Contenedor (Podman / Docker)

### 4.1 Pipeline Batch Idempotente (CLI)
Ejecuta el flujo completo *zero-leakage* (descarga, limpieza, split 60/20/20, entrenamiento + calibración, Conformal, PSI/KS, optimización prescriptiva + MILP y exportación Power BI):

```powershell
uv run python -m churn_decision.cli --budget 15000 --ops-cap 450 --n-iter 8
```

### 4.2 API REST de Decisión en Tiempo Real (FastAPI + Pydantic V2)
```powershell
uv run uvicorn churn_decision.api:app --host 0.0.0.0 --port 8000
```

* **Healthcheck:** `GET http://127.0.0.1:8000/health`
* **Documentación OpenAPI / Swagger:** `http://127.0.0.1:8000/docs`
* **Endpoint de recomendación prescriptiva:** `POST http://127.0.0.1:8000/v1/recommend`

Ejemplo de petición en PowerShell:
```powershell
$body = @{
  customerID = "DEMO-001"
  tenure = 3
  InternetService = "Fiber optic"
  Contract = "Month-to-month"
  PaymentMethod = "Electronic check"
  MonthlyCharges = 95.5
  TotalCharges = 286.5
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/v1/recommend" -ContentType "application/json" -Body $body
```

### 4.3 Empaquetado Multi-Stage con Podman / Docker
```powershell
# Construcción de imagen reproducible
podman build -f Containerfile -t churn-prescriptive-api:1.0.0 .

# Ejecución del servicio con healthcheck integrado
podman run --rm -p 8000:8000 churn-prescriptive-api:1.0.0
```

---

## 5. Calidad, Pruebas y Gobernanza

Antes de cada *release* o despliegue, validar la suite completa de pruebas y el linter:

```powershell
uv run pytest -v
uv run ruff check src tests
```
