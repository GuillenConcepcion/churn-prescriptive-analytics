# Guion Narrativo y Storyboard — Video Ejecutivo (Churn Prescriptive Analytics)

**Autor:** Guillén Concepción — *Senior Data Scientist & MLOps Engineer*  
**Artefacto de Video:** [`reports/video/churn_prescriptive_executive_showcase.mp4`](../reports/video/churn_prescriptive_executive_showcase.mp4)  
**Generador Reproducible:** [`src/churn_decision/video_generator.py`](../src/churn_decision/video_generator.py)  
**Formato Técnico:** `1280×720 HD (16:9)` · `24 fps` · Codec `H.264 (libx264)` · Duración total `~64 segundos` (8 escenas con transiciones *crossfade* y barra de progreso animada).

---

## 1. Estructura Narrativa (Storytelling CoNVO en 3 Actos)

| Escena | Tiempo | Acto / Capa | Visual Integrado | Mensaje Clave (KPI) |
| :---: | :---: | :--- | :--- | :--- |
| **01** | `0:00 – 0:08` | Portada & Tesis Ejecutiva | `00_project_banner.png` + Tarjetas KPI | `$45,691` beneficio neto · `+107%` uplift vs Naive · `ROI 294.9%` |
| **02** | `0:08 – 0:16` | Acto I: *Business Objectives* | `04_cohort_contract_risk_and_mrr_heatmap.png` | `26.54%` churn concentra `30.50%` del MRR (`$139.1k/mes`); cola crítica `60.37%` |
| **03** | `0:16 – 0:24` | Capa 1: Estadística Inferencial | `03_inferential_effect_sizes_and_spearman.png` | Drivers validados con BH-FDR (`d = 0.97` precio/servicio); A/B Test `1,814/brazo` |
| **04** | `0:24 – 0:32` | Capa 2: Predictiva Calibrada | `06_test_roc_pr_calibration_cm.png` | `ROC-AUC = 0.8500`, `ECE = 0.0180`, `19.8 ms / 1k` filas sin *data leakage* |
| **05** | `0:32 – 0:41` | Acto II: Motor Prescriptivo | `08_prescriptive_policies_and_budget_frontier.png` | `$45,691` vs `$22,068` gastando `33.7%` menos; `30.45%` en `NO_ACTION` |
| **06** | `0:41 – 0:49` | Mejoras Senior: Causal & Weibull | `13_survival_mondrian_comparison.png` | Weibull `k = 0.64` (`+27.2%` CLV `0-6m`), Mondrian `~90%`, AIPW + Placebo OK |
| **07** | `0:49 – 0:57` | MILP Exacto & Gobernanza BI | `12_sensitivity_tornado_and_milp.png` | MILP `ROI 338.3%` (`$44,487`), Tornado OAT, `Max PSI = 0.0151` |
| **08** | `0:57 – 1:05` | Acto III: MLOps & Cierre | `11_architecture_impact_roadmap.png` | CLI idempotente, FastAPI + Pydantic V2, Containerfile (Podman/Docker) |

---

## 2. Guion de Locución (*Voice-Over* Recomendado)

> **Escena 01 (0:00 – 0:08):**  
> *"La mayoría de los proyectos de churn fracasan al quedarse en la predicción. En este sistema de Decision Science traducimos el marco de Daniel Vaughan y el estándar Odysseus en un motor prescriptivo reproducible que duplica el beneficio neto de retención."*

> **Escena 02 (0:08 – 0:16):**  
> *"Partimos del negocio hacia atrás. Aunque la tasa de abandono es del 26.5%, estos clientes concentran más del 30% del MRR mensual —139 mil dólares— con un microsegmento crítico de fibra mes a mes que supera el 60% de churn. Nuestro objetivo no es bajar el churn a ciegas, sino maximizar el beneficio neto esperado."*

> **Escena 03 (0:16 – 0:24):**  
> *"En la capa inferencial validamos los drivers estructurales con pruebas paramétricas, no paramétricas y corrección Benjamini-Hochberg. El precio por servicio y la falta de soporte en fibra dominan el riesgo, y calculamos un tamaño muestral de 1,814 clientes por brazo para validación A/B."*

> **Escena 04 (0:24 – 0:32):**  
> *"Sobre un split estricto sin fuga de datos, nuestro modelo calibrado con Platt Scaling alcanza un ROC-AUC de 0.85, un error de calibración ECE de apenas 0.018 y una latencia inferior a 20 milisegundos por cada mil clientes."*

> **Escena 05 (0:32 – 0:41):**  
> *"Al pasar a la capa prescriptiva, evaluamos seis palancas físicas y conductuales, incluyendo explícitamente NO_ACTION cuando intervenir destruye margen. El resultado: 45,691 dólares netos frente a 22,068 del enfoque puramente predictivo —más del doble de valor gastando 33.7% menos."*

> **Escena 06 (0:41 – 0:49):**  
> *"Elevamos el rigor técnico modelando supervivencia con Weibull MLE, garantizando cobertura condicional del 90% por cohorte mediante Mondrian Conformal, y estimando efectos causales Doubly Robust validados con test placebo."*

> **Escena 07 (0:49 – 0:57):**  
> *"La optimización exacta MILP bajo restricciones de presupuesto y capacidad alcanza un ROI del 338%, mientras el análisis Tornado OAT y el monitor PSI aseguran gobernanza financiera y de drift en Power BI y en nuestro dashboard HTML autocontenido."*

> **Escena 08 (0:57 – 1:05):**  
> *"Todo el sistema está empaquetado para producción con uv, CLI idempotente, API REST en FastAPI y Containerfile para Podman y Docker. Soy Guillén Concepción — el código, notebooks y artefactos están disponibles en GitHub."*

---

## 3. Regeneración del Video

```powershell
uv run python -m churn_decision.video_generator
```
