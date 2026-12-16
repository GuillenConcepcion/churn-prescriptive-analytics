# Interpretación Pedagógica, Business Analytics y Formulación Matemática-Estadística

**Proyecto:** Customer Churn & Profitable Retention Decision Science (Ecosistema Odysseus)  
**Autor:** Guillén Concepción — *Senior Data Scientist & MLOps Engineer*  
**Obra de Referencia:** Daniel Vaughan (2020), *Analytical Skills for AI and Data Science: Building Skills for an AI-Driven Enterprise* (O'Reilly Media).  
**Marco de Ingeniería & Gobernanza:** *Odysseus Data Analysis Lifecycle Playbook (10 Etapas)* & *Odysseus Multivariate Statistics Playbook*.

---

## Parte I. Business Objectives vs. Business Questions (Prevención del Error Tipo III)

Uno de los aportes más valiosos de Daniel Vaughan (Capítulos 2 y 3) y del **Scoping CoNVO** en Odysseus (Etapa 1) es distinguir con precisión quirúrgica entre **qué quiere lograr la empresa** (*Business Objective*) y **qué debemos preguntarle a los datos para lograrlo** (*Business Questions*).

> **¿Por qué es crítico este paso?**  
> En estadística e investigación operativa, el **Error Tipo III** consiste en dar una respuesta matemáticamente impecable a la pregunta de negocio equivocada. Un modelo con `ROC-AUC = 0.90` entrenado para *"bajar la tasa de churn"* fracasa financieramente si induce descuentos masivos sobre clientes de bajo margen o clientes que no requerían intervención.

### 1.1 Secuencia de los "Por qué" (*Sequence of Why Questions*)
* **Nivel 0 (Trampa común):** *"¿Cómo bajamos el churn?"* → Empieza por una acción vaga y oculta el costo de retener.
* **Nivel 1:** *"¿Por qué queremos bajar el churn?"* → Para proteger el ingreso recurrente mensual (**MRR**, actualmente `\$456,116.60`, con `\$139,130.85` = `30.50%` perdidos en abandonos).
* **Nivel 2:** *"¿Por qué retener en lugar de solo adquirir?"* → Porque el costo de adquisición ($CAC \approx \$320$) supera ampliamente el costo de palancas focalizadas.
* **Nivel 3 (Business Objective Real — North Star Metric):** **Maximizar el Beneficio Neto Esperado de Retención ($\Delta\text{CLV} - \text{Costo}$)** bajo restricciones operativas y presupuestarias.

### 1.2 Mapa Comparativo: Business Objectives vs. Business Questions

| Dimensión (Vaughan Cap. 3–4) | Business Objective (Meta Estratégica) | Business Question (Pregunta Analítica) | Hard / Soft KPI | Palanca Accionable Asociada |
| :--- | :--- | :--- | :--- | :--- |
| **Descriptiva (Pasado)** | Diagnosticar dónde se destruye valor recurrente. | ¿Qué cohortes y microsegmentos en las colas concentran el churn y el MRR perdido? | **Hard:** Churn % (`26.54%`), MRR en riesgo (`30.50%`). **Soft:** Fricción de pago/soporte. | Identificación de `Month-to-month × Fiber × Electronic check` (`60.37%` churn). |
| **Predictiva (Futuro)** | Cuantificar riesgo futuro e incertidumbre individual. | ¿Cuál es la probabilidad calibrada $\hat{P}(\text{Churn}=1 \mid X)$ y su conjunto conforme $C(X)$? | **Hard:** ROC-AUC (`0.8500`), PR-AUC (`0.6717`), Brier (`0.1334`), ECE (`0.0180`), Cobertura (`91.06%`). | *Feature engineering* causal + Calibración Platt + Split Conformal. |
| **Prescriptiva Física (Cap. 4)** | Reducir fricciones tecnológicas y elevar costo de cambio. | ¿En qué clientes sin protección o con pago manual el *bundle* técnico o Auto-Pay genera $\Delta\text{CLV} > \text{Costo}$? | **Hard:** $\Delta\text{CLV}$ neto, ROI %. | `PHYSICAL_BUNDLE_SECURITY_SUPPORT` y `PHYSICAL_TECH_AUTOPAY_MIGRATION`. |
| **Prescriptiva Humana — Restricciones** | Relajar restricción presupuestaria sin destruir margen. | ¿En qué clientes el descuento temporal (15%) o migración a contrato de 1 año es rentable? | **Hard:** Elasticidad precio-retención, margen neto. | `HUMAN_RESTRICTION_DISCOUNT_15` y `HUMAN_RESTRICTION_CONTRACT_LOCK`. |
| **Prescriptiva Humana — Preferencias** | Aprovechar aversión a la pérdida con costo casi nulo. | ¿Dónde un mensaje *Loss-Framed* supera en ROI neto a una concesión monetaria? | **Hard:** $\Delta\text{CLV}$ / `\$3.50`. **Soft:** Aversión a la pérdida. | `HUMAN_PREFERENCE_LOSS_FRAME` + filtro explícito `NO_ACTION`. |

---

## Parte II. Interpretación Pedagógica de los Puntos Críticos del Libro (Cap. 1–8)

A continuación se explica de forma didáctica cómo cada principio crítico del libro de Daniel Vaughan se materializó en evidencia empírica dentro de este proyecto:

### 1. *"Data and prediction cannot create sustainable value by themselves; value comes from decisions"* (Cap. 1 y 8)
* **Concepto del libro:** La IA actual es fundamentalmente tecnología de **predicción**. La predicción por sí sola es solo un insumo (*input*) para la toma de decisiones.
* **Evidencia en nuestro proyecto:** Cuando comparamos una política **Predictive-Only** (dar un descuento del 15% al Top 30% de riesgo predicho) frente a nuestra política **Prescriptiva Personalizada**, la primera gasta **`\$23,364.56`** y genera **`\$22,067.66`** netos (`ROI = 94.45%`), mientras que la segunda gasta **`\$15,495.28`** (**33.7% menos**) y genera **`\$45,690.83`** netos (**más del doble**, `ROI = 294.87%`). Un buen score predictivo usado sin lógica económica destruye valor.

### 2. *"Correlation is not causation; we need counterfactuals and heterogeneity"* (Cap. 2 y 4)
* **Concepto del libro:** Saber que los clientes con `TechSupport = Yes` desertan menos no prueba por sí solo causalidad (puede haber sesgo de selección). Además, el efecto de una palanca varía entre subpoblaciones (*heterogeneous treatment effects*).
* **Evidencia en nuestro proyecto:** Nuestra capa prescriptiva modela explícitamente efectos contrafactuales heterogéneos (por ejemplo, el *bundle* técnico tiene mayor impacto en usuarios de `Fiber optic` sin soporte, y el descuento en facturas `>= $75`), y **audita la incertidumbre epistémica** mediante la matriz de sensibilidad (`0.50x` a `1.25x` del efecto hipotetizado) antes de recomendar un **A/B test** con `1,814` clientes por brazo para validar causalmente en producción.

### 3. *"The sequence of why, tails/microsegments, and domain feature engineering"* (Cap. 3)
* **Concepto del libro:** Vaughan advierte que los modelos suelen enfocarse en el "cliente promedio" e ignorar las colas (*microsegments*), y afirma que **entender por qué se va el cliente para diseñar variables (*feature engineering*) importa más que perseguir algoritmos cada vez más complejos**.
* **Evidencia en nuestro proyecto:** Al crear variables derivadas de hipótesis económicas (`avg_charge_per_service`, `is_fiber_no_support`, `is_early_tenure_high_bill`), una simple **Regresión Logística regularizada ($L_2$)** alcanzó `CV ROC-AUC = 0.8517` y `Test ROC-AUC = 0.8500`, superando ligeramente a modelos de árboles complejos (`XGBoost`, `LightGBM`, `HistGradientBoosting`) que tendían a sobreajustar (`overfit gap` de `0.08`–`0.15` vs `0.0074`).

### 4. *"Physical vs. Human Levers: Restrictions, Preferences & Expectations"* (Cap. 4)
* **Concepto del libro:** Las acciones disponibles se dividen en palancas **físicas/tecnológicas** y palancas **humanas** (restricciones de dinero/tiempo, preferencias individuales/sociales como *loss aversion* y *framing*, y expectativas/heurísticas).
* **Evidencia en nuestro proyecto:** En lugar de reducir la retención a "dar descuentos", diseñamos un menú de 6 acciones. El resultado óptimo demostró que las palancas **físicas/de calidad** (`PHYSICAL_BUNDLE_SECURITY_SUPPORT`, `36.55%` de clientes, `\$42,406.78` netos) y las palancas **conductuales de costo casi nulo** (`HUMAN_PREFERENCE_LOSS_FRAME`, `32.15%`, `\$2,895.86` netos) superan ampliamente a los descuentos directos (`0.28%`), mientras que el **30.45%** recibe **`NO_ACTION`** porque su riesgo base promedio es `3.52%` y cualquier gasto erosionaría rentabilidad.

### 5. *"Simplification & First/Second-Order Effects"* (Cap. 5)
* **Concepto del libro:** Todo modelo es una simplificación deliberada, pero debemos vigilar efectos de **segundo orden** (p. ej., si damos descuentos frecuentes, los clientes aprenden a simular cancelación —*gaming*— y erosionamos el beneficio a largo plazo).
* **Mitigación diseñada:** El filtro `NO_ACTION` junto con palancas no monetarias (`TechSupport`, `Auto-Pay`, `Loss-Frame`) mitiga el riesgo de *gaming*.

### 6. *"Embracing Uncertainty & Expected Values"* (Cap. 6)
* **Concepto del libro:** Las decisiones bajo incertidumbre requieren probabilidades reales bien calibradas para calcular valores esperados $\mathbb{E}[\text{CLV}]$.
* **Evidencia en nuestro proyecto:** Aplicamos **calibración sigmoidal (Platt)** reduciendo el **ECE** en validación de `0.0233` a `0.0189` (`0.0180` en Test) y añadimos **Predicción Conforme (Odysseus Etapa 6)** al 90% de cobertura (`91.06%` empírica), identificando el `24.91%` de clientes en zona gris (`Uncertain / Review`) donde no conviene invertir descuentos costosos.

### 7. *"Optimization under Constraints"* (Cap. 7)
* **Concepto del libro:** Cuando el presupuesto es finito, no basta elegir la mejor palanca por cliente: hay que **rankear intervenciones por retorno marginal (ROI)** hasta agotar el presupuesto.
* **Evidencia en nuestro proyecto:** La política con restricción presupuestaria ($\le \$15,000$) invierte `\$14,997.08` sobre `890` clientes (`63.17%`) capturando **`\$45,545.09`** netos (`ROI = 303.69%`), reteniendo el `99.68%` del beneficio máximo sin restricción (`\$45,690.83`).

---

## Parte III. Formulación Matemática y Estadística Rigurosa de los Modelos Usados

### 3.1 Tratamiento de Ausencia de Datos (Odysseus Etapa 3)
En el dataset crudo (`N = 7,043`), `TotalCharges` presenta `11` valores en blanco exactamente cuando `tenure = 0`. Matemáticamente, el mecanismo de ausencia es estructural (determinista condicional a la antigüedad cero, rechazando MCAR):
$$x^{\text{ind}}_i = \mathbb{I}(\text{TotalCharges}_i = \emptyset), \qquad \widetilde{\text{TotalCharges}}_i = \begin{cases} 0.0 & \text{si } x^{\text{ind}}_i = 1 \\ \text{TotalCharges}_i & \text{en otro caso} \end{cases}$$

### 3.2 Estadística Inferencial Univariante y Control de Multiplicidad
* **Intervalo de Confianza de Wilson (proporciones de churn por categoría):** Evita el colapso del intervalo de Wald en proporciones extremas:
  $$\text{IC}_{1-\alpha}^{\text{Wilson}} = \frac{\hat{p} + \frac{z^2}{2n} \pm z \sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}, \qquad z = \Phi^{-1}(1 - \alpha/2)$$
* **Prueba $t$ de Welch (medias bajo heterocedasticidad):**
  $$t_{\text{Welch}} = \frac{\bar{X}_1 - \bar{X}_0}{\sqrt{\frac{s_1^2}{n_1} + \frac{s_0^2}{n_0}}}, \qquad d_{\text{Cohen}} = \frac{\bar{X}_1 - \bar{X}_0}{s_{\text{pooled}}}$$
* **Prueba no paramétrica Mann-Whitney $U$ y Correlación *Rank-Biserial*:** Ante rechazo de normalidad (D'Agostino-Pearson $p < 0.001$):
  $$r_{rb} = 1 - \frac{2U}{n_1 n_0} \in [-1, 1]$$
* **Independencia Categórica ($\chi^2$ y V de Cramér):**
  $$V = \sqrt{\frac{\chi^2}{n \cdot \min(r - 1, c - 1)}}$$
* **Control de Tasa de Falsos Descubrimientos (Benjamini-Hochberg FDR):** Ordenados los $m$ $p$-valores $p_{(1)} \le \dots \le p_{(m)}$, se ajusta $q_{(k)} = \min_{j \ge k} \left\{ \min\left(1, \frac{m}{j} p_{(j)}\right) \right\}$.
* **Tamaño Muestral para A/B Testing (Poder $1-\beta = 0.80$, $\alpha = 0.05$):** Usando la distancia $h$ de Cohen entre proporciones $h = 2\arcsin(\sqrt{p_0}) - 2\arcsin(\sqrt{p_1})$:
  $$n_{\text{brazo}} = \left\lceil 2 \left(\frac{z_{1-\alpha/2} + z_{1-\beta}}{h}\right)^2 \right\rceil$$

### 3.3 Auditoría Multivariante (Odysseus Etapa 5)
Para el vector numérico $\mathbf{x}_i \in \mathbb{R}^p$ ($p=5$):
1. **Multicolinealidad (VIF):** $\text{VIF}_j = \frac{1}{1 - R_j^2}$ (detectando colinealidad estructural `MonthlyCharges = 15.95`, `service_count = 14.83`, `TotalCharges = 10.29`).
2. **Distancia de Mahalanobis:** $D_M^2(\mathbf{x}_i, \bar{\mathbf{x}}) = (\mathbf{x}_i - \bar{\mathbf{x}})^T \mathbf{S}^{-1} (\mathbf{x}_i - \bar{\mathbf{x}}) \sim \chi^2(p)$; umbral crítico $\chi^2_{0.999}(5) = 20.5150$ (`12` outliers = `0.17%`).
3. **Normalidad Multivariante de Mardia:** Asimetría $b_{1,p} = 17.533$ ($p < 0.0001$) y curtosis $b_{2,p} = 38.290$ ($z = 16.500$, $p < 0.0001$).
4. **Esfericidad de Bartlett y KMO:** $\chi^2 = 38,848.07$ ($p < 0.0001$), $\text{KMO} = 0.4993 < 0.60$, demostrando matemáticamente que no procede aplicar reducción factorial ciega (PCA/EFA).

### 3.4 Modelo Predictivo Ganador y Calibración Probabilística
* **Regresión Logística Regularizada $L_2$:** Modela el log-odds lineal en el espacio enriquecido $\phi(\mathbf{x}_i)$ (que incluye las hipótesis no lineales e interacciones):
  $$\hat{p}_{\text{raw}}(\mathbf{x}_i) = \sigma(\mathbf{w}^T \phi(\mathbf{x}_i) + b) = \frac{1}{1 + \exp\left(-(\mathbf{w}^T \phi(\mathbf{x}_i) + b)\right)}$$
  minimizando la pérdida logarítmica penalizada:
  $$\mathcal{L}(\mathbf{w}, b) = -\frac{1}{N} \sum_{i=1}^N \left[ y_i \ln \hat{p}_i + (1 - y_i) \ln(1 - \hat{p}_i) \right] + \frac{1}{2C} \|\mathbf{w}\|_2^2$$
* **Calibración Sigmoidal de Platt:** Ajusta parámetros $(A, B)$ sobre el logit $z_i = \text{logit}(\hat{p}_{\text{raw}, i})$ vía validación cruzada para garantizar calibración en probabilidad:
  $$\hat{p}_{\text{cal}}(\mathbf{x}_i) = \frac{1}{1 + \exp(A z_i + B)}$$
  evaluada mediante **Brier Score** $\frac{1}{N}\sum_i (\hat{p}_i - y_i)^2 = 0.1334$ y **ECE** $\sum_{b=1}^{10} \frac{|B_b|}{N} |\text{acc}(B_b) - \text{conf}(B_b)| = 0.0180$.

### 3.5 Predicción Conforme (*Split Conformal Prediction*, Odysseus Etapa 6)
Sobre el conjunto de calibración (`val`, $n_{\text{cal}} = 1,409$) se calcula el score de no conformidad:
$$s_i = 1 - \hat{p}_{\text{cal}}(y_i \mid \mathbf{x}_i), \qquad \hat{q} = \text{Quantile}_{\frac{\lceil (n_{\text{cal}}+1)(1-\alpha) \rceil}{n_{\text{cal}}}}(\{s_i\})$$
Para $\alpha = 0.10$, resulta $\hat{q} = 0.6548$ (umbral de inclusión $1 - \hat{q} = 0.3452$). El conjunto de predicción:
$$C(\mathbf{x}_{\text{new}}) = \left\{ c \in \{0, 1\} : \hat{p}_{\text{cal}}(c \mid \mathbf{x}_{\text{new}}) \ge 1 - \hat{q} \right\}$$
cumple teóricamente $\mathbb{P}(Y \in C(X)) \ge 1 - \alpha = 0.90$ sin supuestos paramétricos, alcanzando **`91.06%`** empírico en Test (`75.09%` de predicciones unívocas y `24.91%` en zona de revisión `{0, 1}`).

### 3.6 Monitoreo de Drift MLOps (Odysseus Etapa 10)
$$\text{PSI} = \sum_{b=1}^{10} \left(\%\text{Actual}_b - \%\text{Expected}_b\right) \ln\left(\frac{\%\text{Actual}_b + \epsilon}{\%\text{Expected}_b + \epsilon}\right)$$
Todos los indicadores entre Train y Test están muy por debajo del umbral de estabilidad (`< 0.10`): `MonthlyCharges` (`0.0151`), `tenure` (`0.0135`), `TotalCharges` (`0.0092`) y `p_churn_calibrated` (`0.0057`).

### 3.7 Formulación Matemática de CLV y Optimización Prescriptiva (Vaughan Cap. 3, 4 y 7)
Dado el margen bruto $m = 0.65$, tasa de descuento mensual $r = 0.01$ y horizonte $H = 24$ meses, la supervivencia mensual implícita de la probabilidad calibrada $p_i$ es $s_i = (1 - p_i)^{1/12}$, definiendo el valor presente esperado:
$$\text{CLV}_i(p_i) = \sum_{t=1}^{H} \frac{m \cdot \text{MonthlyCharges}_i \cdot (1 - p_i)^{t/12}}{(1 + r)^t}$$
Para cada palanca factible $a \in \mathcal{A}_i$, con tasa de adopción $\gamma_a$, reducción relativa de riesgo heterogénea $\text{RRR}_i(a)$ y costo esperado $\text{Cost}_i(a)$:
$$p_i(a) = p_i \cdot \left(1 - \text{RRR}_i(a)\right), \qquad \text{ENG}_i(a) = \text{CLV}_i(p_i(a)) - \text{CLV}_i(p_i) - \text{Cost}_i(a)$$
La política personalizada no restringida resuelve por cliente:
$$a_i^* = \arg\max_{a \in \mathcal{A}_i} \text{ENG}_i(a) \quad (\text{con } \text{NO\_ACTION} \in \mathcal{A}_i \text{ tal que } \text{ENG}_i(\text{NO\_ACTION}) = 0)$$
Y bajo restricción presupuestaria global $B$ (ej. `B = $15,000`), resolvemos el problema de asignación de mochila seleccionando clientes con $a_i^* \neq \text{NO\_ACTION}$ ordenados decrecientemente por su retorno marginal $\text{ROI}_i = \frac{\text{ENG}_i(a_i^*)}{\text{Cost}_i(a_i^*)}$ hasta $\sum_{i \in S} \text{Cost}_i(a_i^*) \le B$.

---

## Parte IV. Argumentación Formal de Toulmin y Storytelling Ejecutivo (Business Analytics)

### 4.1 Argumento de Toulmin Principal
* **Claim (Afirmación):** Reemplazar el descuento reactivo uniforme por una política prescriptiva personalizada duplica con creces el beneficio neto de retención (**`\$45,690.83` vs `\$22,067.66`** en la cohorte Test) reduciendo un **33.7%** el presupuesto invertido.
* **Data (Evidencia):** Evaluación contrafactual sobre `1,409` clientes Test con probabilidades calibradas (`ECE = 0.0180`, `ROC-AUC = 0.8500`), donde el `36.55%` optimiza valor con soporte/seguridad técnica y el `30.45%` requiere `NO_ACTION`.
* **Warrant (Garantía metodológica):** El beneficio incremental depende simultáneamente de la factura mensual (CLV), la factibilidad operativa de la palanca y la sensibilidad heterogénea al riesgo, no solo de $P(\text{Churn})$.
* **Qualification (Calificación):** Válido bajo margen bruto $\ge 50\%$ y multiplicador causal $\ge 0.50\times$ según la matriz de sensibilidad; sujeto a cobertura conforme del `91.06%`.
* **Rebuttal (Refutación / Riesgo):** Si el efecto causal real en campo difiere significativamente del hipotetizado o surge *gaming* de descuentos, el impacto podría desplazarse; se mitiga desplegando un **A/B/n test estratificado** (`n = 1,814` por brazo) y restringiendo incentivos monetarios.

### 4.2 Storytelling Ejecutivo en 3 Actos (Alineado al Cockpit Power BI)
* **Acto I — El Coste del Status Quo (Página 1 Power BI):** Perdemos el `30.50%` de nuestro MRR en `26.54%` de clientes desertores; aplicar descuentos al Top 30% de riesgo cuesta `\$23.4k` y apenas retorna `94.5%` de ROI.
* **Acto II — La Travesía Analítica (Página 2 y 4 Power BI):** Descubrimos que el riesgo está concentrado en contratos `Month-to-month` de Fibra sin soporte y pago manual (`60.37%` churn) y calibramos un modelo robusto con garantías conformes (`91.06%`) y cero drift (`PSI < 0.02`).
* **Acto III — La Decisión Prescriptiva (Página 3 Power BI):** Asignamos `TechSupport+Security` a Fibra sin protección, nudges *Loss-Frame* de `\$3.50` a la zona gris y `NO_ACTION` al `30.45%` de bajo riesgo, logrando **`\$45.7k`** de beneficio neto y **`294.9%`** de ROI (o `303.7%` con tope de `\$15k`).
