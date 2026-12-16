"""Standalone self-contained interactive HTML Executive Dashboard generator.

Builds a zero-server, offline-capable single-file HTML dashboard
(`reports/dashboard/churn_prescriptive_dashboard.html`) directly from the
exported Power BI Star Schema tables in `data/powerbi/`.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from .config import PROJECT_ROOT

POWERBI_DIR = PROJECT_ROOT / "data" / "powerbi"
DASHBOARD_DIR = PROJECT_ROOT / "reports" / "dashboard"
DEFAULT_DASHBOARD_PATH = DASHBOARD_DIR / "churn_prescriptive_dashboard.html"
GITHUB_PAGES_INDEX_PATH = PROJECT_ROOT / "docs" / "index.html"


def _load_dashboard_payload(powerbi_dir: Path = POWERBI_DIR) -> dict:
    """Load and compact Star Schema CSVs into a JSON-serializable payload."""
    dim_customer = pd.read_csv(powerbi_dir / "dim_customer.csv")
    dim_lever = pd.read_csv(powerbi_dir / "dim_lever.csv")
    fact_presc = pd.read_csv(powerbi_dir / "fact_customer_prescriptive.csv")
    fact_cf = pd.read_csv(powerbi_dir / "fact_lever_counterfactuals.csv")
    fact_policy = pd.read_csv(powerbi_dir / "fact_policy_comparison.csv")
    fact_sens = pd.read_csv(powerbi_dir / "fact_sensitivity_matrix.csv")
    fact_bench = pd.read_csv(powerbi_dir / "fact_model_benchmark.csv")
    fact_drift = pd.read_csv(powerbi_dir / "fact_drift_psi.csv")

    merged = dim_customer.merge(
        fact_presc,
        on="customerID",
        how="inner",
        suffixes=("", "_fact"),
    )

    # Compact per-customer records for snappy browser-side filtering & simulation
    customers = []
    for row in merged.itertuples(index=False):
        customers.append(
            {
                "id": str(row.customerID),
                "ct": str(row.Contract),
                "net": str(row.InternetService),
                "tc": str(row.tenure_cohort),
                "pm": str(row.PaymentMethod),
                "fns": int(row.is_fiber_no_support),
                "ten": int(row.tenure),
                "mc": round(float(row.MonthlyCharges), 2),
                "ch": int(row.actual_churn),
                "p0": round(float(row.p_churn_base), 4),
                "p1": round(float(row.optimal_p_after), 4),
                "clv": round(float(row.clv_base), 2),
                "cf": str(row.conformal_tier),
                "lv": str(row.optimal_lever_id),
                "lvn": str(row.optimal_lever_name),
                "cost": round(float(row.optimal_cost), 2),
                "gain": round(float(row.optimal_net_gain), 2),
                "roi": round(float(row.optimal_roi), 2),
                "n30_t": int(row.naive_top30_targeted),
                "n30_c": round(float(row.naive_top30_cost), 2),
                "n30_g": round(float(row.naive_top30_net_gain), 2),
                "seg": str(row.risk_segment_label),
            }
        )

    # Compact counterfactuals indexed by customerID -> lever_id -> [cost, gain, p_after]
    cf_index: dict[str, dict[str, list[float]]] = {}
    for row in fact_cf.itertuples(index=False):
        cid = str(row.customerID)
        if cid not in cf_index:
            cf_index[cid] = {}
        cf_index[cid][str(row.lever_id)] = [
            round(float(row.expected_cost), 2),
            round(float(row.expected_net_gain), 2),
            round(float(row.p_churn_after), 4),
        ]

    return {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "customers": customers,
        "counterfactuals": cf_index,
        "levers": dim_lever.to_dict(orient="records"),
        "policies": fact_policy.to_dict(orient="records"),
        "sensitivity": fact_sens.to_dict(orient="records"),
        "benchmark": fact_bench.to_dict(orient="records"),
        "drift": fact_drift.to_dict(orient="records"),
    }


def _render_html(payload: dict) -> str:
    """Render the complete self-contained HTML5 + CSS + Vanilla JS dashboard."""
    data_json = json.dumps(payload, separators=(",", ":"))
    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Odysseus Churn Prescriptive Cockpit — Guillén Concepción</title>
<style>
  :root {{
    --bg: #0b1120;
    --surface: #111827;
    --surface-2: #1e293b;
    --border: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --emerald: #10b981;
    --amber: #f59e0b;
    --rose: #f43f5e;
    --violet: #a78bfa;
    --radius: 14px;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: radial-gradient(circle at top right, #172554 0%, var(--bg) 45%);
    color: var(--text);
    min-height: 100vh;
    line-height: 1.45;
  }}
  header {{
    padding: 20px 28px 14px;
    border-bottom: 1px solid rgba(51,65,85,.7);
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 16px;
    background: rgba(11,17,32,.9);
    backdrop-filter: blur(10px);
    position: sticky; top: 0; z-index: 40;
  }}
  .brand h1 {{ font-size: 1.25rem; font-weight: 700; letter-spacing: -0.02em; }}
  .brand p {{ font-size: 0.8rem; color: var(--muted); }}
  .badge-row {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
  .badge {{
    font-size: 0.72rem; font-weight: 600; padding: 4px 10px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--surface-2); color: var(--accent);
  }}
  .badge.ok {{ color: var(--emerald); border-color: rgba(16,185,129,.4); }}

  .container {{ max-width: 1440px; margin: 0 auto; padding: 18px 24px 40px; }}

  /* Filter Bar */
  .filters {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px; padding: 14px 16px; margin-bottom: 18px;
    background: rgba(17,24,39,.85); border: 1px solid var(--border); border-radius: var(--radius);
  }}
  .filter-group label {{
    display: block; font-size: 0.72rem; text-transform: uppercase;
    letter-spacing: 0.05em; color: var(--muted); margin-bottom: 5px; font-weight: 600;
  }}
  .filter-group select, .btn {{
    width: 100%; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--surface-2); color: var(--text); font-size: 0.85rem; cursor: pointer;
  }}
  .filter-group select:focus {{ outline: 2px solid var(--accent); }}
  .btn {{
    background: linear-gradient(135deg, #0284c7, #2563eb); border: none; font-weight: 600;
    transition: opacity .15s ease;
  }}
  .btn:hover {{ opacity: .9; }}

  /* Tabs */
  .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 18px; }}
  .tab {{
    padding: 9px 16px; border-radius: 10px; border: 1px solid var(--border);
    background: var(--surface); color: var(--muted); font-size: 0.86rem; font-weight: 600;
    cursor: pointer; transition: all .15s ease;
  }}
  .tab:hover {{ color: var(--text); border-color: var(--accent); }}
  .tab.active {{
    background: linear-gradient(135deg, rgba(56,189,248,.18), rgba(37,99,235,.22));
    color: var(--text); border-color: var(--accent);
  }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}

  /* KPI Grid */
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 14px; margin-bottom: 18px;
  }}
  .kpi {{
    background: linear-gradient(180deg, rgba(30,41,59,.7), rgba(17,24,39,.95));
    border: 1px solid var(--border); border-radius: var(--radius); padding: 15px 16px;
  }}
  .kpi .label {{ font-size: 0.74rem; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }}
  .kpi .value {{ font-size: 1.55rem; font-weight: 800; margin-top: 6px; letter-spacing: -0.02em; }}
  .kpi .sub {{ font-size: 0.76rem; color: var(--muted); margin-top: 4px; }}
  .c-emerald {{ color: var(--emerald); }}
  .c-accent {{ color: var(--accent); }}
  .c-amber {{ color: var(--amber); }}
  .c-rose {{ color: var(--rose); }}
  .c-violet {{ color: var(--violet); }}

  /* Cards & Grids */
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; margin-bottom: 16px; }}
  .card {{
    background: rgba(17,24,39,.92); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 18px; margin-bottom: 16px;
  }}
  .card h2 {{ font-size: 1rem; font-weight: 700; margin-bottom: 4px; }}
  .card .subtitle {{ font-size: 0.8rem; color: var(--muted); margin-bottom: 14px; }}

  /* Bars & Tables */
  .bar-row {{ margin-bottom: 11px; }}
  .bar-head {{ display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 4px; gap: 8px; }}
  .bar-track {{ width: 100%; height: 10px; background: #0f172a; border-radius: 999px; overflow: hidden; border: 1px solid #1e293b; }}
  .bar-fill {{ height: 100%; border-radius: 999px; transition: width .25s ease; }}

  table {{ width: 100%; border-collapse: collapse; font-size: 0.82rem; }}
  th, td {{ padding: 9px 10px; text-align: left; border-bottom: 1px solid rgba(51,65,85,.6); }}
  th {{ color: var(--muted); font-size: 0.73rem; text-transform: uppercase; letter-spacing: .04em; background: rgba(15,23,42,.6); }}
  tr:hover td {{ background: rgba(56,189,248,.06); }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .pill {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.72rem; font-weight: 600;
  }}
  .pill-ok {{ background: rgba(16,185,129,.18); color: #34d399; }}
  .pill-warn {{ background: rgba(245,158,11,.18); color: #fbbf24; }}
  .pill-risk {{ background: rgba(244,63,94,.18); color: #fb7185; }}
  .pill-info {{ background: rgba(56,189,248,.18); color: #38bdf8; }}

  /* Slider */
  .slider-wrap {{ display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin-bottom: 14px; }}
  input[type="range"] {{ flex: 1; min-width: 220px; accent-color: var(--accent); cursor: pointer; }}

  /* Heatmap */
  .heat-cell {{
    border-radius: 8px; padding: 10px 8px; text-align: center; font-weight: 700;
    font-size: 0.84rem; border: 1px solid rgba(255,255,255,.08);
  }}
  .heat-sub {{ display: block; font-size: 0.7rem; font-weight: 500; opacity: .9; margin-top: 2px; }}

  /* SVG Chart */
  .svg-wrap {{ width: 100%; overflow-x: auto; }}
  #tooltip {{
    position: fixed; pointer-events: none; display: none; z-index: 100;
    background: rgba(15,23,42,.96); border: 1px solid var(--accent);
    border-radius: 10px; padding: 10px 12px; font-size: 0.78rem; color: var(--text);
    box-shadow: 0 12px 30px rgba(0,0,0,.5); max-width: 280px;
  }}
  footer {{
    margin-top: 28px; padding-top: 16px; border-top: 1px solid var(--border);
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px;
    font-size: 0.78rem; color: var(--muted);
  }}
  footer a {{ color: var(--accent); text-decoration: none; }}
</style>
</head>
<body>
<div id="tooltip"></div>

<header>
  <div class="brand">
    <h1>Odysseus Churn &amp; Profitable Retention — Prescriptive Cockpit</h1>
    <p>Marco Vaughan (Cap. 3 y 4) · Calibración Platt · Conformal Triage · Optimización ROI</p>
  </div>
  <div class="badge-row">
    <span class="badge ok" id="hdr-drift">PSI Drift: OK</span>
    <span class="badge" id="hdr-count">1,409 clientes</span>
    <span class="badge">Guillén Concepción · Senior DS &amp; MLOps</span>
  </div>
</header>

<div class="container">
  <!-- Global Slicers -->
  <section class="filters" aria-label="Filtros globales">
    <div class="filter-group">
      <label for="f-contract">Contrato</label>
      <select id="f-contract"><option value="ALL">Todos los contratos</option></select>
    </div>
    <div class="filter-group">
      <label for="f-internet">Servicio Internet</label>
      <select id="f-internet"><option value="ALL">Todos los servicios</option></select>
    </div>
    <div class="filter-group">
      <label for="f-tenure">Cohorte Antigüedad</label>
      <select id="f-tenure"><option value="ALL">Todas las cohortes</option></select>
    </div>
    <div class="filter-group">
      <label for="f-conformal">Nivel Conformal (α=0.10)</label>
      <select id="f-conformal"><option value="ALL">Todos los niveles</option></select>
    </div>
    <div class="filter-group" style="display:flex;align-items:flex-end;">
      <button class="btn" id="btn-reset" type="button">Restablecer filtros</button>
    </div>
  </section>

  <!-- Navigation Tabs -->
  <nav class="tabs" role="tablist">
    <button class="tab active" data-tab="exec">1. Executive Command (Acto I)</button>
    <button class="tab" data-tab="risk">2. Risk Intelligence &amp; Colas</button>
    <button class="tab" data-tab="presc">3. Motor Prescriptivo &amp; Sensibilidad</button>
    <button class="tab" data-tab="mlops">4. Gobernanza MLOps &amp; Drift</button>
  </nav>

  <!-- TAB 1: EXECUTIVE COMMAND -->
  <section class="panel active" id="tab-exec">
    <div class="kpi-grid" id="kpi-strip"></div>

    <div class="grid-2">
      <div class="card">
        <h2>Comparativa de Políticas de Retención (Cohorte Test Completa)</h2>
        <p class="subtitle">Beneficio Neto Incremental vs. Costo Total — Por qué "Predecir" ≠ "Optimizar"</p>
        <div id="policy-bars"></div>
      </div>

      <div class="card">
        <h2>Simulador Interactivo de Frontera Presupuestaria (Cohorte Filtrada)</h2>
        <p class="subtitle">Asigna intervenciones por orden decreciente de ROI marginal hasta agotar el presupuesto</p>
        <div class="slider-wrap">
          <label for="budget-slider" style="font-size:.82rem;font-weight:600;">Presupuesto Máx:</label>
          <input type="range" id="budget-slider" min="1000" max="20000" step="500" value="15000" />
          <strong class="c-accent" id="budget-val">$15,000</strong>
        </div>
        <div class="kpi-grid" id="budget-kpis" style="grid-template-columns:repeat(2,1fr);margin-bottom:10px;"></div>
        <div id="budget-bars"></div>
      </div>
    </div>

    <div class="card">
      <h2>Top 15 Clientes Prioritarios por Beneficio Neto Esperado (Filtro Actual)</h2>
      <p class="subtitle">Priorización accionable con palanca óptima personalizada y triaje conforme HITL</p>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Customer ID</th><th>Contrato</th><th>Cohorte</th>
              <th class="num">MRR ($)</th><th class="num">P(Churn)</th><th class="num">CLV Base</th>
              <th>Palanca Óptima</th><th class="num">Costo</th><th class="num">Ganancia Neta</th>
              <th>Conformal</th>
            </tr>
          </thead>
          <tbody id="top-customers-body"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 2: RISK INTELLIGENCE -->
  <section class="panel" id="tab-risk">
    <div class="grid-2">
      <div class="card">
        <h2>Mapa de Calor: Cohorte de Antigüedad × Tipo de Contrato</h2>
        <p class="subtitle">Tasa de Churn observada (%) y MRR en riesgo por celda</p>
        <div id="risk-heatmap" style="overflow-x:auto;"></div>
      </div>

      <div class="card">
        <h2>Dispersión de Colas de Riesgo: P(Churn) vs. CLV Base</h2>
        <p class="subtitle">Cuadrante superior derecho = Alto Riesgo × Alto Valor (pasa el cursor sobre cada punto)</p>
        <div class="svg-wrap" id="scatter-wrap"></div>
      </div>
    </div>

    <div class="card">
      <h2>Tasa de Abandono por Método de Pago y Fricción Fibra sin Soporte</h2>
      <p class="subtitle">Drivers estructurales validados con BH-FDR (q &lt; 0.05) en el segmento filtrado</p>
      <div class="grid-2" style="margin-bottom:0;">
        <div id="payment-bars"></div>
        <div id="fiber-bars"></div>
      </div>
    </div>
  </section>

  <!-- TAB 3: PRESCRIPTIVE ENGINE -->
  <section class="panel" id="tab-presc">
    <div class="grid-2">
      <div class="card">
        <h2>Mix de Palancas Óptimas (Taxonomía Vaughan Cap. 4)</h2>
        <p class="subtitle">Incluye explícitamente NO_ACTION cuando intervenir destruye margen</p>
        <div id="lever-mix"></div>
      </div>

      <div class="card">
        <h2>Explorador Contrafactual: Forzar una Palanca Única</h2>
        <p class="subtitle">Compara aplicar una sola palanca al segmento filtrado frente a la asignación personalizada</p>
        <div class="filter-group" style="margin-bottom:14px;">
          <label for="cf-lever-select">Seleccionar Palanca Contrafactual</label>
          <select id="cf-lever-select"></select>
        </div>
        <div class="kpi-grid" id="cf-kpis" style="grid-template-columns:repeat(2,1fr);margin-bottom:0;"></div>
      </div>
    </div>

    <div class="card">
      <h2>Matriz de Sensibilidad Causal (Margen Bruto × Multiplicador de Uplift)</h2>
      <p class="subtitle">Robustez financiera del motor prescriptivo ante incertidumbre causal y unit economics</p>
      <div id="sens-matrix" style="overflow-x:auto;"></div>
    </div>
  </section>

  <!-- TAB 4: MLOPS GOVERNANCE -->
  <section class="panel" id="tab-mlops">
    <div class="grid-2">
      <div class="card">
        <h2>Benchmark de Modelos en Validación (Zero-Leakage)</h2>
        <p class="subtitle">Calibración probabilística (Brier / ECE), discriminación (ROC-AUC / PR-AUC) y latencia</p>
        <div style="overflow-x:auto;">
          <table>
            <thead>
              <tr>
                <th>Modelo</th><th class="num">ROC-AUC</th><th class="num">PR-AUC</th>
                <th class="num">Brier</th><th class="num">ECE</th><th class="num">ms / 1k</th>
              </tr>
            </thead>
            <tbody id="bench-body"></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h2>Monitor de Estabilidad y Drift (PSI &amp; Kolmogorov-Smirnov)</h2>
        <p class="subtitle">Umbrales Odysseus: PSI &lt; 0.10 Estable · 0.10–0.25 Alerta · &gt; 0.25 Crítico</p>
        <div id="drift-bars"></div>
      </div>
    </div>

    <div class="card">
      <h2>Triaje Conforme (Split Conformal α = 0.10) por Tipo de Contrato</h2>
      <p class="subtitle">Cuantificación de incertidumbre libre de distribución para derivación HITL (Human-in-the-Loop)</p>
      <div id="conformal-bars"></div>
    </div>
  </section>

  <footer>
    <div>Generado automáticamente desde <code>data/powerbi/</code> · <span id="gen-ts"></span></div>
    <div>
      <strong>Guillén Concepción</strong> (Senior Data Scientist &amp; MLOps Engineer) ·
      <a href="https://github.com/GuillenConcepcion" target="_blank" rel="noopener">GitHub</a> ·
      <a href="https://www.linkedin.com/in/guillen-concepcion-25266b127" target="_blank" rel="noopener">LinkedIn</a>
    </div>
  </footer>
</div>

<script>
const DATA = {data_json};

const fmtUSD = v => "$" + Number(v).toLocaleString("en-US", {{ minimumFractionDigits: 2, maximumFractionDigits: 2 }});
const fmtInt = v => Number(v).toLocaleString("en-US");
const fmtPct = v => (Number(v) * 100).toFixed(1) + "%";

const LEVER_COLORS = {{
  NO_ACTION: "#64748b",
  TECH_SUPPORT_BUNDLE: "#38bdf8",
  ANNUAL_CONTRACT_MIGRATION: "#10b981",
  AUTOPAY_FRICTION_REMOVAL: "#a78bfa",
  LOSS_AVERSION_NUDGE: "#f59e0b",
  RETENTION_DISCOUNT_15: "#f43f5e"
}};

// Populate dropdowns
function initFilters() {{
  const fill = (id, vals) => {{
    const el = document.getElementById(id);
    [...new Set(vals)].sort().forEach(v => {{
      const opt = document.createElement("option");
      opt.value = v; opt.textContent = v;
      el.appendChild(opt);
    }});
  }};
  fill("f-contract", DATA.customers.map(c => c.ct));
  fill("f-internet", DATA.customers.map(c => c.net));
  fill("f-tenure", DATA.customers.map(c => c.tc));
  fill("f-conformal", DATA.customers.map(c => c.cf));

  const cfSel = document.getElementById("cf-lever-select");
  DATA.levers.forEach(l => {{
    const opt = document.createElement("option");
    opt.value = l.lever_id;
    opt.textContent = `${{l.lever_name}} (${{l.lever_category}})`;
    cfSel.appendChild(opt);
  }});
  cfSel.value = "ANNUAL_CONTRACT_MIGRATION";

  document.getElementById("gen-ts").textContent = DATA.generated_at;
  const maxPsi = Math.max(...DATA.drift.map(d => d.psi));
  const hdrDrift = document.getElementById("hdr-drift");
  hdrDrift.textContent = `Max PSI: ${{maxPsi.toFixed(4)}} (${{maxPsi < 0.1 ? "Estable" : "Alerta"}})`;
}}

function getFiltered() {{
  const ct = document.getElementById("f-contract").value;
  const net = document.getElementById("f-internet").value;
  const tc = document.getElementById("f-tenure").value;
  const cf = document.getElementById("f-conformal").value;
  return DATA.customers.filter(c =>
    (ct === "ALL" || c.ct === ct) &&
    (net === "ALL" || c.net === net) &&
    (tc === "ALL" || c.tc === tc) &&
    (cf === "ALL" || c.cf === cf)
  );
}}

function renderKPIs(rows) {{
  const n = rows.length;
  document.getElementById("hdr-count").textContent = `${{fmtInt(n)}} clientes`;
  if (!n) {{
    document.getElementById("kpi-strip").innerHTML = `<div class="kpi"><div class="label">Sin registros</div><div class="value">0</div></div>`;
    return;
  }}
  const churnRate = rows.reduce((s, r) => s + r.ch, 0) / n;
  const mrrRisk = rows.reduce((s, r) => s + r.mc * r.p0, 0);
  const prescNet = rows.reduce((s, r) => s + r.gain, 0);
  const prescCost = rows.reduce((s, r) => s + r.cost, 0);
  const naiveNet = rows.reduce((s, r) => s + r.n30_g, 0);
  const uplift = prescNet - naiveNet;
  const roi = prescCost > 0 ? (prescNet / prescCost) * 100 : 0;
  const noAct = rows.filter(r => r.lv === "NO_ACTION").length / n;

  const cards = [
    {{ l: "Clientes Analizados", v: fmtInt(n), s: `NO_ACTION: ${{fmtPct(noAct)}}`, cls: "" }},
    {{ l: "Churn Observado", v: fmtPct(churnRate), s: `P(Churn) media: ${{fmtPct(rows.reduce((s,r)=>s+r.p0,0)/n)}}`, cls: churnRate > 0.35 ? "c-rose" : "c-amber" }},
    {{ l: "MRR Mensual en Riesgo", v: fmtUSD(mrrRisk), s: `CLV Base: ${{fmtUSD(rows.reduce((s,r)=>s+r.clv,0))}}`, cls: "c-amber" }},
    {{ l: "Beneficio Neto Prescriptivo", v: fmtUSD(prescNet), s: `Costo Total: ${{fmtUSD(prescCost)}}`, cls: "c-emerald" }},
    {{ l: "Uplift vs Predictive-Only", v: (uplift >= 0 ? "+" : "") + fmtUSD(uplift), s: `Naive Top 30%: ${{fmtUSD(naiveNet)}}`, cls: uplift >= 0 ? "c-accent" : "c-rose" }},
    {{ l: "ROI Prescriptivo", v: roi.toFixed(1) + "%", s: "Retorno neto sobre inversión", cls: "c-violet" }}
  ];
  document.getElementById("kpi-strip").innerHTML = cards.map(c =>
    `<div class="kpi"><div class="label">${{c.l}}</div><div class="value ${{c.cls}}">${{c.v}}</div><div class="sub">${{c.s}}</div></div>`
  ).join("");
}}

function renderPolicies() {{
  const maxVal = Math.max(...DATA.policies.map(p => p.incremental_net_profit), 1);
  document.getElementById("policy-bars").innerHTML = DATA.policies.map(p => {{
    const pct = Math.max(0, (p.incremental_net_profit / maxVal) * 100);
    const col = p.policy.includes("Prescript") ? "linear-gradient(90deg,#0284c7,#10b981)" : "#64748b";
    return `<div class="bar-row">
      <div class="bar-head">
        <span><strong>${{p.policy}}</strong></span>
        <span>${{fmtUSD(p.incremental_net_profit)}} <span style="color:var(--muted)">(Costo ${{fmtUSD(p.total_cost)}} · ROI ${{p.roi_pct.toFixed(1)}}%)</span></span>
      </div>
      <div class="bar-track"><div class="bar-fill" style="width:${{pct}}%;background:${{col}};"></div></div>
    </div>`;
  }}).join("");
}}

function renderBudgetSim(rows) {{
  const budget = Number(document.getElementById("budget-slider").value);
  document.getElementById("budget-val").textContent = fmtUSD(budget).replace(".00", "");

  const actionable = rows
    .filter(r => r.lv !== "NO_ACTION" && r.gain > 0)
    .sort((a, b) => (b.cost > 0 ? b.gain / b.cost : 1e9) - (a.cost > 0 ? a.gain / a.cost : 1e9));

  let spent = 0, profit = 0, targeted = 0, churnDropSum = 0;
  const leverCounts = {{}};
  for (const r of actionable) {{
    if (spent + r.cost <= budget) {{
      spent += r.cost;
      profit += r.gain;
      targeted += 1;
      churnDropSum += (r.p0 - r.p1);
      leverCounts[r.lvn] = (leverCounts[r.lvn] || 0) + 1;
    }}
  }}
  const roi = spent > 0 ? (profit / spent) * 100 : 0;
  const dropPP = rows.length ? (churnDropSum / rows.length) * 100 : 0;

  document.getElementById("budget-kpis").innerHTML = `
    <div class="kpi"><div class="label">Beneficio Neto</div><div class="value c-emerald">${{fmtUSD(profit)}}</div><div class="sub">ROI: ${{roi.toFixed(1)}}%</div></div>
    <div class="kpi"><div class="label">Clientes Intervenidos</div><div class="value c-accent">${{fmtInt(targeted)}}</div><div class="sub">Gastado: ${{fmtUSD(spent)}} · -${{dropPP.toFixed(2)}} pp churn</div></div>
  `;

  const entries = Object.entries(leverCounts).sort((a, b) => b[1] - a[1]);
  const maxC = entries.length ? entries[0][1] : 1;
  document.getElementById("budget-bars").innerHTML = entries.map(([name, cnt]) => `
    <div class="bar-row">
      <div class="bar-head"><span>${{name}}</span><span>${{fmtInt(cnt)}} clientes</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:${{(cnt/maxC)*100}}%;background:var(--accent);"></div></div>
    </div>
  `).join("") || `<p class="subtitle">Sin intervenciones rentables bajo este filtro/presupuesto.</p>`;
}}

function renderTopCustomers(rows) {{
  const top = [...rows].sort((a, b) => b.gain - a.gain).slice(0, 15);
  document.getElementById("top-customers-body").innerHTML = top.map(r => {{
    const pill = r.cf.includes("Uncertain") ? "pill-warn" : (r.cf.includes("Churn") ? "pill-risk" : "pill-ok");
    return `<tr>
      <td><code>${{r.id}}</code></td>
      <td>${{r.ct}}</td>
      <td>${{r.tc}}</td>
      <td class="num">${{fmtUSD(r.mc)}}</td>
      <td class="num">${{fmtPct(r.p0)}}</td>
      <td class="num">${{fmtUSD(r.clv)}}</td>
      <td><span class="pill pill-info">${{r.lvn}}</span></td>
      <td class="num">${{fmtUSD(r.cost)}}</td>
      <td class="num c-emerald"><strong>${{fmtUSD(r.gain)}}</strong></td>
      <td><span class="pill ${{pill}}">${{r.cf}}</span></td>
    </tr>`;
  }}).join("");
}}

function renderRiskTab(rows) {{
  // Heatmap: tenure_cohort x Contract
  const cohorts = ["0-6m", "7-12m", "13-24m", "25-48m", "49m+"];
  const contracts = ["Month-to-month", "One year", "Two year"];
  let html = `<table><thead><tr><th>Cohorte</th>${{contracts.map(c => `<th style="text-align:center;">${{c}}</th>`).join("")}}</tr></thead><tbody>`;
  cohorts.forEach(tc => {{
    html += `<tr><td><strong>${{tc}}</strong></td>`;
    contracts.forEach(ct => {{
      const cell = rows.filter(r => r.tc === tc && r.ct === ct);
      if (!cell.length) {{
        html += `<td style="text-align:center;color:var(--muted);">—</td>`;
      }} else {{
        const rate = cell.reduce((s, r) => s + r.ch, 0) / cell.length;
        const mrr = cell.reduce((s, r) => s + r.mc * r.p0, 0);
        const bg = rate >= 0.45 ? "rgba(244,63,94,.42)" : rate >= 0.25 ? "rgba(245,158,11,.35)" : rate >= 0.12 ? "rgba(56,189,248,.22)" : "rgba(16,185,129,.22)";
        html += `<td><div class="heat-cell" style="background:${{bg}}">${{fmtPct(rate)}}<span class="heat-sub">n=${{cell.length}} · MRR $${{Math.round(mrr).toLocaleString()}}</span></div></td>`;
      }}
    }});
    html += `</tr>`;
  }});
  html += `</tbody></table>`;
  document.getElementById("risk-heatmap").innerHTML = html;

  // SVG Scatter: P(Churn) vs CLV
  const w = 520, h = 290, pad = 42;
  const maxClv = Math.max(...rows.map(r => r.clv), 100);
  const sample = rows.length > 500 ? rows.filter((_, i) => i % Math.ceil(rows.length / 500) === 0) : rows;
  const circles = sample.map(r => {{
    const cx = pad + r.p0 * (w - pad - 16);
    const cy = (h - pad) - (r.clv / maxClv) * (h - pad - 18);
    const col = LEVER_COLORS[r.lv] || "#38bdf8";
    const info = encodeURIComponent(JSON.stringify(r));
    return `<circle cx="${{cx.toFixed(1)}}" cy="${{cy.toFixed(1)}}" r="3.6" fill="${{col}}" fill-opacity="0.78" data-info="${{info}}" class="dot"/>`;
  }}).join("");

  document.getElementById("scatter-wrap").innerHTML = `
    <svg viewBox="0 0 ${{w}} ${{h}}" width="100%" style="max-height:300px;background:#0f172a;border-radius:10px;border:1px solid #1e293b;">
      <line x1="${{pad}}" y1="${{h-pad}}" x2="${{w-14}}" y2="${{h-pad}}" stroke="#475569"/>
      <line x1="${{pad}}" y1="14" x2="${{pad}}" y2="${{h-pad}}" stroke="#475569"/>
      <text x="${{w/2}}" y="${{h-10}}" fill="#94a3b8" font-size="11" text-anchor="middle">Probabilidad Calibrada P(Churn)</text>
      <text x="14" y="${{h/2}}" fill="#94a3b8" font-size="11" text-anchor="middle" transform="rotate(-90 14 ${{h/2}})">CLV Base (USD)</text>
      ${{circles}}
    </svg>
  `;
  bindScatterTooltips();

  // Payment & Fiber bars
  const groupBars = (targetId, keyFn, title) => {{
    const grp = {{}};
    rows.forEach(r => {{
      const k = keyFn(r);
      if (!grp[k]) grp[k] = {{ n: 0, ch: 0 }};
      grp[k].n += 1; grp[k].ch += r.ch;
    }});
    const items = Object.entries(grp).map(([k, v]) => [k, v.ch / v.n, v.n]).sort((a, b) => b[1] - a[1]);
    document.getElementById(targetId).innerHTML = `<p style="font-size:.82rem;font-weight:700;margin-bottom:10px;">${{title}}</p>` +
      items.map(([k, rate, n]) => `
        <div class="bar-row">
          <div class="bar-head"><span>${{k}}</span><span>${{fmtPct(rate)}} (n=${{n}})</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${{rate*100}}%;background:${{rate>0.35?'var(--rose)':'var(--accent)'}};"></div></div>
        </div>`).join("");
  }};
  groupBars("payment-bars", r => r.pm, "Churn por Método de Pago");
  groupBars("fiber-bars", r => r.fns ? "Fibra Óptica sin Soporte Técnico" : "Otros Segmentos", "Efecto Fricción: Fibra sin Soporte");
}}

function bindScatterTooltips() {{
  const tip = document.getElementById("tooltip");
  document.querySelectorAll(".dot").forEach(el => {{
    el.addEventListener("mousemove", e => {{
      const r = JSON.parse(decodeURIComponent(el.dataset.info));
      tip.style.display = "block";
      tip.style.left = Math.min(e.clientX + 14, window.innerWidth - 290) + "px";
      tip.style.top = (e.clientY + 14) + "px";
      tip.innerHTML = `<strong>${{r.id}}</strong> · ${{r.ct}}<br/>P(Churn): <strong>${{fmtPct(r.p0)}}</strong> · CLV: <strong>${{fmtUSD(r.clv)}}</strong><br/>Palanca: <span class="c-accent">${{r.lvn}}</span><br/>Ganancia Neta: <strong class="c-emerald">${{fmtUSD(r.gain)}}</strong>`;
    }});
    el.addEventListener("mouseleave", () => {{ tip.style.display = "none"; }});
  }});
}}

function renderPrescriptiveTab(rows) {{
  // Optimal lever mix
  const mix = {{}};
  rows.forEach(r => {{
    if (!mix[r.lv]) mix[r.lv] = {{ name: r.lvn, n: 0, cost: 0, gain: 0 }};
    mix[r.lv].n += 1; mix[r.lv].cost += r.cost; mix[r.lv].gain += r.gain;
  }});
  const items = Object.values(mix).sort((a, b) => b.n - a.n);
  const total = Math.max(rows.length, 1);
  document.getElementById("lever-mix").innerHTML = items.map(it => {{
    const pct = (it.n / total) * 100;
    const id = Object.keys(mix).find(k => mix[k] === it);
    return `<div class="bar-row">
      <div class="bar-head">
        <span><strong>${{it.name}}</strong> (${{fmtInt(it.n)}} · ${{pct.toFixed(1)}}%)</span>
        <span class="c-emerald">${{fmtUSD(it.gain)}} <span style="color:var(--muted)">(Costo ${{fmtUSD(it.cost)}})</span></span>
      </div>
      <div class="bar-track"><div class="bar-fill" style="width:${{pct}}%;background:${{LEVER_COLORS[id] || '#38bdf8'}};"></div></div>
    </div>`;
  }}).join("");

  // Counterfactual explorer
  const selLever = document.getElementById("cf-lever-select").value;
  let cfCost = 0, cfGain = 0, eligible = 0, optGain = 0;
  rows.forEach(r => {{
    optGain += r.gain;
    const cf = DATA.counterfactuals[r.id] && DATA.counterfactuals[r.id][selLever];
    if (cf) {{
      eligible += 1;
      cfCost += cf[0];
      cfGain += cf[1];
    }}
  }});
  const cfRoi = cfCost > 0 ? (cfGain / cfCost) * 100 : 0;
  const gap = optGain - cfGain;
  document.getElementById("cf-kpis").innerHTML = `
    <div class="kpi"><div class="label">Elegibles para Palanca</div><div class="value c-accent">${{fmtInt(eligible)}}</div><div class="sub">de ${{fmtInt(rows.length)}} en filtro</div></div>
    <div class="kpi"><div class="label">Ganancia Neta Forzada</div><div class="value ${{cfGain>=0?'c-emerald':'c-rose'}}">${{fmtUSD(cfGain)}}</div><div class="sub">Costo: ${{fmtUSD(cfCost)}}</div></div>
    <div class="kpi"><div class="label">ROI de Palanca Única</div><div class="value c-violet">${{cfRoi.toFixed(1)}}%</div><div class="sub">Si se aplicara uniformemente</div></div>
    <div class="kpi"><div class="label">Valor Perdido vs Óptimo</div><div class="value c-amber">${{fmtUSD(gap)}}</div><div class="sub">Ventaja de personalización</div></div>
  `;

  // Sensitivity matrix
  const margins = [...new Set(DATA.sensitivity.map(s => s.gross_margin_rate))].sort((a,b)=>a-b);
  const uplifts = [...new Set(DATA.sensitivity.map(s => s.uplift_multiplier))].sort((a,b)=>a-b);
  let sHtml = `<table><thead><tr><th>Margen Bruto \\ Multiplicador Uplift</th>${{uplifts.map(u => `<th style="text-align:center;">${{(u*100).toFixed(0)}}% Uplift</th>`).join("")}}</tr></thead><tbody>`;
  margins.forEach(m => {{
    sHtml += `<tr><td><strong>${{(m*100).toFixed(0)}}% Margen</strong></td>`;
    uplifts.forEach(u => {{
      const cell = DATA.sensitivity.find(s => s.gross_margin_rate === m && s.uplift_multiplier === u);
      if (!cell) {{ sHtml += "<td>—</td>"; return; }}
      const bg = cell.net_profit >= 40000 ? "rgba(16,185,129,.35)" : cell.net_profit >= 25000 ? "rgba(56,189,248,.25)" : "rgba(245,158,11,.28)";
      sHtml += `<td><div class="heat-cell" style="background:${{bg}}">${{fmtUSD(cell.net_profit)}}<span class="heat-sub">ROI ${{cell.roi_pct.toFixed(0)}}% · -${{cell.churn_drop_pp.toFixed(2)}} pp</span></div></td>`;
    }});
    sHtml += `</tr>`;
  }});
  sHtml += `</tbody></table>`;
  document.getElementById("sens-matrix").innerHTML = sHtml;
}}

function renderMlopsTab(rows) {{
  document.getElementById("bench-body").innerHTML = DATA.benchmark.map((b, i) => `
    <tr>
      <td><strong>${{b.model}}</strong> ${{i===0?'<span class="pill pill-ok">Campeón</span>':''}}</td>
      <td class="num">${{Number(b.roc_auc).toFixed(4)}}</td>
      <td class="num">${{Number(b.pr_auc).toFixed(4)}}</td>
      <td class="num">${{Number(b.brier_score).toFixed(4)}}</td>
      <td class="num">${{Number(b.ece).toFixed(4)}}</td>
      <td class="num">${{Number(b.inference_ms_per_1k).toFixed(1)}}</td>
    </tr>
  `).join("");

  document.getElementById("drift-bars").innerHTML = DATA.drift.map(d => {{
    const pct = Math.min(100, (d.psi / 0.25) * 100);
    const pill = d.psi < 0.10 ? "pill-ok" : d.psi < 0.25 ? "pill-warn" : "pill-risk";
    return `<div class="bar-row">
      <div class="bar-head">
        <span><strong>${{d.feature_or_score}}</strong> <span class="pill ${{pill}}">${{d.odysseus_status}}</span></span>
        <span>PSI: <strong>${{d.psi.toFixed(4)}}</strong> · KS: ${{d.ks_statistic.toFixed(4)}}</span>
      </div>
      <div class="bar-track"><div class="bar-fill" style="width:${{Math.max(4, pct)}}%;background:${{d.psi<0.1?'var(--emerald)':'var(--amber)'}};"></div></div>
    </div>`;
  }}).join("");

  const contracts = ["Month-to-month", "One year", "Two year"];
  const tiers = [
    ["Confident Retain", "var(--emerald)"],
    ["Uncertain / Review", "var(--amber)"],
    ["Confident Churn", "var(--rose)"]
  ];
  document.getElementById("conformal-bars").innerHTML = contracts.map(ct => {{
    const sub = rows.filter(r => r.ct === ct);
    const n = Math.max(sub.length, 1);
    const segs = tiers.map(([t, col]) => {{
      const cnt = sub.filter(r => r.cf === t).length;
      const pct = (cnt / n) * 100;
      return `<div style="width:${{pct}}%;background:${{col}};height:100%;" title="${{t}}: ${{cnt}} (${{pct.toFixed(1)}}%)"></div>`;
    }}).join("");
    const unc = sub.filter(r => r.cf === "Uncertain / Review").length;
    return `<div class="bar-row">
      <div class="bar-head">
        <span><strong>${{ct}}</strong> (n=${{sub.length}})</span>
        <span>Revisión HITL (Uncertain): <strong>${{((unc/n)*100).toFixed(1)}}%</strong></span>
      </div>
      <div class="bar-track" style="display:flex;height:14px;">${{segs}}</div>
    </div>`;
  }}).join("") + `<div style="display:flex;gap:14px;font-size:.76rem;color:var(--muted);margin-top:8px;">
    <span><span class="pill pill-ok">■</span> Confident Retain</span>
    <span><span class="pill pill-warn">■</span> Uncertain / Review (HITL)</span>
    <span><span class="pill pill-risk">■</span> Confident Churn</span>
  </div>`;
}}

function refreshAll() {{
  const rows = getFiltered();
  renderKPIs(rows);
  renderBudgetSim(rows);
  renderTopCustomers(rows);
  renderRiskTab(rows);
  renderPrescriptiveTab(rows);
  renderMlopsTab(rows);
}}

// Events
initFilters();
renderPolicies();
refreshAll();

["f-contract", "f-internet", "f-tenure", "f-conformal", "cf-lever-select"].forEach(id =>
  document.getElementById(id).addEventListener("change", refreshAll)
);
document.getElementById("budget-slider").addEventListener("input", () => renderBudgetSim(getFiltered()));
document.getElementById("btn-reset").addEventListener("click", () => {{
  ["f-contract", "f-internet", "f-tenure", "f-conformal"].forEach(id => document.getElementById(id).value = "ALL");
  document.getElementById("budget-slider").value = 15000;
  refreshAll();
}});

document.querySelectorAll(".tab").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  }});
}});
</script>
</body>
</html>
"""


def build_standalone_dashboard(
    powerbi_dir: Path = POWERBI_DIR,
    output_path: Path = DEFAULT_DASHBOARD_PATH,
    sync_github_pages: bool | None = None,
) -> Path:
    """Generate the self-contained interactive HTML dashboard and return its path.

    When writing to the default report path (or `sync_github_pages=True`),
    also mirrors the bundle to `docs/index.html` for 1-click GitHub Pages hosting.
    """
    payload = _load_dashboard_payload(powerbi_dir=powerbi_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    html = _render_html(payload)
    output_path.write_text(html, encoding="utf-8")

    should_sync = (output_path == DEFAULT_DASHBOARD_PATH) if sync_github_pages is None else sync_github_pages
    if should_sync:
        GITHUB_PAGES_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        GITHUB_PAGES_INDEX_PATH.write_text(html, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    out = build_standalone_dashboard()
    print(f"Dashboard generated: {out} ({out.stat().st_size / 1024:.1f} KB)")
