"""Executive MP4 video showcase generator for Churn Prescriptive Analytics.

Renders a 1280x720 HD, 24fps H.264 MP4 presentation combining project KPIs,
3-Act CoNVO storytelling, smooth crossfade transitions, animated progress bar,
and the real editorial figures from `reports/figures/`.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import PROJECT_ROOT, REPORTS_FIGURES_DIR

VIDEO_DIR = PROJECT_ROOT / "reports" / "video"
DEFAULT_VIDEO_PATH = VIDEO_DIR / "churn_prescriptive_executive_showcase.mp4"

WIDTH = 1280
HEIGHT = 720
FPS = 24

# Executive dark-slate palette matching the HTML dashboard
BG_TOP = np.array([11, 17, 32], dtype=np.float32)
BG_BOT = np.array([23, 37, 84], dtype=np.float32)
ACCENT = (56, 189, 248)
EMERALD = (16, 185, 129)
AMBER = (245, 158, 11)
TEXT_MAIN = (248, 250, 252)
TEXT_MUTED = (148, 163, 184)
CARD_BG = (17, 24, 39)
CARD_BORDER = (51, 65, 85)


@dataclass(frozen=True)
class SceneSpec:
    """Configuration for a single narrative slide in the executive video."""

    act_tag: str
    title: str
    subtitle: str
    bullets: tuple[str, ...]
    kpis: tuple[tuple[str, str], ...]
    figure_name: str | None = None
    duration_sec: float = 8.5


SCENES: tuple[SceneSpec, ...] = (
    SceneSpec(
        act_tag="PORTADA · DECISION SCIENCE & MLOPS",
        title="Customer Churn & Profitable Retention",
        subtitle=(
            "De la prediccion de abandono a la optimizacion prescriptiva de CLV "
            "(Vaughan Cap. 3 y 4 + Estandar Odysseus)"
        ),
        bullets=(
            "Arquitectura en 3 capas: Descriptiva/Inferencial -> Predictiva Calibrada -> Prescriptiva.",
            "6 palancas fisicas y conductuales con NO_ACTION explicito cuando intervenir destruye margen.",
            "Sistema reproducible con uv, 5 notebooks, FastAPI + Podman, Power BI y Dashboard HTML.",
        ),
        kpis=(
            ("Beneficio Neto", "$45,691"),
            ("Uplift vs Naive", "+107.0%"),
            ("ROC-AUC Test", "0.8500"),
            ("ROI Prescriptivo", "294.9%"),
        ),
        figure_name=None,
        duration_sec=8.0,
    ),
    SceneSpec(
        act_tag="ACTO I · BUSINESS OBJECTIVES (POR QUE)",
        title="El Costo Oculto del Status Quo",
        subtitle="Partir del objetivo financiero (Hard KPI) hacia atras evita destruir margen.",
        bullets=(
            "7,043 clientes Telco: 26.54% de churn concentra el 30.50% del MRR ($139.1k/mes).",
            "Microsegmento critico (Mes-a-Mes + Fibra + E-Check): 60.37% de abandono.",
            "Hard KPI: Maximizar Beneficio Neto Esperado (Delta CLV - Costo), no bajar churn a ciegas.",
        ),
        kpis=(
            ("MRR en Riesgo", "$139.1k"),
            ("Churn Cola Critica", "60.37%"),
        ),
        figure_name="04_cohort_contract_risk_and_mrr_heatmap.png",
        duration_sec=8.5,
    ),
    SceneSpec(
        act_tag="CAPA 1 · ESTADISTICA INFERENCIAL (BH-FDR)",
        title="Drivers Estructurales con Rigor Estadistico",
        subtitle="Pruebas parametricas y no parametricas con correccion multiple Benjamini-Hochberg.",
        bullets=(
            "Top numericos: avg_charge_per_service (d = 0.97) y tenure (d = -0.85).",
            "Top categoricos: Contract (Chi2 = 1,185) y Fibra sin Soporte (Chi2 = 978).",
            "Diseno A/B Test Cap. 4: 1,814 clientes por brazo (poder 80%, alpha = 0.05).",
        ),
        kpis=(
            ("Efecto Precio/Srv", "d = 0.97"),
            ("A/B Sample/Brazo", "1,814"),
        ),
        figure_name="03_inferential_effect_sizes_and_spearman.png",
        duration_sec=8.5,
    ),
    SceneSpec(
        act_tag="CAPA 2 · MODELADO PREDICTIVO CALIBRADO",
        title="Probabilidades Reales sin Data Leakage",
        subtitle="Benchmarking 5-Fold CV de 8 familias + Calibracion Platt en validacion.",
        bullets=(
            "LogisticRegression + Feature Engineering supera a XGBoost/LightGBM con minimo overfit.",
            "Test intacto (Bootstrap 1,000x): ROC-AUC 0.8500, Brier 0.1334, ECE 0.0180.",
            "Latencia de inferencia ultrabaja: 19.8 ms por cada 1,000 clientes.",
        ),
        kpis=(
            ("ECE Calibracion", "0.0180"),
            ("Latencia / 1k", "19.8 ms"),
        ),
        figure_name="06_test_roc_pr_calibration_cm.png",
        duration_sec=8.5,
    ),
    SceneSpec(
        act_tag="ACTO II · CAPA PRESCRIPTIVA (VAUGHAN CAP. 4)",
        title="Personalizar Palancas Duplica el Beneficio",
        subtitle="Comparativa de politicas sobre la cohorte Test (1,409 clientes).",
        bullets=(
            "Prescriptiva personalizada: $45,691 netos vs $22,068 del Top-30% predictivo.",
            "Gasta 33.7% menos presupuesto dejando en NO_ACTION al 30.45% de la base.",
            "Con limite de $15,000 logra $45,545 netos (ROI 303.7% y -4.49 pp churn).",
        ),
        kpis=(
            ("Beneficio Neto", "$45,691"),
            ("Ahorro vs Naive", "-33.7%"),
        ),
        figure_name="08_prescriptive_policies_and_budget_frontier.png",
        duration_sec=9.0,
    ),
    SceneSpec(
        act_tag="MEJORAS SENIOR · CAUSALIDAD & SUPERVIVENCIA",
        title="Weibull MLE, Mondrian Conformal y AIPW",
        subtitle="Blindaje estadistico frente a sesgo de seleccion y mortalidad temprana.",
        bullets=(
            "Weibull MLE (k = 0.64 < 1): corrige +27.2% de subestimacion de CLV en 0-6m.",
            "Mondrian Conformal (alpha = 0.10): garantiza ~90% de cobertura en cada cohorte.",
            "Causalidad Doubly Robust (AIPW 5-Fold) con Test Placebo superado (+0.22 pp).",
        ),
        kpis=(
            ("Weibull k", "0.6400"),
            ("Cobertura Test", "91.06%"),
        ),
        figure_name="13_survival_mondrian_comparison.png",
        duration_sec=8.5,
    ),
    SceneSpec(
        act_tag="OPTIMIZACION EXACTA MILP & SENSIBILIDAD",
        title="Robustez Financiera y Gobernanza BI",
        subtitle="Programacion Entera Mixta (MILP) + Analisis Tornado OAT + Drift PSI.",
        bullets=(
            "Bajo $15k y 400 cupos operativos, MILP alcanza $44,487 netos (ROI 338.3%).",
            "Tornado OAT identifica CLV Horizon y Uplift Causal como drivers dominantes.",
            "Estabilidad total Train vs Test (Max PSI = 0.0151) exportada a Power BI y HTML.",
        ),
        kpis=(
            ("MILP ROI", "338.3%"),
            ("Max PSI Drift", "0.0151"),
        ),
        figure_name="12_sensitivity_tornado_and_milp.png",
        duration_sec=8.5,
    ),
    SceneSpec(
        act_tag="ACTO III · PRODUCCION MLOPS & CONTACTO",
        title="Listo para Produccion: CLI, API y Contenedor",
        subtitle="Ingenieria auditable end-to-end con estandar Senior MLOps.",
        bullets=(
            "CLI idempotente, API REST FastAPI + Pydantic V2 y Containerfile (Podman/Docker).",
            "Autor: Guillen Concepcion — Senior Data Scientist & MLOps Engineer.",
            "GitHub: github.com/GuillenConcepcion | Email: guillenconcepcion@gmail.com",
        ),
        kpis=(
            ("Modulos src/", "16"),
            ("Notebooks", "5"),
        ),
        figure_name="11_architecture_impact_roadmap.png",
        duration_sec=8.5,
    ),
)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load clean system sans-serif font on Windows/Linux with graceful fallback."""
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    """Word-wrap text to fit within `max_width` pixels."""
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if bbox[2] - bbox[0] <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _make_background() -> np.ndarray:
    """Create vertical gradient background array (H, W, 3) uint8."""
    y = np.linspace(0.0, 1.0, HEIGHT, dtype=np.float32)[:, None, None]
    grad = BG_TOP * (1.0 - y) + BG_BOT * y
    return np.broadcast_to(grad, (HEIGHT, WIDTH, 3)).astype(np.uint8).copy()


def _render_scene_frame(
    scene: SceneSpec,
    scene_idx: int,
    total_scenes: int,
    figures_dir: Path,
) -> np.ndarray:
    """Render a high-contrast 1280x720 executive slide as an RGB numpy array."""
    img = Image.fromarray(_make_background(), mode="RGB")
    draw = ImageDraw.Draw(img)

    f_tag = _load_font(16, bold=True)
    f_title = _load_font(36 if scene.figure_name else 48, bold=True)
    f_sub = _load_font(20 if scene.figure_name else 24, bold=False)
    f_bullet = _load_font(19 if scene.figure_name else 22, bold=False)
    f_kpi_lbl = _load_font(14, bold=True)
    f_kpi_val = _load_font(28 if scene.figure_name else 34, bold=True)
    f_footer = _load_font(14, bold=False)

    # Top accent bar & act pill
    draw.rectangle([0, 0, WIDTH, 6], fill=ACCENT)
    draw.rounded_rectangle([48, 28, 490, 60], radius=14, fill=CARD_BG, outline=ACCENT, width=1)
    draw.text((64, 35), scene.act_tag, font=f_tag, fill=ACCENT)

    # Slide counter
    counter_txt = f"{scene_idx + 1:02d} / {total_scenes:02d}"
    draw.text((WIDTH - 120, 35), counter_txt, font=f_tag, fill=TEXT_MUTED)

    if scene.figure_name is None:
        banner_path = figures_dir / "00_project_banner.png"
        if banner_path.exists():
            # Hero banner cover layout + 4 executive KPI cards underneath
            banner_box = (54, 72, WIDTH - 54, 516)
            draw.rounded_rectangle(
                banner_box, radius=16, fill=(13, 22, 44), outline=ACCENT, width=2
            )
            banner_img = Image.open(banner_path).convert("RGB")
            max_bw = (banner_box[2] - banner_box[0]) - 8
            max_bh = (banner_box[3] - banner_box[1]) - 8
            banner_img.thumbnail((max_bw, max_bh), Image.Resampling.LANCZOS)
            bx = banner_box[0] + (banner_box[2] - banner_box[0] - banner_img.width) // 2
            by = banner_box[1] + (banner_box[3] - banner_box[1] - banner_img.height) // 2
            img.paste(banner_img, (bx, by))

            y = 536
            card_w = (WIDTH - 108 - 3 * 20) // 4
            for idx, (lbl, val) in enumerate(scene.kpis):
                x0 = 54 + idx * (card_w + 20)
                draw.rounded_rectangle(
                    [x0, y, x0 + card_w, y + 106],
                    radius=14,
                    fill=CARD_BG,
                    outline=CARD_BORDER,
                    width=2,
                )
                draw.text((x0 + 18, y + 16), lbl.upper(), font=f_kpi_lbl, fill=TEXT_MUTED)
                col = EMERALD if idx in (0, 1) else ACCENT
                draw.text((x0 + 18, y + 46), val, font=f_kpi_val, fill=col)
        else:
            # Fallback full-bleed text cover layout
            y = 105
            for line in _wrap_text(draw, scene.title, f_title, WIDTH - 120):
                draw.text((54, y), line, font=f_title, fill=TEXT_MAIN)
                y += 58
            y += 8
            for line in _wrap_text(draw, scene.subtitle, f_sub, WIDTH - 140):
                draw.text((54, y), line, font=f_sub, fill=TEXT_MUTED)
                y += 32

            # 4 KPI cards
            y += 26
            card_w = (WIDTH - 108 - 3 * 20) // 4
            for idx, (lbl, val) in enumerate(scene.kpis):
                x0 = 54 + idx * (card_w + 20)
                draw.rounded_rectangle(
                    [x0, y, x0 + card_w, y + 106],
                    radius=14,
                    fill=CARD_BG,
                    outline=CARD_BORDER,
                    width=2,
                )
                draw.text((x0 + 18, y + 16), lbl.upper(), font=f_kpi_lbl, fill=TEXT_MUTED)
                col = EMERALD if idx in (0, 1) else ACCENT
                draw.text((x0 + 18, y + 46), val, font=f_kpi_val, fill=col)

            # Bullets box
            y += 136
            draw.rounded_rectangle(
                [54, y, WIDTH - 54, y + 170], radius=14, fill=CARD_BG, outline=CARD_BORDER, width=1
            )
            by = y + 22
            for b in scene.bullets:
                draw.ellipse([76, by + 9, 86, by + 19], fill=EMERALD)
                for line in _wrap_text(draw, b, f_bullet, WIDTH - 180):
                    draw.text((100, by), line, font=f_bullet, fill=TEXT_MAIN)
                    by += 28
                by += 10
    else:
        # Two-column layout: Left narrative + KPIs, Right editorial figure
        left_w = 500
        y = 82
        for line in _wrap_text(draw, scene.title, f_title, left_w):
            draw.text((48, y), line, font=f_title, fill=TEXT_MAIN)
            y += 44
        y += 8
        for line in _wrap_text(draw, scene.subtitle, f_sub, left_w):
            draw.text((48, y), line, font=f_sub, fill=TEXT_MUTED)
            y += 26

        # 2 KPI cards on left
        y += 20
        kpi_w = (left_w - 16) // 2
        for idx, (lbl, val) in enumerate(scene.kpis[:2]):
            x0 = 48 + idx * (kpi_w + 16)
            draw.rounded_rectangle(
                [x0, y, x0 + kpi_w, y + 88], radius=12, fill=CARD_BG, outline=CARD_BORDER, width=2
            )
            draw.text((x0 + 14, y + 12), lbl.upper(), font=f_kpi_lbl, fill=TEXT_MUTED)
            draw.text((x0 + 14, y + 38), val, font=f_kpi_val, fill=EMERALD if idx == 0 else ACCENT)

        # Narrative bullets
        y += 110
        for b in scene.bullets:
            draw.ellipse([52, y + 8, 60, y + 16], fill=AMBER)
            for line in _wrap_text(draw, b, f_bullet, left_w - 24):
                draw.text((72, y), line, font=f_bullet, fill=TEXT_MAIN)
                y += 25
            y += 12

        # Right figure frame
        fig_box = (574, 82, WIDTH - 44, HEIGHT - 56)
        draw.rounded_rectangle(fig_box, radius=14, fill=(255, 255, 255), outline=ACCENT, width=2)
        fig_path = figures_dir / scene.figure_name
        if fig_path.exists():
            fig_img = Image.open(fig_path).convert("RGB")
            max_w = (fig_box[2] - fig_box[0]) - 16
            max_h = (fig_box[3] - fig_box[1]) - 16
            fig_img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
            px = fig_box[0] + (fig_box[2] - fig_box[0] - fig_img.width) // 2
            py = fig_box[1] + (fig_box[3] - fig_box[1] - fig_img.height) // 2
            img.paste(fig_img, (px, py))

    # Footer
    draw.text(
        (48, HEIGHT - 36),
        "Guillen Concepcion · Senior Data Scientist & MLOps Engineer · Churn Prescriptive Analytics",
        font=f_footer,
        fill=TEXT_MUTED,
    )
    return np.asarray(img, dtype=np.uint8)


def _stamp_progress_bar(frame: np.ndarray, progress: float) -> np.ndarray:
    """Draw thin animated progress bar along the bottom edge."""
    out = frame.copy()
    bar_w = int(np.clip(progress, 0.0, 1.0) * WIDTH)
    out[HEIGHT - 6 : HEIGHT, :bar_w] = np.array(EMERALD, dtype=np.uint8)
    return out


def build_executive_video(
    figures_dir: Path = REPORTS_FIGURES_DIR,
    output_path: Path = DEFAULT_VIDEO_PATH,
    fps: int = FPS,
    crossfade_sec: float = 0.5,
) -> Path:
    """Render the full executive showcase MP4 video with smooth crossfades."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered_slides = [
        _render_scene_frame(scene, idx, len(SCENES), figures_dir)
        for idx, scene in enumerate(SCENES)
    ]

    xfade_frames = max(1, round(crossfade_sec * fps))
    scene_frame_counts = [max(xfade_frames + 1, round(s.duration_sec * fps)) for s in SCENES]
    total_frames = sum(scene_frame_counts) - xfade_frames * (len(SCENES) - 1)

    written = 0
    with imageio.get_writer(
        output_path,
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=16,
        output_params=["-profile:v", "main", "-level", "4.0", "-movflags", "+faststart", "-crf", "20"],
    ) as writer:
        for idx, slide in enumerate(rendered_slides):
            hold_frames = scene_frame_counts[idx] - (xfade_frames if idx < len(SCENES) - 1 else 0)
            for _ in range(hold_frames):
                writer.append_data(_stamp_progress_bar(slide, written / max(total_frames - 1, 1)))
                written += 1

            if idx < len(SCENES) - 1:
                next_slide = rendered_slides[idx + 1]
                for step in range(1, xfade_frames + 1):
                    alpha = step / (xfade_frames + 1)
                    blended = (
                        slide.astype(np.float32) * (1.0 - alpha)
                        + next_slide.astype(np.float32) * alpha
                    ).astype(np.uint8)
                    writer.append_data(
                        _stamp_progress_bar(blended, written / max(total_frames - 1, 1))
                    )
                    written += 1

    # Mux a silent AAC stereo track + faststart so LinkedIn / web players accept it universally
    tmp_path = output_path.with_suffix(".mux.mp4")
    mux_cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-i",
        str(output_path),
        "-f",
        "lavfi",
        "-i",
        "anullsrc=channel_layout=stereo:sample_rate=44100",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]
    res = subprocess.run(mux_cmd, capture_output=True, text=True, check=False)
    if res.returncode == 0 and tmp_path.exists():
        tmp_path.replace(output_path)

    return output_path


if __name__ == "__main__":
    out = build_executive_video()
    print(f"Executive video generated: {out} ({out.stat().st_size / (1024 * 1024):.2f} MB)")
