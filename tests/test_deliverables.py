"""Tests for standalone HTML dashboard and executive video generator deliverables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from churn_decision.api import create_app
from churn_decision.config import REPORTS_FIGURES_DIR
from churn_decision.dashboard import build_standalone_dashboard
from churn_decision.video_generator import HEIGHT, SCENES, WIDTH, _render_scene_frame


def test_build_standalone_dashboard(tmp_path: Path) -> None:
    out_file = tmp_path / "dashboard.html"
    generated = build_standalone_dashboard(output_path=out_file)
    assert generated.exists()
    content = generated.read_text(encoding="utf-8")
    assert "Odysseus Churn &amp; Profitable Retention" in content
    assert "const DATA =" in content
    assert "ANNUAL_CONTRACT_MIGRATION" in content
    assert "Guillén Concepción" in content


def test_fastapi_serves_dashboard_html() -> None:
    client = TestClient(create_app())
    resp = client.get("/dashboard")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Odysseus Churn &amp; Profitable Retention" in resp.text


def test_video_scene_frames_shape_and_dtype() -> None:
    for idx, scene in enumerate(SCENES):
        frame = _render_scene_frame(scene, idx, len(SCENES), REPORTS_FIGURES_DIR)
        assert isinstance(frame, np.ndarray)
        assert frame.shape == (HEIGHT, WIDTH, 3)
        assert frame.dtype == np.uint8
