"""Regression tests for the additive desktop GUI helpers (no Tk window required)."""
from pathlib import Path

import numpy as np
from PIL import Image

from desktop_gui import build_pdf_report, get_model_status
from triage.predictor import Predictor, overlay
from triage.preprocess import prepare
from triage.stub import STUB_CONFIG, StubSession


def test_model_status_flags_zero_byte_placeholder(tmp_path):
    model = tmp_path / "triage.onnx"
    model.write_bytes(b"")
    calibration = tmp_path / "calibration.json"
    calibration.write_text('{"temperature": 1.0, "band_lo": 0.2, "band_hi": 0.8}')

    ready, message = get_model_status(model, calibration)

    assert ready is False
    assert "empty" in message.lower()


def test_model_status_accepts_nonempty_model_file_and_valid_config(tmp_path):
    model = tmp_path / "triage.onnx"
    model.write_bytes(b"placeholder test bytes")
    calibration = tmp_path / "calibration.json"
    calibration.write_text('{"temperature": 1.0, "band_lo": 0.2, "band_hi": 0.8}')

    ready, message = get_model_status(model, calibration)

    assert ready is True
    assert "Ready" in message


def test_pdf_report_is_created_from_existing_predictor_result(tmp_path):
    image = Image.fromarray(
        (np.random.default_rng(7).random((180, 150)) * 255).astype(np.uint8),
        mode="L",
    )
    x = prepare(image)
    predictor = Predictor(StubSession(), STUB_CONFIG)
    result = predictor.predict(x)
    gray = Image.fromarray((x[0, 0] * 255).astype(np.uint8), mode="L")
    activation = Image.fromarray(overlay(x[0, 0], result.heatmap), mode="RGB")
    destination = tmp_path / "analysis.pdf"

    created = build_pdf_report(
        destination,
        source_image=image,
        model_image=gray,
        heatmap_image=activation,
        result=result,
        source_name="sample.png",
        model_name="triage.onnx",
    )

    assert created == destination
    assert destination.is_file()
    assert destination.read_bytes().startswith(b"%PDF")
    assert destination.stat().st_size > 1500
