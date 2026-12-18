"""Optional native Windows desktop GUI for X-Ray Triage, Calibrated.

This is an additive desktop front end. It does not edit or replace streamlit_app.py
or any file under src/triage. It imports the existing preprocessing and predictor.

Run from the project folder:
    python desktop_gui.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk


def get_resource_root() -> Path:
    """Return project resources in source mode or PyInstaller one-folder mode."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


ROOT = get_resource_root()
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from triage.predictor import Predictor, overlay  # noqa: E402
from triage.preprocess import prepare  # noqa: E402


APP_NAME = "X-Ray Triage, Calibrated"
DEVELOPER = "Rohit Ekka"
DEVELOPER_EMAIL = "rekka936@gmail.com"
MODEL_DEFAULT = ROOT / "artifacts" / "triage.onnx"
CALIBRATION_FILE = ROOT / "artifacts" / "calibration.json"
METRICS_FILE = ROOT / "artifacts" / "metrics.json"
EXAMPLES_DIR = ROOT / "app" / "examples"
EXAMPLES_FILE = EXAMPLES_DIR / "examples.json"
LIMITS_FILE = ROOT / "app" / "limits.md"
DOCS_DIR = ROOT / "docs"

# A restrained medical-software palette with high-contrast controls.
BG = "#0B1220"
PANEL = "#111C2F"
PANEL_ALT = "#16243A"
BORDER = "#263852"
TEXT = "#EAF2FF"
MUTED = "#9DB0C9"
ACCENT = "#35C6D5"
ACCENT_DARK = "#173C50"
PURPLE = "#8B7CFF"
GREEN = "#45C58A"
AMBER = "#F2B84B"
RED = "#F07878"


def get_model_status(model_path: str | Path, calibration_path: str | Path) -> tuple[bool, str]:
    """Check whether the selected ONNX model and calibration file can be used."""
    model = Path(model_path)
    calibration = Path(calibration_path)
    if not model.is_file():
        return False, f"Model not found: {model}"
    try:
        if model.stat().st_size <= 0:
            return False, f"Model file is empty (0 bytes): {model.name}"
    except OSError as exc:
        return False, f"Cannot read model file: {exc}"
    if not calibration.is_file():
        return False, f"Calibration file not found: {calibration}"
    try:
        config = json.loads(calibration.read_text(encoding="utf-8"))
        for key in ("temperature", "band_lo", "band_hi"):
            if key not in config:
                return False, f"Calibration file is missing '{key}'."
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"Calibration file cannot be read: {exc}"
    return True, f"Ready · {model.name} · {model.stat().st_size / (1024 * 1024):.1f} MB"


def _pil_png_bytes(image: Image.Image) -> bytes:
    from io import BytesIO

    stream = BytesIO()
    image.convert("RGB").save(stream, format="PNG")
    stream.seek(0)
    return stream


def build_pdf_report(
    output_path: str | Path,
    *,
    source_image: Image.Image,
    model_image: Image.Image,
    heatmap_image: Image.Image,
    result,
    source_name: str,
    model_name: str,
    calibration_temperature: Optional[float] = None,
) -> Path:
    """Create a PDF report without changing or storing the source image elsewhere."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER, TA_LEFT
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            Image as ReportImage,
            KeepTogether,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError as exc:  # pragma: no cover - exercised on incomplete installs
        raise RuntimeError("PDF support is not installed. Run build_windows_gui.bat or install requirements-desktop.txt.") from exc

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitleCustom", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=19, leading=23, textColor=colors.HexColor("#12304A"), alignment=TA_LEFT,
        spaceAfter=3 * mm,
    ))
    styles.add(ParagraphStyle(
        name="ReportSub", parent=styles["Normal"], fontSize=9, leading=13,
        textColor=colors.HexColor("#536579"), spaceAfter=4 * mm,
    ))
    styles.add(ParagraphStyle(
        name="SectionCustom", parent=styles["Heading2"], fontSize=11, leading=14,
        textColor=colors.HexColor("#173C50"), spaceBefore=4 * mm, spaceAfter=2 * mm,
    ))
    styles.add(ParagraphStyle(
        name="BodyCustom", parent=styles["BodyText"], fontSize=8.5, leading=12,
        textColor=colors.HexColor("#25364A"), spaceAfter=2 * mm,
    ))
    styles.add(ParagraphStyle(
        name="DisclaimerCustom", parent=styles["BodyText"], fontSize=8, leading=11,
        textColor=colors.HexColor("#7A3B28"),
    ))

    band_colors = {
        "pneumonia": colors.HexColor("#A83E3E"),
        "normal": colors.HexColor("#18724D"),
        "unsure": colors.HexColor("#93620A"),
    }
    probability_text = f"{100 * float(result.prob):.1f}%"
    generated_at = datetime.now().astimezone().strftime("%d %b %Y, %I:%M:%S %p %Z")

    doc = SimpleDocTemplate(
        str(output), pagesize=A4,
        rightMargin=17 * mm, leftMargin=17 * mm,
        topMargin=16 * mm, bottomMargin=18 * mm,
        title="Chest X-ray Triage Report", author=f"{DEVELOPER} ({DEVELOPER_EMAIL})",
    )

    story = [
        Paragraph("Chest X-ray Analysis Report", styles["ReportTitleCustom"]),
        Paragraph(
            f"{APP_NAME} &nbsp; | &nbsp; Generated {generated_at}<br/>"
            f"Developer: {DEVELOPER} &nbsp; | &nbsp; {DEVELOPER_EMAIL}",
            styles["ReportSub"],
        ),
    ]

    result_table = Table([
        [Paragraph("PREDICTION", styles["BodyCustom"]), Paragraph("CALIBRATED PNEUMONIA PROBABILITY", styles["BodyCustom"])],
        [Paragraph(f'<font color="{band_colors.get(result.band, colors.black).hexval()}"><b>{result.label}</b></font>', styles["BodyCustom"]),
         Paragraph(f"<b>{probability_text}</b>", styles["BodyCustom"])],
    ], colWidths=[82 * mm, 82 * mm])
    result_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F0F6FA")),
        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#C8D8E5")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D7E2EA")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story += [result_table, Spacer(1, 3 * mm)]
    story.append(Paragraph("Image review", styles["SectionCustom"]))

    img_width = 51 * mm
    img_height = 55 * mm
    source_flowable = ReportImage(_pil_png_bytes(source_image), width=img_width, height=img_height, kind="proportional")
    model_flowable = ReportImage(_pil_png_bytes(model_image), width=img_width, height=img_height, kind="proportional")
    overlay_flowable = ReportImage(_pil_png_bytes(heatmap_image), width=img_width, height=img_height, kind="proportional")
    image_table = Table([
        [source_flowable, model_flowable, overlay_flowable],
        [
            Paragraph("Uploaded chest X-ray", styles["BodyCustom"]),
            Paragraph("128 x 128 grayscale input", styles["BodyCustom"]),
            Paragraph("Model activation overlay", styles["BodyCustom"]),
        ],
    ], colWidths=[56 * mm, 56 * mm, 56 * mm])
    image_table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(image_table)

    story.append(Paragraph("Analysis details", styles["SectionCustom"]))
    detail_rows = [
        ["Source image", source_name],
        ["Model file", model_name],
        ["Raw model logit", f"{float(result.logit):.4f}"],
        ["Calibration temperature", f"{float(calibration_temperature):.4f}" if calibration_temperature is not None else "See calibration file"],
        ["Triage band", str(result.band).capitalize()],
        ["Input preprocessing", "Center crop | grayscale | 128 x 128 pixels"],
    ]
    detail_table = Table(detail_rows, colWidths=[48 * mm, 118 * mm])
    detail_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F0F6FA")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D7E2EA")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#25364A")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(detail_table)
    story.append(Paragraph("Important safety information", styles["SectionCustom"]))
    story.append(Paragraph(
        "Research demo only - not a medical device. This software has not been cleared, validated, "
        "or tested in a clinic. Never use this result to diagnose pneumonia or to rule it out. "
        "The model has limited training data and may be wrong, including confidently wrong. "
        "A heatmap is a coarse visual hint, not a clinical explanation. Seek assessment from a qualified radiologist.",
        styles["DisclaimerCustom"],
    ))
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph(
        "Privacy: the application processes the selected image in memory. This report is created only "
        "because the user explicitly chose to save or print it.",
        styles["BodyCustom"],
    ))

    def draw_footer(canvas, document):
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#D4E0E9"))
        canvas.line(17 * mm, 14 * mm, A4[0] - 17 * mm, 14 * mm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(colors.HexColor("#66788A"))
        canvas.drawString(17 * mm, 9 * mm, f"Developer: {DEVELOPER} | {DEVELOPER_EMAIL}")
        canvas.drawRightString(A4[0] - 17 * mm, 9 * mm, f"Page {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)
    return output


class DesktopApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(f"{APP_NAME} · Desktop")
        self.root.geometry("1240x820")
        self.root.minsize(1050, 700)
        self.root.configure(bg=BG)

        self.model_path = MODEL_DEFAULT
        self.predictor: Optional[Predictor] = None
        self.predictor_model_path: Optional[Path] = None
        self.current_image: Optional[Image.Image] = None
        self.current_source_name = ""
        self.current_truth: Optional[str] = None
        self.current_result = None
        self.current_gray_image: Optional[Image.Image] = None
        self.current_overlay_image: Optional[Image.Image] = None
        self._photo_refs: dict[str, ImageTk.PhotoImage] = {}
        self._model_status_text = tk.StringVar(value="Checking model...")
        self._example_names: list[str] = []
        self._example_lookup: dict[str, dict] = {}

        self._configure_styles()
        self._load_examples()
        self._build_shell()
        self.show_page("analyze")
        self.refresh_model_status()

    def _configure_styles(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TCombobox", fieldbackground=PANEL_ALT, background=PANEL_ALT, foreground=TEXT, arrowcolor=TEXT)
        style.map("TCombobox", fieldbackground=[("readonly", PANEL_ALT)], foreground=[("readonly", TEXT)])
        style.configure("Horizontal.TProgressbar", troughcolor=PANEL_ALT, background=ACCENT)

    def _load_examples(self):
        try:
            payload = json.loads(EXAMPLES_FILE.read_text(encoding="utf-8"))
            items = payload.get("examples", [])
            for item in items:
                title = str(item.get("title", item.get("file", "Example")))
                self._example_names.append(title)
                self._example_lookup[title] = item
        except (OSError, json.JSONDecodeError, AttributeError):
            self._example_names = []
            self._example_lookup = {}

    def _build_shell(self):
        shell = tk.Frame(self.root, bg=BG)
        shell.pack(fill="both", expand=True)

        header = tk.Frame(shell, bg=PANEL, height=76, highlightbackground=BORDER, highlightthickness=1)
        header.pack(side="top", fill="x")
        header.pack_propagate(False)
        brand = tk.Frame(header, bg=PANEL)
        brand.pack(side="left", padx=24, pady=12)
        tk.Label(brand, text="XRAY  /  TRIAGE", bg=PANEL, fg=TEXT, font=("Segoe UI", 17, "bold")).pack(anchor="w")
        tk.Label(brand, text="CALIBRATED CHEST X-RAY RESEARCH TOOL", bg=PANEL, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", pady=(2, 0))
        right = tk.Frame(header, bg=PANEL)
        right.pack(side="right", padx=24, pady=14)
        tk.Label(right, text=f"Developer  {DEVELOPER}", bg=PANEL, fg=TEXT, font=("Segoe UI", 9, "bold")).pack(anchor="e")
        tk.Label(right, text=DEVELOPER_EMAIL, bg=PANEL, fg=ACCENT, font=("Segoe UI", 9)).pack(anchor="e")

        body = tk.Frame(shell, bg=BG)
        body.pack(fill="both", expand=True)
        self.sidebar = tk.Frame(body, bg=PANEL, width=220, highlightbackground=BORDER, highlightthickness=1)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)
        tk.Label(self.sidebar, text="WORKSPACE", bg=PANEL, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=20, pady=(25, 12))
        self.nav_buttons = {}
        for key, label in [
            ("analyze", "Analyze X-ray"),
            ("reliability", "Reliability"),
            ("limits", "Limits & Privacy"),
            ("about", "About"),
        ]:
            btn = tk.Button(
                self.sidebar, text=f"  {label}", command=lambda page=key: self.show_page(page),
                anchor="w", relief="flat", bd=0, padx=15, pady=12,
                bg=PANEL, fg=MUTED, activebackground=ACCENT_DARK, activeforeground=TEXT,
                font=("Segoe UI", 10, "bold"), cursor="hand2",
            )
            btn.pack(fill="x", padx=10, pady=2)
            self.nav_buttons[key] = btn

        tk.Frame(self.sidebar, bg=BORDER, height=1).pack(fill="x", padx=18, pady=(24, 15))
        tk.Label(self.sidebar, text="MODEL STATUS", bg=PANEL, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=20)
        self.sidebar_model_status = tk.Label(
            self.sidebar, textvariable=self._model_status_text, bg=PANEL, fg=AMBER,
            justify="left", wraplength=180, font=("Segoe UI", 8),
        )
        self.sidebar_model_status.pack(anchor="w", padx=20, pady=(8, 8))
        tk.Button(
            self.sidebar, text="Choose ONNX model", command=self.choose_model,
            relief="flat", bd=0, bg=ACCENT_DARK, fg=TEXT, activebackground=ACCENT,
            activeforeground=BG, padx=10, pady=8, font=("Segoe UI", 8, "bold"), cursor="hand2",
        ).pack(fill="x", padx=16, pady=(0, 4))
        tk.Button(
            self.sidebar, text="Refresh status", command=self.refresh_model_status,
            relief="flat", bd=0, bg=PANEL_ALT, fg=MUTED, activebackground=BORDER,
            padx=10, pady=7, font=("Segoe UI", 8), cursor="hand2",
        ).pack(fill="x", padx=16)
        tk.Label(
            self.sidebar, text="Research demo only.\nNot for clinical diagnosis.",
            bg=PANEL, fg=AMBER, justify="left", font=("Segoe UI", 8, "bold"),
        ).pack(side="bottom", anchor="w", padx=20, pady=22)

        self.page_host = tk.Frame(body, bg=BG)
        self.page_host.pack(side="left", fill="both", expand=True, padx=22, pady=20)

    def _clear_page(self):
        for child in self.page_host.winfo_children():
            child.destroy()

    def _card(self, parent, title: str, subtitle: str | None = None):
        frame = tk.Frame(parent, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        head = tk.Frame(frame, bg=PANEL)
        head.pack(fill="x", padx=17, pady=(15, 7))
        tk.Label(head, text=title, bg=PANEL, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        if subtitle:
            tk.Label(head, text=subtitle, bg=PANEL, fg=MUTED, font=("Segoe UI", 8), wraplength=460, justify="left").pack(anchor="w", pady=(3, 0))
        return frame

    def _button(self, parent, text, command, *, primary=False, state="normal"):
        return tk.Button(
            parent, text=text, command=command, state=state,
            relief="flat", bd=0, padx=13, pady=9, cursor="hand2",
            bg=ACCENT if primary else PANEL_ALT,
            fg=BG if primary else TEXT,
            activebackground="#63D7E1" if primary else BORDER,
            activeforeground=BG if primary else TEXT,
            disabledforeground="#60758D",
            font=("Segoe UI", 9, "bold"),
        )

    def show_page(self, page: str):
        for key, button in self.nav_buttons.items():
            button.configure(bg=ACCENT_DARK if key == page else PANEL, fg=TEXT if key == page else MUTED)
        self._clear_page()
        if page == "analyze":
            self._build_analyze_page()
        elif page == "reliability":
            self._build_reliability_page()
        elif page == "limits":
            self._build_limits_page()
        else:
            self._build_about_page()

    def _build_analyze_page(self):
        intro = tk.Frame(self.page_host, bg=BG)
        intro.pack(fill="x", pady=(0, 14))
        tk.Label(intro, text="Chest X-ray analysis", bg=BG, fg=TEXT, font=("Segoe UI", 21, "bold")).pack(anchor="w")
        tk.Label(
            intro, text="Upload an image or choose a bundled example. The existing 128 × 128 grayscale preprocessing and ONNX predictor are reused.",
            bg=BG, fg=MUTED, font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(4, 0))

        content = tk.Frame(self.page_host, bg=BG)
        content.pack(fill="both", expand=True)
        content.grid_columnconfigure(0, weight=4, minsize=360)
        content.grid_columnconfigure(1, weight=6, minsize=500)
        content.grid_rowconfigure(0, weight=1)

        left = self._card(content, "IMAGE INPUT", "PNG or JPEG chest X-ray · frontal view preferred")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        right = self._card(content, "PREDICTION RESULT", "Your result and visual review appear here after analysis")
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))

        controls = tk.Frame(left, bg=PANEL)
        controls.pack(fill="x", padx=17, pady=(4, 8))
        self._button(controls, "＋  Add X-ray image", self.choose_image, primary=True).pack(side="left")
        self._button(controls, "Clear", self.clear_image).pack(side="left", padx=(8, 0))

        if self._example_names:
            tk.Label(left, text="OR SELECT A BUNDLED EXAMPLE", bg=PANEL, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=17, pady=(8, 4))
            self.example_var = tk.StringVar(value="Choose an example…")
            self.example_combo = ttk.Combobox(left, textvariable=self.example_var, values=self._example_names, state="readonly")
            self.example_combo.pack(fill="x", padx=17)
            self.example_combo.bind("<<ComboboxSelected>>", self._load_selected_example)

        tk.Label(left, text="IMAGE PREVIEW", bg=PANEL, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=17, pady=(15, 6))
        preview_area = tk.Frame(left, bg=PANEL_ALT, height=285, highlightbackground=BORDER, highlightthickness=1)
        preview_area.pack(fill="both", expand=True, padx=17)
        preview_area.pack_propagate(False)
        self.input_preview = tk.Label(preview_area, text="No image selected\n\nClick ‘Add X-ray image’ to browse", bg=PANEL_ALT, fg=MUTED, font=("Segoe UI", 10), justify="center")
        self.input_preview.pack(fill="both", expand=True)
        self.input_meta = tk.Label(left, text="Supported formats: PNG, JPG, JPEG", bg=PANEL, fg=MUTED, font=("Segoe UI", 8))
        self.input_meta.pack(anchor="w", padx=17, pady=(8, 7))

        action_row = tk.Frame(left, bg=PANEL)
        action_row.pack(fill="x", padx=17, pady=(5, 16))
        self.analyze_button = self._button(action_row, "Analyze image", self.analyze, primary=True, state="disabled")
        self.analyze_button.pack(side="left")
        self.model_hint = tk.Label(action_row, text="Model file is not ready", bg=PANEL, fg=AMBER, font=("Segoe UI", 8), wraplength=165, justify="left")
        self.model_hint.pack(side="left", padx=(11, 0))

        result_summary = tk.Frame(right, bg=PANEL_ALT, highlightbackground=BORDER, highlightthickness=1)
        result_summary.pack(fill="x", padx=17, pady=(4, 12))
        self.result_title = tk.Label(result_summary, text="Waiting for an image", bg=PANEL_ALT, fg=TEXT, font=("Segoe UI", 14, "bold"))
        self.result_title.pack(anchor="w", padx=14, pady=(12, 2))
        self.result_probability = tk.Label(result_summary, text="Calibrated pneumonia probability: —", bg=PANEL_ALT, fg=MUTED, font=("Segoe UI", 10))
        self.result_probability.pack(anchor="w", padx=14, pady=(0, 11))
        previews = tk.Frame(right, bg=PANEL)
        previews.pack(fill="both", expand=True, padx=17)
        previews.grid_columnconfigure(0, weight=1)
        previews.grid_columnconfigure(1, weight=1)
        self.gray_card = tk.Frame(previews, bg=PANEL_ALT, highlightbackground=BORDER, highlightthickness=1)
        self.gray_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.overlay_card = tk.Frame(previews, bg=PANEL_ALT, highlightbackground=BORDER, highlightthickness=1)
        self.overlay_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        tk.Label(self.gray_card, text="MODEL INPUT · 128 PX", bg=PANEL_ALT, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=10, pady=(10, 5))
        tk.Label(self.overlay_card, text="ACTIVATION OVERLAY", bg=PANEL_ALT, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=10, pady=(10, 5))
        self.gray_preview = tk.Label(self.gray_card, text="—", bg=PANEL_ALT, fg=MUTED, height=12)
        self.gray_preview.pack(fill="both", expand=True, padx=8, pady=6)
        self.overlay_preview = tk.Label(self.overlay_card, text="—", bg=PANEL_ALT, fg=MUTED, height=12)
        self.overlay_preview.pack(fill="both", expand=True, padx=8, pady=6)
        self.result_details = tk.Label(right, text="Details: —", bg=PANEL, fg=MUTED, font=("Segoe UI", 8), justify="left", anchor="w")
        self.result_details.pack(fill="x", padx=17, pady=(10, 4))
        self.truth_label = tk.Label(right, text="", bg=PANEL, fg=MUTED, font=("Segoe UI", 8), anchor="w")
        self.truth_label.pack(fill="x", padx=17)

        export_row = tk.Frame(right, bg=PANEL)
        export_row.pack(fill="x", padx=17, pady=(13, 10))
        self.save_pdf_button = self._button(export_row, "Save result as PDF", self.save_pdf, primary=True, state="disabled")
        self.save_pdf_button.pack(side="left")
        self.print_button = self._button(export_row, "Print report", self.print_report, state="disabled")
        self.print_button.pack(side="left", padx=(9, 0))
        tk.Label(right, text="Research demo only · Not a medical diagnosis", bg=PANEL, fg=AMBER, font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=17, pady=(0, 14))

        self._sync_model_controls()
        self._sync_result_controls()

    def refresh_model_status(self):
        ready, status = get_model_status(self.model_path, CALIBRATION_FILE)
        self._model_status_text.set(status)
        self.sidebar_model_status.configure(fg=GREEN if ready else AMBER)
        if hasattr(self, "model_hint") and self.model_hint.winfo_exists():
            self.model_hint.configure(text="Model ready" if ready else "Choose your trained ONNX model", fg=GREEN if ready else AMBER)
        if hasattr(self, "analyze_button") and self.analyze_button.winfo_exists():
            self._sync_model_controls()
        return ready

    def _sync_model_controls(self):
        ready, _ = get_model_status(self.model_path, CALIBRATION_FILE)
        has_image = self.current_image is not None
        if hasattr(self, "analyze_button") and self.analyze_button.winfo_exists():
            self.analyze_button.configure(state="normal" if ready and has_image else "disabled")
        if hasattr(self, "model_hint") and self.model_hint.winfo_exists():
            self.model_hint.configure(text="Model ready" if ready else "Model file not ready", fg=GREEN if ready else AMBER)

    def _sync_result_controls(self):
        state = "normal" if self.current_result is not None else "disabled"
        if hasattr(self, "save_pdf_button") and self.save_pdf_button.winfo_exists():
            self.save_pdf_button.configure(state=state)
        if hasattr(self, "print_button") and self.print_button.winfo_exists():
            self.print_button.configure(state=state)

    def choose_model(self):
        selected = filedialog.askopenfilename(
            title="Select trained ONNX model", filetypes=[("ONNX model", "*.onnx"), ("All files", "*.*")]
        )
        if not selected:
            return
        self.model_path = Path(selected)
        self.predictor = None
        self.predictor_model_path = None
        self.refresh_model_status()
        if self.current_image is not None:
            self._sync_model_controls()

    def choose_image(self):
        selected = filedialog.askopenfilename(
            title="Choose chest X-ray image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg"), ("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg")],
        )
        if selected:
            self.load_image(Path(selected), truth=None)

    def _load_selected_example(self, _event=None):
        title = self.example_var.get()
        item = self._example_lookup.get(title)
        if not item:
            return
        image_path = EXAMPLES_DIR / str(item.get("file", ""))
        try:
            self.load_image(image_path, truth=item.get("truth"))
        except Exception as exc:
            messagebox.showerror("Example could not be loaded", str(exc), parent=self.root)

    def load_image(self, path: Path, truth: Optional[str] = None):
        try:
            with Image.open(path) as opened:
                opened.load()
                image = opened.copy()
        except Exception as exc:
            messagebox.showerror("Image could not be opened", f"Please choose a valid PNG or JPEG image.\n\n{exc}", parent=self.root)
            return
        self.current_image = image
        self.current_source_name = path.name
        self.current_truth = str(truth) if truth is not None else None
        self.current_result = None
        self.current_gray_image = None
        self.current_overlay_image = None
        self.result_title.configure(text="Ready to analyze", fg=TEXT)
        self.result_probability.configure(text="Calibrated pneumonia probability: —", fg=MUTED)
        self.gray_preview.configure(image="", text="—")
        self.overlay_preview.configure(image="", text="—")
        self.result_details.configure(text="Details: analyze the image to view prediction details")
        self.truth_label.configure(text="")
        preview = self._fit_image(image, (330, 245))
        self._set_photo(self.input_preview, preview, "input")
        self.input_meta.configure(text=f"{path.name}  ·  {image.width} × {image.height} px", fg=MUTED)
        self._sync_model_controls()
        self._sync_result_controls()

    def clear_image(self):
        self.current_image = None
        self.current_source_name = ""
        self.current_truth = None
        self.current_result = None
        self.current_gray_image = None
        self.current_overlay_image = None
        self.input_preview.configure(image="", text="No image selected\n\nClick ‘Add X-ray image’ to browse")
        self.input_meta.configure(text="Supported formats: PNG, JPG, JPEG")
        self.result_title.configure(text="Waiting for an image", fg=TEXT)
        self.result_probability.configure(text="Calibrated pneumonia probability: —", fg=MUTED)
        self.gray_preview.configure(image="", text="—")
        self.overlay_preview.configure(image="", text="—")
        self.result_details.configure(text="Details: —")
        self.truth_label.configure(text="")
        self._sync_model_controls()
        self._sync_result_controls()

    @staticmethod
    def _fit_image(image: Image.Image, box: tuple[int, int]) -> Image.Image:
        preview = image.copy()
        preview.thumbnail(box, Image.Resampling.LANCZOS)
        return preview

    def _set_photo(self, label: tk.Label, image: Image.Image, key: str):
        photo = ImageTk.PhotoImage(image)
        self._photo_refs[key] = photo
        label.configure(image=photo, text="")

    def _load_predictor(self) -> Predictor:
        if self.predictor is not None and self.predictor_model_path == self.model_path:
            return self.predictor
        ready, status = get_model_status(self.model_path, CALIBRATION_FILE)
        if not ready:
            raise RuntimeError(status)
        predictor = Predictor.from_files(self.model_path, CALIBRATION_FILE)
        self.predictor = predictor
        self.predictor_model_path = self.model_path
        return predictor

    def analyze(self):
        if self.current_image is None:
            messagebox.showwarning("No image selected", "Add a chest X-ray image first.", parent=self.root)
            return
        try:
            self.root.configure(cursor="watch")
            self.root.update_idletasks()
            predictor = self._load_predictor()
            x = prepare(self.current_image)
            result = predictor.predict(x)
            gray = Image.fromarray(np.clip(x[0, 0] * 255.0, 0, 255).astype(np.uint8), mode="L")
            heat = Image.fromarray(overlay(x[0, 0], result.heatmap), mode="RGB")
            self.current_result = result
            self.current_gray_image = gray
            self.current_overlay_image = heat

            color = {"pneumonia": RED, "normal": GREEN, "unsure": AMBER}.get(result.band, TEXT)
            self.result_title.configure(text=result.label, fg=color)
            self.result_probability.configure(text=f"Calibrated pneumonia probability: {100 * result.prob:.1f}%", fg=color)
            self._set_photo(self.gray_preview, self._fit_image(gray, (260, 280)), "gray")
            self._set_photo(self.overlay_preview, self._fit_image(heat, (260, 280)), "overlay")
            self.result_details.configure(
                text=f"Raw logit: {result.logit:.4f}     Band: {result.band}     Model: {self.model_path.name}"
            )
            self.truth_label.configure(
                text=f"Bundled test example label: {self.current_truth}" if self.current_truth else "",
                fg=MUTED,
            )
            self._sync_result_controls()
        except Exception as exc:
            messagebox.showerror(
                "Analysis could not be completed",
                "The existing prediction pipeline could not load or run this model.\n\n"
                f"{exc}\n\nConfirm that your ONNX model matches the existing predictor interface "
                "(input name 'image'; outputs: logit and CAM heatmap).",
                parent=self.root,
            )
        finally:
            self.root.configure(cursor="")

    def _export_current_pdf(self, path: Path) -> Path:
        if not (self.current_image and self.current_result and self.current_gray_image and self.current_overlay_image):
            raise RuntimeError("Analyze an image before saving or printing a report.")
        return build_pdf_report(
            path,
            source_image=self.current_image,
            model_image=self.current_gray_image,
            heatmap_image=self.current_overlay_image,
            result=self.current_result,
            source_name=self.current_source_name,
            model_name=self.model_path.name,
            calibration_temperature=self.predictor.temperature if self.predictor is not None else None,
        )

    def save_pdf(self):
        path = filedialog.asksaveasfilename(
            title="Save analysis report as PDF",
            defaultextension=".pdf",
            initialfile=f"XRay_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            filetypes=[("PDF document", "*.pdf")],
        )
        if not path:
            return
        try:
            saved = self._export_current_pdf(Path(path))
            messagebox.showinfo("PDF saved", f"Report saved successfully:\n{saved}", parent=self.root)
        except Exception as exc:
            messagebox.showerror("PDF could not be saved", str(exc), parent=self.root)

    def print_report(self):
        try:
            fd, temp_path = tempfile.mkstemp(prefix="xray_report_", suffix=".pdf")
            os.close(fd)
            pdf_path = self._export_current_pdf(Path(temp_path))
            if os.name == "nt":
                try:
                    os.startfile(str(pdf_path), "print")  # type: ignore[attr-defined]
                    messagebox.showinfo("Print request sent", "The PDF was sent to the default PDF viewer/printer.", parent=self.root)
                except OSError:
                    os.startfile(str(pdf_path))  # type: ignore[attr-defined]
                    messagebox.showinfo("Print report", "The PDF has been opened. Use Ctrl+P in your PDF viewer to print.", parent=self.root)
            else:
                webbrowser.open(pdf_path.resolve().as_uri())
                messagebox.showinfo("Print report", "The PDF has been opened. Use your PDF viewer's Print command.", parent=self.root)
        except Exception as exc:
            messagebox.showerror("Print could not be prepared", str(exc), parent=self.root)

    def _build_reliability_page(self):
        self._page_heading("Reliability & evaluation", "The values below are read from the project's existing artifacts/metrics.json.")
        metrics = {}
        try:
            metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
        shipped = metrics.get("test", {}).get("shipped", {})
        headline = metrics.get("headline", {})
        cards = tk.Frame(self.page_host, bg=BG)
        cards.pack(fill="x", pady=(6, 14))
        values = [
            ("AUROC · test", f"{shipped.get('auroc', 0):.3f}" if shipped else "—"),
            ("Accuracy · test", f"{100 * shipped.get('accuracy', 0):.1f}%" if shipped else "—"),
            ("Calibration error", f"{shipped.get('ece', 0):.3f}" if shipped else "—"),
            ("Coverage", f"{100 * headline.get('coverage', 0):.1f}%" if headline else "—"),
        ]
        for title, value in values:
            card = tk.Frame(cards, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
            card.pack(side="left", fill="both", expand=True, padx=(0, 9))
            tk.Label(card, text=title.upper(), bg=PANEL, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=14, pady=(12, 4))
            tk.Label(card, text=value, bg=PANEL, fg=ACCENT, font=("Segoe UI", 19, "bold")).pack(anchor="w", padx=14, pady=(0, 12))
        if shipped:
            tk.Label(
                self.page_host,
                text=(f"Test split: AUROC {shipped['auroc']:.3f} · sensitivity {100 * shipped['sensitivity']:.1f}% · "
                      f"specificity {100 * shipped['specificity']:.1f}% · Brier score {shipped['brier']:.3f}. "
                      f"The bundled headline metrics are based on {headline.get('test_n', '—')} held-out images."),
                bg=BG, fg=MUTED, font=("Segoe UI", 9), wraplength=900, justify="left",
            ).pack(anchor="w", pady=(0, 13))
        else:
            tk.Label(self.page_host, text="Evaluation metrics are not available in this package.", bg=BG, fg=MUTED).pack(anchor="w")
        for filename, caption in [
            ("reliability.png", "Reliability diagram · test set"),
            ("coverage.png", "Coverage versus accuracy · test set"),
        ]:
            image_path = DOCS_DIR / filename
            if image_path.exists():
                holder = self._card(self.page_host, caption)
                holder.pack(fill="x", pady=(0, 12))
                try:
                    with Image.open(image_path) as img:
                        preview = self._fit_image(img, (820, 310))
                    label = tk.Label(holder, bg=PANEL)
                    label.pack(padx=15, pady=(0, 14), anchor="w")
                    self._set_photo(label, preview, f"metric_{filename}")
                except Exception:
                    pass
        disclaimer = tk.Label(
            self.page_host,
            text="These are historical evaluation metrics from the bundled project artifacts, not a guarantee of performance on a new image, patient, hospital, scanner, or population.",
            bg=BG, fg=AMBER, font=("Segoe UI", 9, "bold"), wraplength=900, justify="left",
        )
        disclaimer.pack(anchor="w", pady=6)

    def _page_heading(self, title: str, subtitle: str):
        tk.Label(self.page_host, text=title, bg=BG, fg=TEXT, font=("Segoe UI", 21, "bold")).pack(anchor="w")
        tk.Label(self.page_host, text=subtitle, bg=BG, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w", pady=(4, 14))

    def _build_limits_page(self):
        self._page_heading("Limits, data & privacy", "This section displays the limitations and source information shipped with the original tool.")
        card = tk.Frame(self.page_host, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="both", expand=True)
        text = tk.Text(
            card, wrap="word", bg=PANEL, fg=TEXT, insertbackground=TEXT,
            relief="flat", borderwidth=0, padx=20, pady=18,
            font=("Segoe UI", 10), spacing1=2, spacing3=7,
        )
        scroll = ttk.Scrollbar(card, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y", padx=(0, 6), pady=8)
        text.pack(side="left", fill="both", expand=True)
        try:
            content = LIMITS_FILE.read_text(encoding="utf-8")
        except OSError:
            content = "The original app/limits.md file was not found in this package."
        text.insert("1.0", content)
        text.configure(state="disabled")

    def _build_about_page(self):
        self._page_heading("About this software", "A separate desktop interface for the existing X-Ray Triage project.")
        card = tk.Frame(self.page_host, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="x", pady=(4, 14))
        tk.Label(card, text=APP_NAME, bg=PANEL, fg=TEXT, font=("Segoe UI", 17, "bold")).pack(anchor="w", padx=20, pady=(18, 4))
        tk.Label(card, text="Desktop GUI add-on · Existing Streamlit app and src/triage backend remain unchanged.", bg=PANEL, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w", padx=20, pady=(0, 17))
        tk.Label(card, text="DEVELOPER", bg=PANEL, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=20)
        tk.Label(card, text=DEVELOPER, bg=PANEL, fg=TEXT, font=("Segoe UI", 13, "bold")).pack(anchor="w", padx=20, pady=(3, 1))
        tk.Label(card, text=DEVELOPER_EMAIL, bg=PANEL, fg=ACCENT, font=("Segoe UI", 10)).pack(anchor="w", padx=20, pady=(0, 18))

        model_card = tk.Frame(self.page_host, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        model_card.pack(fill="x", pady=(0, 14))
        tk.Label(model_card, text="MODEL CONNECTION", bg=PANEL, fg=TEXT, font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=18, pady=(14, 5))
        tk.Label(
            model_card,
            text="Select your trained ONNX file from the sidebar. The existing predictor expects an input named 'image' and two outputs: the pneumonia logit and a class activation map. The selected calibration.json must correspond to that model.",
            bg=PANEL, fg=MUTED, wraplength=850, justify="left", font=("Segoe UI", 9),
        ).pack(anchor="w", padx=18, pady=(0, 14))
        tk.Label(
            self.page_host,
            text="Safety: this research demo is not a medical device and must not be used to diagnose or rule out pneumonia.",
            bg=BG, fg=AMBER, font=("Segoe UI", 9, "bold"), wraplength=900, justify="left",
        ).pack(anchor="w", pady=5)


def main():
    root = tk.Tk()
    DesktopApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
