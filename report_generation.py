"""Build downloadable PDF reports for plant image analyses."""

from __future__ import annotations

from datetime import datetime
from html import escape
from io import BytesIO
from typing import Any

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as PDFImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def build_analysis_pdf(
    image: PILImage.Image,
    analysis: dict[str, Any],
    advisory: dict[str, Any],
) -> bytes:
    predictions = analysis["predictions"]
    top_prediction = predictions[0]
    metrics = analysis["xai_metrics"]
    output = BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="Plant Disease XAI report",
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#1E4638"),
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportSection",
            parent=styles["Heading2"],
            textColor=colors.HexColor("#1E4638"),
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=15,
            spaceBefore=10,
            spaceAfter=5,
        )
    )
    styles["BodyText"].fontSize = 9
    styles["BodyText"].leading = 12

    story = [
        Paragraph("Plant Disease XAI", styles["ReportTitle"]),
        Paragraph(
            "Image analysis report · "
            + datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z"),
            styles["BodyText"],
        ),
        Spacer(1, 5 * mm),
        Paragraph("Primary result", styles["ReportSection"]),
        Paragraph(
            f"<b>{_safe_text(top_prediction['class_name'])}</b> "
            f"({float(top_prediction['confidence']):.2f}% confidence)",
            styles["BodyText"],
        ),
    ]

    prediction_rows = [["Rank", "Class", "Confidence"]]
    for rank, prediction in enumerate(predictions[:3], start=1):
        prediction_rows.append(
            [
                str(rank),
                _safe_text(prediction["class_name"]),
                f"{float(prediction['confidence']):.2f}%",
            ]
        )
    prediction_table = Table(
        prediction_rows, colWidths=[18 * mm, 110 * mm, 35 * mm], repeatRows=1
    )
    prediction_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2DDD0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#182620")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D1CBBF")),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend(
        [
            Spacer(1, 3 * mm),
            prediction_table,
            Paragraph("Visual evidence", styles["ReportSection"]),
        ]
    )

    original = _make_pdf_image(image)
    overlay = _make_pdf_image(analysis["gradcam_overlay"])
    story.append(
        Table(
            [[original, overlay]],
            colWidths=[85 * mm, 85 * mm],
            style=TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 2),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                ]
            ),
        )
    )
    story.append(
        Paragraph(
            "Original leaf image &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; "
            "Grad-CAM overlay",
            styles["BodyText"],
        )
    )
    story.extend(
        [
            Paragraph("XAI measurements", styles["ReportSection"]),
            Paragraph(
                "Method: "
                f"{_safe_text(metrics['method'])} · "
                "Peak activation: "
                f"{float(metrics['peak_activation']):.3f} · "
                "Coverage above 0.5: "
                f"{float(metrics['coverage_pct']):.1f}% · "
                "Leaf focus ratio: "
                f"{float(metrics['center_focus_pct']):.1f}%",
                styles["BodyText"],
            ),
            Paragraph("Preliminary advisory", styles["ReportSection"]),
            Paragraph(
                f"<b>Severity:</b> {_safe_text(advisory['severity'])} "
                f"&nbsp;&nbsp; <b>Routing:</b> "
                f"{_safe_text(advisory['routing'])}",
                styles["BodyText"],
            ),
            Paragraph(
                f"<b>Symptom guidance:</b> "
                f"{_safe_text(advisory['issue_explanation'])}",
                styles["BodyText"],
            ),
            Paragraph(
                f"<b>Suggested next step:</b> "
                f"{_safe_text(advisory['recommended_action'])}",
                styles["BodyText"],
            ),
            Spacer(1, 5 * mm),
            Paragraph(
                "<b>Important:</b> This prototype provides preliminary "
                "decision support, not a confirmed diagnosis or treatment "
                "prescription. Model confidence and Grad-CAM are not measures "
                "of field accuracy or disease severity. Confirm important "
                "decisions with a local agricultural expert.",
                styles["BodyText"],
            ),
        ]
    )
    document.build(story)
    return output.getvalue()


def _make_pdf_image(image: PILImage.Image) -> PDFImage:
    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    buffer.seek(0)
    max_width = 80 * mm
    max_height = 55 * mm
    scale = min(max_width / image.width, max_height / image.height)
    return PDFImage(buffer, width=image.width * scale, height=image.height * scale)


def _safe_text(value: Any) -> str:
    text = str(value).encode("ascii", "replace").decode("ascii")
    return escape(text).replace("\n", "<br/>")
