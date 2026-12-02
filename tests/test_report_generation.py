import re

from PIL import Image

from report_generation import build_analysis_pdf


def test_analysis_report_is_a_well_formed_pdf():
    image = Image.new("RGB", (32, 24), (20, 130, 40))
    analysis = {
        "predictions": [
            {"class_name": "Tomato___Late_blight", "confidence": 85.0},
            {"class_name": "Tomato___Early_blight", "confidence": 10.0},
            {"class_name": "Tomato___healthy", "confidence": 5.0},
        ],
        "gradcam_overlay": image,
        "xai_metrics": {
            "method": "Grad-CAM",
            "peak_activation": 0.9,
            "coverage_pct": 35.0,
            "center_focus_pct": 70.0,
        },
    }
    advisory = {
        "severity": "Medium",
        "routing": "caution",
        "issue_explanation": "Test symptom guidance.",
        "recommended_action": "Consult a local expert.",
    }

    report = build_analysis_pdf(image, analysis, advisory)

    assert report.startswith(b"%PDF-")
    assert report.endswith(b"%%EOF\n")
    assert re.search(rb"/Type /Page\b", report)
    assert len(report) > 1000
