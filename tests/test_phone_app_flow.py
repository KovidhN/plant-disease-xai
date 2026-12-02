import io
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

import decision_layer
import model_utils


def test_phone_upload_runs_on_laptop_and_offers_pdf(monkeypatch):
    class FakePredictor:
        def __init__(self, device=None):
            assert device == "cpu"
            self.device = type("Device", (), {"type": "cpu"})()

        def analyze(self, image, plant_filter=None):
            resized = image.resize((224, 224))
            return {
                "predictions": [
                    {"class_name": "Tomato___Late_blight", "confidence": 85.0},
                    {"class_name": "Tomato___Early_blight", "confidence": 10.0},
                    {"class_name": "Tomato___healthy", "confidence": 5.0},
                ],
                "gradcam_overlay": resized,
                "gradcam_coverage": 35.0,
                "resized_image": resized,
                "xai_metrics": {
                    "method": "Grad-CAM",
                    "target_layer": "MobileNetV2.features[-1]",
                    "target_class": {
                        "index": 30,
                        "label": "Tomato___Late_blight",
                    },
                    "peak_activation": 0.9,
                    "mean_activation": 0.4,
                    "coverage_pct": 35.0,
                    "center_focus_pct": 70.0,
                    "raw_heatmap_img": resized,
                },
            }

    class FakeDecisionLayer:
        mode = "Local Rule-Based Fallback"
        is_live = False

        def evaluate(self, evidence):
            return {
                "reliability": "reliable",
                "severity": "Medium",
                "routing": "caution",
                "engine_mode": self.mode,
                "status_reason": "Test advisory",
                "issue_explanation": "Test symptom guidance.",
                "recommended_action": "Consult a local expert.",
                "hindi_summary": "परीक्षण सारांश",
            }

    monkeypatch.setattr(model_utils, "PlantDiseasePredictor", FakePredictor)
    monkeypatch.setattr(decision_layer, "JevDecisionLayer", FakeDecisionLayer)
    app_path = Path(__file__).resolve().parents[1] / "app.py"

    host = AppTest.from_file(str(app_path), default_timeout=30).run()
    host.radio(key="workflow_mode").set_value("Host phone session").run()
    assert not host.exception
    host.button(key="create_phone_session").click().run()
    assert not host.exception
    code = host.code[0].value
    assert len(code) == 6 and code.isalpha()

    phone = AppTest.from_file(str(app_path), default_timeout=30).run()
    phone.radio(key="workflow_mode").set_value("Join from phone").run()
    phone.text_input(key="phone_code_input").set_value(code)
    phone.button(key="join_phone_session_submit").click().run()
    assert not phone.exception

    image_bytes = io.BytesIO()
    Image.new("RGB", (32, 32), (20, 130, 40)).save(image_bytes, format="JPEG")
    phone.file_uploader(key="phone_leaf_upload").upload(
        "leaf.jpg", image_bytes.getvalue(), "image/jpeg"
    ).run()
    assert not phone.exception
    assert any(
        button.label == "Download PDF report" for button in phone.download_button
    )

    host.run()
    assert not host.exception
    assert any("Latest result:" in message.value for message in host.success)
