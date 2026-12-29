"""Gradio entrypoint for the Plant Disease XAI deployment."""

from io import BytesIO
from typing import Any

import gradio as gr
from PIL import Image

from decision_layer import JevDecisionLayer
from model_utils import PLANT_SPECIES, PlantDiseasePredictor
from report_generation import build_analysis_pdf

ALL_PLANTS_OPTION = "Auto-Detect Plant (All 38 Classes)"

predictor = PlantDiseasePredictor(device="cpu")
decision_layer = JevDecisionLayer()


def analyze_plant(image: Image.Image | None, plant_filter: str) -> tuple[
    Any,
    str,
    str,
    str,
    BytesIO | None,
]:
    if image is None:
        raise gr.Error("Upload or capture a leaf image before analysis.")

    try:
        selected_filter = None if plant_filter == ALL_PLANTS_OPTION else plant_filter
        analysis = predictor.analyze(image.convert("RGB"), plant_filter=selected_filter)
        predictions = analysis["predictions"]
        top_prediction = predictions[0]
        evidence = {
            "predicted_class": top_prediction["class_name"],
            "confidence": float(top_prediction["confidence"]) / 100,
            "top_3": predictions,
            "gradcam_coverage": analysis["gradcam_coverage"],
        }
        advisory = decision_layer.evaluate(evidence)

        prediction_text = "\n".join(
            f"{index}. {prediction['class_name']} - {float(prediction['confidence']):.2f}%"
            for index, prediction in enumerate(predictions[:3], start=1)
        )
        metrics = analysis["xai_metrics"]
        advisory_text = (
            f"Reliability: {advisory['reliability']}\n"
            f"Severity: {advisory['severity']}\n"
            f"Routing: {advisory['routing']}\n"
            f"Issue: {advisory['issue_explanation']}\n"
            f"Action: {advisory['recommended_action']}\n"
            f"Hindi: {advisory['hindi_summary']}\n"
            f"Status: {advisory.get('status_reason', 'Analysis complete')}"
        )
        xai_text = (
            f"Coverage: {float(analysis['gradcam_coverage']):.2f}%\n"
            f"Peak activation: {float(metrics['peak_activation']):.3f}\n"
            f"Mean activation: {float(metrics['mean_activation']):.3f}\n"
            f"Center focus: {float(metrics['center_focus_pct']):.2f}%"
        )

        pdf_bytes = build_analysis_pdf(image.convert("RGB"), analysis, advisory)
        pdf_file = BytesIO(pdf_bytes)
        pdf_file.name = "plant-disease-xai-report.pdf"
        return (
            analysis["gradcam_overlay"],
            prediction_text,
            xai_text,
            advisory_text,
            pdf_file,
        )
    except Exception as error:
        raise gr.Error(f"Analysis failed: {error}") from error


with gr.Blocks(title="Plant Disease XAI") as demo:
    gr.Markdown(
        "# Plant Disease XAI\n"
        "Decision-support demo using MobileNetV2, Grad-CAM, and a structured advisory "
        "fallback. Predictions are not confirmed diagnoses."
    )
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Leaf image")
            species_filter = gr.Dropdown(
                choices=[ALL_PLANTS_OPTION, *PLANT_SPECIES],
                value=ALL_PLANTS_OPTION,
                label="Plant species filter",
            )
            analyze_button = gr.Button("Analyze", variant="primary")
        with gr.Column():
            gradcam_output = gr.Image(label="Grad-CAM overlay")
            predictions_output = gr.Textbox(label="Top predictions", lines=4)
            xai_output = gr.Textbox(label="Activation evidence", lines=4)
            advisory_output = gr.Textbox(label="Advisory", lines=12)
            report_output = gr.File(label="Download PDF report")

    analyze_button.click(
        analyze_plant,
        inputs=[image_input, species_filter],
        outputs=[
            gradcam_output,
            predictions_output,
            xai_output,
            advisory_output,
            report_output,
        ],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
