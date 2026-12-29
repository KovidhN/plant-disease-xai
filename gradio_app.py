"""Gradio entrypoint for the Plant Disease XAI deployment."""

import hashlib
import tempfile
from html import escape
from pathlib import Path
from typing import Any

import gradio as gr
from gtts import gTTS
from PIL import Image

from decision_layer import JevDecisionLayer
from model_utils import PLANT_SPECIES, PlantDiseasePredictor
from report_generation import build_analysis_pdf

ALL_PLANTS_OPTION = "Auto-Detect Plant (All 38 Classes)"
WORK_DIR = Path(tempfile.mkdtemp(prefix="plant-xai-"))

APP_CSS = """
:root, .dark {
  --canvas:#EAE5D9; --surface:#F2EDE2; --green:#1E4638; --purple:#5E4B8B;
  --ink:#182620; --muted:#52615A; --shadow:#D1CBBF;
  --lift:8px 8px 16px #D1CBBF, -8px -8px 16px #FFF;
  --press:inset 5px 5px 10px #D1CBBF, inset -5px -5px 10px #FFF;
  --body-background-fill:var(--canvas); --body-text-color:var(--ink);
  --body-text-color-subdued:var(--muted); --background-fill-primary:var(--surface);
  --background-fill-secondary:var(--canvas); --block-background-fill:var(--surface);
  --block-label-background-fill:var(--surface); --block-label-text-color:var(--green);
  --block-title-text-color:var(--green); --input-background-fill:var(--surface);
  --border-color-primary:var(--shadow); --color-accent:var(--green);
  --button-primary-background-fill:var(--green);
  --button-primary-background-fill-hover:#2A5C4A;
  --button-primary-text-color:#FFF;
}
body, .gradio-container {
  background:var(--canvas)!important; color:var(--ink)!important;
  font-family:'DM Sans','Segoe UI',sans-serif!important;
}
.gradio-container { max-width:1240px!important; margin:auto!important; }
.gradio-container h1, .gradio-container h2, .gradio-container h3 {
  font-family:'Space Grotesk','Segoe UI',sans-serif!important;
  color:var(--green)!important; letter-spacing:-.025em;
}
.head {
  display:flex; justify-content:space-between; align-items:center; gap:16px;
  padding:14px 4px 20px; border-bottom:2px solid var(--green); margin-bottom:18px;
}
.head h1 {
  margin:0; color:var(--green)!important; font-size:clamp(2rem,5vw,3.8rem);
  line-height:1; letter-spacing:-.06em!important;
}
.head p { margin:10px 0 0; color:var(--muted); }
.motif { display:grid; grid-template-columns:58px 52px; gap:10px; place-items:center; flex:none; }
.motif i { display:block; width:46px; height:46px; background:var(--green); }
.motif i:nth-child(1) { width:58px; height:58px; border-radius:50%; }
.motif i:nth-child(2) { background:var(--surface); border:2px solid var(--green); }
.motif i:nth-child(3) {
  background:var(--purple); clip-path:polygon(50% 0,0 100%,100% 100%);
}
.motif i:nth-child(4) { height:10px; background:var(--purple); transform:rotate(-18deg); }
.tiles {
  display:grid; grid-template-columns:repeat(3,minmax(0,1fr));
  gap:18px; padding:8px;
}
.tile {
  background:var(--surface); border-radius:16px; box-shadow:var(--lift);
  padding:14px 18px;
}
.tile span { display:block; color:var(--muted); font-size:.78rem; font-weight:600; }
.tile b {
  color:var(--green); font:600 .96rem 'JetBrains Mono',Consolas,monospace;
  line-height:1.25; overflow-wrap:anywhere;
}
.card {
  background:var(--surface)!important; color:var(--ink)!important;
  border:0!important; border-radius:16px!important; box-shadow:var(--lift)!important;
  padding:18px!important;
}
.card .styler, .card .prose { background:transparent!important; }
.card .block-label {
  background:var(--surface)!important; color:var(--green)!important;
}
.shot { border-radius:14px!important; box-shadow:var(--press)!important; }
.go {
  min-height:52px; border-radius:12px!important; font-weight:700!important;
  box-shadow:var(--lift);
}
.dx { font:700 1.6rem/1.2 'Space Grotesk','Segoe UI',sans-serif; color:var(--green); margin:2px 0 4px; }
.score { font:600 2.4rem 'JetBrains Mono',Consolas,monospace; color:var(--green); }
.rank { margin-top:12px; font-size:.9rem; }
.bar { height:9px; border-radius:9px; background:#D8D2C6; margin-top:5px; overflow:hidden; }
.bar i { display:block; height:100%; background:var(--green); }
.pill {
  display:inline-block; margin:0 8px 8px 0; padding:7px 12px; border-radius:999px;
  background:var(--purple); color:#FFF!important; font-size:.82rem; font-weight:600;
}
.pill.g { background:var(--green); }
.muted { color:var(--muted); font-size:.85rem; line-height:1.5; }
.disclaimer {
  margin-top:14px; padding:12px 16px; border-left:3px solid var(--purple);
  border-radius:4px 10px 10px 4px; background:rgba(94,75,139,.07);
  color:var(--muted); font-size:.83rem; line-height:1.55;
}
@media (max-width:700px) {
  .gradio-container { padding:12px!important; }
  .head { align-items:flex-start; }
  .motif { transform:scale(.78); transform-origin:top right; }
  .tiles { gap:8px; padding:4px; }
  .tile { padding:10px; }
  .tile b { font-size:.78rem; }
}
"""

predictor = PlantDiseasePredictor(device="cpu")
decision_layer = JevDecisionLayer()


def readable(name: str) -> str:
    return " ".join(str(name).replace("___", " — ").replace("_", " ").split())


def tiles(items: list[tuple[str, str]]) -> str:
    cells = "".join(
        f'<div class="tile"><span>{escape(label)}</span><b>{escape(value)}</b></div>'
        for label, value in items
    )
    return f'<div class="tiles">{cells}</div>'


def diagnosis_html(
    predictions: list[dict[str, Any]],
    plant: str | None,
) -> str:
    top = predictions[0]
    ranks = "".join(
        f'<div class="rank">{index}. {escape(readable(str(item["class_name"])))} '
        f'<b>{float(item["confidence"]):.2f}%</b>'
        f'<div class="bar"><i style="width:{float(item["confidence"]):.2f}%"></i></div></div>'
        for index, item in enumerate(predictions[:3], start=1)
    )
    note = (
        f'<p class="muted">Probabilities are re-normalized within '
        f'{escape(readable(plant))} classes only.</p>'
        if plant
        else ""
    )
    return (
        "<h3>Primary prediction</h3>"
        f'<div class="dx">{escape(readable(str(top["class_name"])))}</div>'
        f'<div class="score">{float(top["confidence"]):.2f}%</div>'
        f'<div class="muted">Model confidence</div>{ranks}{note}'
    )


def advisory_html(advisory: dict[str, str]) -> str:
    routing = advisory["routing"].replace("_", " ").capitalize()
    return (
        "<h3>Decision and advisory</h3>"
        f'<span class="pill g">Reliability: {escape(advisory["reliability"].capitalize())}</span>'
        f'<span class="pill">Severity: {escape(advisory["severity"])}</span>'
        f'<span class="pill g">Routing: {escape(routing)}</span>'
        f'<p class="muted">{escape(advisory.get("engine_mode", ""))} '
        f'{escape(advisory.get("status_reason", ""))}</p>'
        f'<h4>What the model noticed</h4><p>{escape(advisory["issue_explanation"])}</p>'
        f'<h4>Suggested next step</h4><p>{escape(advisory["recommended_action"])}</p>'
        '<p class="muted">This advisory does not change the model prediction '
        "and is not a treatment prescription.</p>"
    )


def hindi_audio(text: str) -> tuple[str | None, str]:
    path = WORK_DIR / f"{hashlib.sha256(text.encode()).hexdigest()}.mp3"
    if path.exists():
        return str(path), ""

    temporary_path = path.with_name(f"{path.stem}.{id(text)}.part")
    try:
        gTTS(text=text, lang="hi").save(str(temporary_path))
        temporary_path.replace(path)
    except Exception as error:
        temporary_path.unlink(missing_ok=True)
        return None, f"Hindi audio unavailable: {type(error).__name__}: {error}"
    return str(path), ""


def analyze(image: Image.Image | None, plant_filter: str, progress=gr.Progress()):
    if image is None:
        raise gr.Error("Upload or capture a leaf image first.")

    try:
        image = image.convert("RGB")
        plant = None if plant_filter == ALL_PLANTS_OPTION else plant_filter

        progress(0.2, desc="Classifying leaf and building Grad-CAM")
        analysis = predictor.analyze(image, plant_filter=plant)
        predictions = analysis["predictions"]

        progress(0.5, desc="Preparing guidance")
        advisory = decision_layer.evaluate(
            {
                "predicted_class": predictions[0]["class_name"],
                "confidence": float(predictions[0]["confidence"]) / 100,
                "top_3": predictions,
                "gradcam_coverage": analysis["gradcam_coverage"],
                "plant_filter_used": plant,
            }
        )
        metrics = analysis["xai_metrics"]
        evidence = tiles(
            [
                ("Method", str(metrics["method"])),
                ("Target layer", "features[-1]"),
                ("Peak activation", f'{float(metrics["peak_activation"]):.3f}'),
                ("Coverage (>0.5)", f'{float(metrics["coverage_pct"]):.1f}%'),
                ("Leaf focus ratio", f'{float(metrics["center_focus_pct"]):.1f}%'),
            ]
        )

        progress(0.7, desc="Writing PDF report")
        report = Path(tempfile.mkdtemp(dir=WORK_DIR)) / "plant-disease-report.pdf"
        report.write_bytes(build_analysis_pdf(image, analysis, advisory))

        progress(0.85, desc="Creating Hindi audio")
        hindi = advisory["hindi_summary"]
        audio_path, audio_notice = hindi_audio(hindi)
        return (
            gr.update(visible=True),
            analysis["resized_image"],
            metrics["raw_heatmap_img"],
            analysis["gradcam_overlay"],
            evidence,
            diagnosis_html(predictions, plant),
            advisory_html(advisory),
            hindi,
            audio_path,
            audio_notice,
            str(report),
        )
    except Exception as error:
        raise gr.Error(f"Analysis failed: {error}") from error


theme = gr.themes.Soft(primary_hue="green", neutral_hue="stone").set(
    body_background_fill="#EAE5D9",
    body_background_fill_dark="#EAE5D9",
    body_text_color="#182620",
    body_text_color_dark="#182620",
    body_text_color_subdued="#52615A",
    body_text_color_subdued_dark="#52615A",
    background_fill_primary="#F2EDE2",
    background_fill_primary_dark="#F2EDE2",
    background_fill_secondary="#EAE5D9",
    background_fill_secondary_dark="#EAE5D9",
    block_background_fill="#F2EDE2",
    block_background_fill_dark="#F2EDE2",
    block_label_background_fill="#F2EDE2",
    block_label_background_fill_dark="#F2EDE2",
    block_label_text_color="#1E4638",
    block_label_text_color_dark="#1E4638",
    block_title_text_color="#1E4638",
    block_title_text_color_dark="#1E4638",
    border_color_primary="#D1CBBF",
    border_color_primary_dark="#D1CBBF",
    input_background_fill="#F2EDE2",
    input_background_fill_dark="#F2EDE2",
    input_placeholder_color="#52615A",
    input_placeholder_color_dark="#52615A",
    button_primary_background_fill="#1E4638",
    button_primary_background_fill_dark="#1E4638",
    button_primary_background_fill_hover="#2A5C4A",
    button_primary_background_fill_hover_dark="#2A5C4A",
    button_primary_text_color="#FFFFFF",
    button_primary_text_color_dark="#FFFFFF",
)

with gr.Blocks(title="Plant Disease XAI", theme=theme, css=APP_CSS) as demo:
    gr.HTML(
        '<header class="head"><div><h1>PLANT DISEASE XAI</h1>'
        "<p>Leaf classification, visual focus inspection and cautious guidance "
        "for 38 classes.</p></div>"
        '<div class="motif" aria-hidden="true"><i></i><i></i><i></i><i></i></div></header>'
    )
    gr.HTML(
        tiles(
            [
                ("Device", predictor.device.type.upper()),
                ("Checkpoint", "Loaded"),
                ("Decision engine", "Ollama + rules"),
            ]
        )
    )

    with gr.Row(equal_height=False):
        with gr.Column(scale=7, min_width=300, elem_classes="card"):
            image_input = gr.Image(
                type="pil",
                label="Leaf photo",
                height=320,
                sources=["upload", "webcam"],
                elem_classes="shot",
            )
        with gr.Column(scale=5, min_width=280, elem_classes="card"):
            species = gr.Dropdown(
                choices=[(ALL_PLANTS_OPTION, ALL_PLANTS_OPTION)]
                + [(readable(name), name) for name in PLANT_SPECIES],
                value=ALL_PLANTS_OPTION,
                label="Plant species filter",
                info="Choose one if you already know the plant.",
            )
            button = gr.Button("Analyze leaf", variant="primary", elem_classes="go")
            gr.HTML(
                '<p class="muted">Center one leaf in good, even light. The model was '
                "trained on PlantVillage images, so field photos may differ.</p>"
            )

    with gr.Column(visible=False) as results:
        with gr.Column(elem_classes="card"):
            gr.Markdown("### Visual evidence")
            with gr.Row():
                original = gr.Image(
                    label="Original (224×224)",
                    min_width=220,
                    elem_classes="shot",
                )
                heatmap = gr.Image(
                    label="Raw Grad-CAM heatmap",
                    min_width=220,
                    elem_classes="shot",
                )
                overlay = gr.Image(
                    label="Grad-CAM overlay",
                    min_width=220,
                    elem_classes="shot",
                )
            gr.HTML(
                '<p class="muted">Warm regions influenced this prediction. '
                "They do not measure disease severity.</p>"
            )
            evidence_out = gr.HTML()
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=300, elem_classes="card"):
                diagnosis_out = gr.HTML()
            with gr.Column(scale=7, min_width=300, elem_classes="card"):
                advisory_out = gr.HTML()
                with gr.Accordion("हिंदी सारांश और मार्गदर्शन", open=False):
                    hindi_out = gr.Markdown()
                    audio_out = gr.Audio(
                        label="Hindi audio (requires internet)",
                        type="filepath",
                    )
                    audio_status = gr.Markdown()
                report_out = gr.File(label="Download PDF report")

    gr.HTML(
        '<div class="disclaimer">Decision support only—not a confirmed diagnosis. '
        "Confirm important decisions with a local agricultural expert.</div>"
    )

    button.click(
        analyze,
        inputs=[image_input, species],
        outputs=[
            results,
            original,
            heatmap,
            overlay,
            evidence_out,
            diagnosis_out,
            advisory_out,
            hindi_out,
            audio_out,
            audio_status,
            report_out,
        ],
    )
    for change in (image_input.change, species.change):
        change(lambda: gr.update(visible=False), outputs=results)


if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860)
