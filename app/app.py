import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gradio as gr

from src.pipeline import PetAnalyzer

analyzer = PetAnalyzer()


def run(image):
    if image is None:
        return None, None, None, None, []
    r = analyzer.analyze(image)
    gallery = [(s["path"], f"{s['breed']} ({s['score']:.2f})") for s in r.get("similar", [])]
    return r["top3"], r["gradcam"], r.get("mask_overlay"), r.get("cutout"), gallery


demo = gr.Interface(
    fn=run,
    inputs=gr.Image(type="pil", label="Upload a cat or dog photo"),
    outputs=[
        gr.Label(num_top_classes=3, label="Breed prediction"),
        gr.Image(label="Explanation (Grad-CAM: red = most important)"),
        gr.Image(label="Segmentation"),
        gr.Image(label="Cut-out"),
        gr.Gallery(label="Similar pets"),
    ],
    title="Smart Pet AI",
    description="Breed classification, explainable AI, segmentation and similarity search "
                "on the Oxford-IIIT Pet Dataset.",
)

if __name__ == "__main__":
    demo.launch()
