"""Live demo: upload a chest X-ray, see the model's prediction, confidence, and
a Grad-CAM heatmap showing what it attended to.

Run with: streamlit run app/streamlit_app.py
Expects a trained checkpoint at models/densenet121_chest_xray.pt
(produced by notebooks/01_train_evaluate.ipynb).
"""

import sys
from pathlib import Path

import streamlit as st
import torch
from monai.transforms import Compose, EnsureChannelFirst, LoadImage, Resize, ScaleIntensity
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.data import GRAYSCALE_READER
from src.explain import explain_single, make_gradcam, plot_overlay
from src.model import build_model, get_device

CHECKPOINT_PATH = Path(__file__).resolve().parent.parent / "models" / "densenet121_chest_xray.pt"
CLASSES = ("NORMAL", "PNEUMONIA")

INFER_TRANSFORMS = Compose(
    [
        LoadImage(image_only=True, reader=GRAYSCALE_READER),
        EnsureChannelFirst(),
        Resize((224, 224)),
        ScaleIntensity(),
    ]
)


@st.cache_resource
def load_model_and_cam():
    device = get_device()
    model = build_model(freeze_backbone=False)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.to(device)
    model.eval()
    cam = make_gradcam(model)
    return model, cam, device


st.set_page_config(page_title="Explainable Chest X-ray Screening", layout="centered")
st.title("Explainable Chest X-ray Screening")
st.caption(
    "MONAI + DenseNet121 transfer learning, with Grad-CAM explaining every prediction. "
    "Research/portfolio demo — not a diagnostic device."
)

if not CHECKPOINT_PATH.exists():
    st.warning(
        f"No trained checkpoint found at `{CHECKPOINT_PATH}`. "
        "Run notebooks/01_train_evaluate.ipynb first to train and save the model."
    )
    st.stop()

uploaded_file = st.file_uploader("Upload a chest X-ray (JPEG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    model, cam, device = load_model_and_cam()

    tmp_path = Path("data/_streamlit_upload.jpeg")
    tmp_path.parent.mkdir(exist_ok=True)
    tmp_path.write_bytes(uploaded_file.getvalue())

    image_tensor = INFER_TRANSFORMS(str(tmp_path))

    with torch.no_grad():
        from src.model import to_three_channel

        batch = to_three_channel(image_tensor.unsqueeze(0)).to(device)
        probs = torch.softmax(model(batch), dim=1).cpu().numpy()[0]

    pred_idx = int(probs.argmax())
    st.subheader(f"Prediction: {CLASSES[pred_idx]}")
    st.write(f"Confidence: {probs[pred_idx] * 100:.1f}%  (P(PNEUMONIA) = {probs[1]:.3f})")

    heatmap = explain_single(cam, image_tensor, device, class_idx=pred_idx)
    fig = plot_overlay(image_tensor, heatmap, title="Grad-CAM: what the model attended to")
    st.pyplot(fig)

    st.image(Image.open(uploaded_file), caption="Original upload", width=300)
