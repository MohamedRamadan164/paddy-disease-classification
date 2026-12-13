
import io
import json
import sys
from pathlib import Path

# Make `config` and `utils` importable when started with `streamlit run app/streamlit_app.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

import config
from utils import preprocessing, visualization

MAX_FILE_MB = 20
LOW_CONFIDENCE = 0.60


def list_models() -> list:
    return sorted(config.MODELS_DIR.glob("*/seed_*/best.keras"))


@st.cache_resource(show_spinner="Loading model...")
def load_model(path: str):
    from tensorflow import keras

    return keras.models.load_model(path)


def load_class_names(model_path: Path) -> list:
    mapping_path = model_path.parent / "class_mapping.json"
    if not mapping_path.is_file():
        mapping_path = config.SPLITS_DIR / "class_mapping.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    return [n for n, _ in sorted(mapping.items(), key=lambda kv: kv[1])]


def read_uploaded_image(upload) -> Image.Image:
    if upload.size > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"File is larger than {MAX_FILE_MB} MB.")
    try:
        image = Image.open(io.BytesIO(upload.getvalue()))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The file is not a valid image.") from exc
    return image.convert("RGB")


def predict(model, image: Image.Image) -> np.ndarray:
    """Same preprocessing as training: RGB -> resize 128x128 (INTER_AREA) -> /255."""
    arr = preprocessing.resize_rgb(np.asarray(image, dtype=np.uint8))
    batch = preprocessing.normalize(arr)[None, ...]
    return model.predict(batch, verbose=0)[0]


def main() -> None:
    st.set_page_config(page_title="Paddy Disease Classifier", page_icon="🌾")
    st.title("Paddy Disease Classifier")
    st.caption("Upload a rice leaf image. Model: CNN re-implemented from Sharma et al. (2021), trained on the Paddy Disease dataset.")

    models = list_models()
    if not models:
        st.error("No trained model found in `saved_models/`. Train one first: "
                 "`python -m scripts.train --model paper_cnn` (see README).")
        return
    labels = [str(p.relative_to(config.MODELS_DIR).parent) for p in models]
    choice = st.sidebar.selectbox("Model", labels)
    model_path = models[labels.index(choice)]

    upload = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png"])
    if upload is None:
        st.info("Choose an image to classify.")
        return
    try:
        image = read_uploaded_image(upload)
        names = load_class_names(model_path)
        model = load_model(str(model_path))
        probs = predict(model, image)
    except (ValueError, FileNotFoundError, OSError) as exc:
        st.error(str(exc))
        return
    if len(probs) != len(names):
        st.error("Model output size does not match the class mapping. Re-train or restore the matching class_mapping.json.")
        return

    st.image(image, caption="Uploaded image", use_container_width=True)
    top = int(np.argmax(probs))
    st.subheader(f"Prediction: {names[top].replace('_', ' ')}")
    st.metric("Confidence", f"{probs[top] * 100:.1f}%")
    if probs[top] < LOW_CONFIDENCE:
        st.warning("Low confidence - the image may not be a paddy leaf, or the disease may be ambiguous.")
    st.pyplot(visualization.plot_top_probabilities({n: float(p) for n, p in zip(names, probs)}))
    st.caption("Educational prototype. Not a substitute for an agronomist's diagnosis.")


if __name__ == "__main__":
    main()
