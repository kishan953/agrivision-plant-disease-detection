"""Streamlit app for pretrained plant leaf classification and safe next steps."""
import base64
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re

import numpy as np
import onnxruntime as ort
import requests
import streamlit as st
from PIL import Image, ImageOps
from get_pretrained_model import MODEL_URL

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "plant_disease.onnx"
LABELS_PATH = ROOT / "models" / "pretrained_class_names.json"
REMEDIES_PATH = ROOT / "remedies.json"
MODEL_CLASS_NAMES = (
    json.loads(LABELS_PATH.read_text(encoding="utf-8-sig")) if LABELS_PATH.exists() else []
)
PLANT_ID_API_URL = "https://api.plant.id/v3/identification"
SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def pretty_crop(crop: str) -> str:
    return crop.replace("_", " ").replace(",", "").replace("(including sour)", "").strip()


def get_plant_api_key() -> str:
    """Read the optional provider key from server-side configuration only."""
    try:
        secret_value = st.secrets.get("PLANT_ID_API_KEY", "")
    except Exception:
        secret_value = ""
    return str(secret_value or os.environ.get("PLANT_ID_API_KEY", "")).strip()


class PlantIdApiError(Exception):
    """Safe, user-facing category for errors returned by the plant health API."""

    def __init__(self, category: str, status_code: int | None = None):
        super().__init__(category)
        self.category = category
        self.status_code = status_code


st.set_page_config(page_title="AgriVision | Plant leaf guide", page_icon="🌿", layout="centered")

LANGUAGES = {
    "English": "en",
    "हिन्दी — Hindi": "hi",
    "தமிழ் — Tamil": "ta",
    "తెలుగు — Telugu": "te",
    "ಕನ್ನಡ — Kannada": "kn",
    "മലയാളം — Malayalam": "ml",
    "বাংলা — Bengali": "bn",
    "मराठी — Marathi": "mr",
    "ગુજરાતી — Gujarati": "gu",
    "ਪੰਜਾਬੀ — Punjabi": "pa",
    "اردو — Urdu": "ur",
    "Español — Spanish": "es",
    "Français — French": "fr",
    "العربية — Arabic": "ar",
}
preference_cols = st.columns(2, gap="medium")
language_name = preference_cols[0].selectbox("Language / भाषा", list(LANGUAGES), key="language")
target_language = LANGUAGES[language_name]
STATIC_COPY = (
    "Upload or take a leaf photo to see possible matches and general care guidance.",
    "Upload a photo for broader plant identification and health-condition suggestions. Results are estimates, not confirmed diagnoses.",
    "Analysis method", "Local demo (38 labels)", "Broader plant and health check (Plant.id)",
    "The local demo covers only 38 labels across 14 crop types. The broader check can recognize more plants, but its results are still estimates.",
    "This optional check sends this photo to Plant.id / Plant.health. The provider may store results for up to six months; AgriVision requests deletion after getting the result. Each request may consume API credits and could incur charges. Use the local demo if you do not want to share this photo.",
    "I agree to send this photo to Plant.id / Plant.health for analysis.",
    "Cloud analysis is not configured. The app owner must add PLANT_ID_API_KEY to Streamlit secrets. Choose the local demo or configure the key first.",
    "The photo has not been sent. Agree above to use the cloud check.",
    "Sending this photo to Plant.id / Plant.health for analysis...",
    "Plant.id rejected the API key (HTTP 401). Check that the key in Streamlit secrets is active and copied correctly.",
    "Plant.id denied access (HTTP 403). Check that the key and provider account are enabled for this API.",
    "Plant.id reports a billing or credit problem (HTTP 402). Check the provider account's available credits and billing.",
    "Plant.id rejected the request (HTTP 400/422). Check that the key supports API v3 and review the deployment logs.",
    "Plant.id rate limit reached (HTTP 429). Wait a few minutes before trying again.",
    "Plant.id is temporarily unavailable (HTTP 5xx). Try again later.",
    "AgriVision could not reach Plant.id. Check the app's network connection and try again.",
    "Plant.id returned an unexpected response. The app owner should check the deployment logs.",
    "Plant.id returned an HTTP error. Check the API configuration and provider account.",
    "A previous cloud request failed before detailed errors were shown. Click Try again to send this photo again and see the provider's specific response. The retry may use API credits.",
    "Try again",
    "Plant identification", "Possible health conditions", "Provider-reported likely cause", "Description",
    "Treatment guidance from Plant.id / Plant.health", "Biological treatment", "Chemical treatment",
    "Prevention", "No health conditions were returned. This does not prove the plant is healthy.",
    "The provider did not return a plant identification. Try a clearer photo showing the whole plant and a close view of the affected leaf.",
    "The provider does not return a verified local pesticide product label or exact application dose here. Do not infer a dose from general chemical-treatment advice.",
    "No detailed treatment guidance was returned for this condition.",
    "Provider estimates can be wrong and do not confirm the exact pathogen. Compare the result with visible symptoms before acting.",
    "The provider does not recognize this image as a plant. Try a clear photo of the plant or affected leaf.",
    "Unknown plant", "Unknown condition", "The provider may retain this result according to its stated retention period.",
    "The cloud provider receives this photo only after you agree below. Results are estimates; exact local pesticide labels and doses are not supplied by this check.",
    "Leaf photo", "AI estimate", "Care steps", "Add a leaf photo", "Possible matches",
    "Choose a photo or use your camera to take a clear, close picture of one leaf.",
    "Plant photos are uploaded to the app server for analysis; this demo does not save them to permanent storage.",
    "This demo recognizes only its 38 known PlantVillage labels. It estimates a label from appearance; it does not directly detect a pathogen or diagnose arbitrary plants. Select a match only if its crop and visible symptoms fit.",
    "Translations use Google Translate for text only. Your uploaded photo is not sent to the translation service.",
    "Photo source", "Upload a photo", "Take a photo", "Take a leaf photo",
    "Allow camera access, frame one leaf clearly, then capture it.", "Choose a leaf photo",
    "Uploaded leaf photo", "Leaf photo submitted for classification",
    "Crop in photo (optional)", "Not sure", "Choose a possible match to see care guidance",
    "Not sure / none of these", "Select a crop to narrow the candidate list. This does not confirm a disease.",
    "These are model suggestions, not diagnoses. Choose a match only if its crop and visible symptoms fit. If none fit, leave Not sure and do not use a disease-specific treatment or dose.",
    "No disease-specific treatment or dose is shown until you select a candidate that fits. A leaf photo cannot confirm a pathogen.",
    "Selected possible match", "Apple", "Blueberry", "Cherry", "Corn (maize)", "Grape", "Orange",
    "Peach", "Pepper bell", "Potato", "Raspberry", "Soybean", "Squash", "Strawberry", "Tomato",
    "Preparing the AI model for the first prediction; this may take a minute...",
    "The model could not be prepared. Refresh and try again. If it keeps failing, the app owner should check the deployment logs.",
    "The model label file is missing from the deployment.",
    "Comparing the image with the model's 38 labels...", "Model score",
    "Scores are not calibrated probabilities. Use a clear, close photo of one leaf for better results.",
    "Likely cause", "The model matched a healthy class, so no disease pathogen is suggested. Keep monitoring new growth; the model can still miss problems.",
    "Associated pathogen or pest", "This is the cause commonly associated with the model's disease label. It is estimated from leaf appearance; the model does not identify the organism directly.",
    "Condition reference", "Open source",
    "No reviewed pathogen mapping is available for this model label. Compare the visible symptoms with trusted crop-disease references before choosing a treatment.",
    "Treatment and prevention", "No disease treatment is suggested for a healthy-class match. Keep monitoring and retake a clear photo if symptoms develop.",
    "Care guidance", "Treatment reference",
    "This class does not have a reviewed, condition-specific remedy in the starter guide yet.",
    "Keep the plant separate from healthy plants when practical and avoid handling leaves while wet.",
    "Clean tools after use and take a clear photo of the symptoms.",
    "Do not apply a pesticide unless its label lists this crop and the suspected disease or pest.",
    "This label has no reviewed treatment entry yet. Avoid pesticide use until the crop and visible symptoms match a product's registered label.",
    "Dose region / pesticide label country", "Choose country/region", "India (PPQS/CIBRC)", "Other country/region",
    "Verified dose and usage", "Product/formulation", "Target crop and disease", "Dose", "Water volume",
    "Timing", "Frequency", "Re-entry period", "Pre-harvest interval", "Application note", "Source label", "Additional source",
    "Choose a dose region above to see country-specific application details.",
    "No pesticide dose is suggested for a healthy-class result.",
    "No exact dose from an official crop-and-disease source is available here for this label. The app will not estimate pesticide rates or reuse a dose from another crop.",
    "These rates are India-specific examples tied to the linked sources. Apply them only if the exact product's current Indian label lists this crop and disease, and follow that label if details differ. Never mix products. A trained adult applicator must follow the label's protective equipment, re-entry, and harvest requirements. Do not use these figures outside India.",
    "No verified product dosage is available for the selected country/region yet.",
    "The bundled pretrained classifier is a Vision Transformer model hosted by Hugging Face, used here for a fast demo. The separate TensorFlow CNN training script is still available in train.py.",
    "Some text could not be translated and is shown in English. Check your internet connection or choose English.",
)


@st.cache_data(show_spinner=False)
def translate_batch_cached(texts: tuple[str, ...], target: str) -> dict[str, str]:
    """Translate many UI strings in one request to avoid translator rate limits."""
    if target == "en":
        return {text: text for text in texts}

    translations = {}
    indexed_texts = list(dict.fromkeys(text for text in texts if text.strip()))
    chunks = []
    current = []
    current_size = 0
    for text in indexed_texts:
        item_size = len(text) + 20
        if current and current_size + item_size > 3800:
            chunks.append(current)
            current = []
            current_size = 0
        current.append(text)
        current_size += item_size
    if current:
        chunks.append(current)

    for chunk in chunks:
        numbered = {f"ZXQ{index:04d}ZXQ": text for index, text in enumerate(chunk)}
        query = "\n".join(f"{marker} {text}" for marker, text in numbered.items())
        response = requests.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": "en", "tl": target, "dt": "t", "q": query},
            timeout=12,
        )
        response.raise_for_status()
        payload = response.json()
        translated = "".join(part[0] for part in payload[0] if part and isinstance(part[0], str))
        found = {
            match.group(1): match.group(2).strip()
            for match in re.finditer(r"ZXQ(\d{4})ZXQ\s*(.*?)(?=ZXQ\d{4}ZXQ|$)", translated, flags=re.DOTALL)
        }
        if len(found) != len(chunk):
            raise ValueError("The translation response did not preserve its text markers.")
        for index, original in enumerate(chunk):
            translations[original] = found[f"{index:04d}"]
    return translations


translation_failed = False
translation_map = {}
if target_language != "en":
    try:
        translation_map.update(translate_batch_cached(STATIC_COPY, target_language))
    except Exception:
        translation_failed = True


def tr(text: str) -> str:
    """Return the cached translation, keeping English when translation fails."""
    return translation_map.get(text, text)


analysis_labels = {
    "local": "Local demo (38 labels)",
    "provider": "Broader plant and health check (Plant.id)",
}
analysis_mode = st.radio(
    tr("Analysis method"),
    options=list(analysis_labels),
    format_func=lambda mode: tr(analysis_labels[mode]),
    horizontal=True,
    key="analysis_mode",
)
using_plant_api = analysis_mode == "provider"
plant_api_key = get_plant_api_key()
if using_plant_api and not plant_api_key:
    st.warning(tr("Cloud analysis is not configured. The app owner must add PLANT_ID_API_KEY to Streamlit secrets. Choose the local demo or configure the key first."))

dose_region_labels = {
    "choose": "Choose country/region",
    "india": "India (PPQS/CIBRC)",
    "other": "Other country/region",
}
if using_plant_api:
    dose_region = "india"
else:
    dose_region = preference_cols[1].selectbox(
        tr("Dose region / pesticide label country"),
        options=list(dose_region_labels),
        format_func=lambda code: tr(dose_region_labels[code]),
        index=1,
        key="dose_region",
    )

with st.container(border=True):
    with st.container(horizontal=True, gap="small"):
        st.badge(tr("Leaf photo"), icon=":material/photo_camera:", color="green")
        st.badge(tr("AI estimate"), icon=":material/neurology:", color="blue")
        st.badge(tr("Care steps"), icon=":material/yard:", color="orange")
    st.title("AgriVision", icon=":material/eco:")
    if using_plant_api:
        st.write(tr("Upload a photo for broader plant identification and health-condition suggestions. Results are estimates, not confirmed diagnoses."))
    else:
        st.write(tr("Upload or take a leaf photo to see the closest matching crop and condition, its commonly associated cause, and prevention guidance."))
    if using_plant_api:
        st.caption(tr("The local demo covers only 38 labels across 14 crop types. The broader check can recognize more plants, but its results are still estimates."))
        st.caption(tr("This optional check sends this photo to Plant.id / Plant.health. The provider may store results for up to six months; AgriVision requests deletion after getting the result. Each request may consume API credits and could incur charges. Use the local demo if you do not want to share this photo."))
    else:
        st.caption(tr("This demo recognizes only its 38 known PlantVillage labels. It estimates a label from appearance; it does not directly detect a pathogen or diagnose arbitrary plants. Select a match only if its crop and visible symptoms fit."))
    if target_language != "en":
        st.caption(tr("Translations use Google Translate for text only. Your uploaded photo is not sent to the translation service."))

@st.cache_resource
def load_model(path: str):
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


@st.cache_resource(show_spinner=False)
def ensure_pretrained_model(path: str) -> str:
    """Download the public demo model once when a deployed app first needs it."""
    model_path = Path(path)
    if model_path.is_file() and model_path.stat().st_size >= 80_000_000:
        return str(model_path)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = model_path.with_suffix(model_path.suffix + ".download")
    try:
        with requests.get(MODEL_URL, stream=True, timeout=(15, 180)) as response:
            response.raise_for_status()
            with temporary_path.open("wb") as model_file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        model_file.write(chunk)
        if temporary_path.stat().st_size < 80_000_000:
            raise ValueError("The downloaded model is smaller than expected.")
        temporary_path.replace(model_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return str(model_path)


def make_view(image: Image.Image, mode: str) -> np.ndarray:
    """Match the model author's centre-crop, flip, and full-image preprocessing."""
    if mode == "full":
        view = image.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    else:
        width, height = image.size
        scale = 256 / min(width, height)
        resized = image.resize((round(width * scale), round(height * scale)), Image.Resampling.BILINEAR)
        left = (resized.width - SIZE) // 2
        top = (resized.height - SIZE) // 2
        view = resized.crop((left, top, left + SIZE, top + SIZE))
        if mode == "flip":
            view = ImageOps.mirror(view)
    pixels = np.asarray(view, dtype=np.float32) / 255.0
    return (pixels.transpose(2, 0, 1) - MEAN) / STD


def predict(session, image: Image.Image, labels: list[str]):
    tensor = np.stack([make_view(image, mode) for mode in ("crop", "flip", "full")])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    logits = session.run([output_name], {input_name: tensor})[0]
    # Average the three view probabilities to reduce sensitivity to framing.
    probabilities = []
    for row in logits:
        row = row - np.max(row)
        exp = np.exp(row)
        probabilities.append(exp / exp.sum())
    scores = np.mean(probabilities, axis=0)
    return sorted(zip(labels, scores.tolist()), key=lambda item: item[1], reverse=True)


def plant_id_assessment(image: Image.Image, api_key: str) -> dict:
    """Request a plant identification and health assessment from Kindwise."""
    prepared = ImageOps.exif_transpose(image).convert("RGB")
    prepared.thumbnail((1500, 1500), Image.Resampling.LANCZOS)
    image_buffer = BytesIO()
    prepared.save(image_buffer, format="JPEG", quality=88, optimize=True)
    encoded_image = base64.b64encode(image_buffer.getvalue()).decode("ascii")

    response = requests.post(
        PLANT_ID_API_URL,
        params={
            "details": "common_names,taxonomy",
            "disease_details": "local_name,description,treatment,cause",
            "full_disease_list": "true",
        },
        headers={"Api-Key": api_key, "Content-Type": "application/json"},
        json={"images": [encoded_image], "health": "all", "similar_images": False},
        timeout=(15, 90),
    )
    if response.status_code == 401:
        raise PlantIdApiError("invalid_key")
    if response.status_code == 403:
        raise PlantIdApiError("access_denied")
    if response.status_code == 402:
        raise PlantIdApiError("credits")
    if response.status_code in (400, 422):
        raise PlantIdApiError("bad_request")
    if response.status_code == 429:
        raise PlantIdApiError("rate_limit")
    if response.status_code >= 500:
        raise PlantIdApiError("provider_unavailable")
    if response.status_code >= 400:
        raise PlantIdApiError("http_error", response.status_code)
    response.raise_for_status()
    try:
        payload = response.json()
    except (ValueError, TypeError) as error:
        raise PlantIdApiError("invalid_response") from error
    result = payload.get("result") or {}
    identification = {
        "plants": (result.get("classification") or {}).get("suggestions") or [],
        "conditions": (result.get("disease") or {}).get("suggestions") or [],
        "healthy": (result.get("is_healthy") or {}).get("binary"),
        "is_plant": (result.get("is_plant") or {}).get("binary"),
    }

    # Keep the result only in this visitor's Streamlit session, then ask the provider
    # to delete its stored identification. If deletion fails, the provider's retention
    # policy described above may apply.
    access_token = payload.get("access_token")
    if access_token:
        try:
            requests.delete(
                f"{PLANT_ID_API_URL}/{access_token}",
                headers={"Api-Key": api_key},
                timeout=(10, 20),
            ).raise_for_status()
            identification["provider_deleted"] = True
        except requests.RequestException:
            identification["provider_deleted"] = False
    else:
        identification["provider_deleted"] = False
    return identification


def _as_items(value):
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if item]
    return []


def render_plant_id_result(result: dict, target_language: str, translation_map: dict[str, str]) -> bool:
    """Display the provider's candidates and returned guidance without inventing doses."""
    plants = result.get("plants", [])[:3]
    conditions = result.get("conditions", [])[:3]
    if result.get("is_plant") is False:
        st.warning(tr("The provider does not recognize this image as a plant. Try a clear photo of the plant or affected leaf."))
        return False
    text_to_translate = []
    for suggestion in [*plants, *conditions]:
        details = suggestion.get("details") or {}
        text_to_translate.extend([suggestion.get("name", ""), details.get("local_name", "")])
        text_to_translate.extend(_as_items(details.get("common_names")))
        text_to_translate.extend(_as_items(details.get("cause")))
        text_to_translate.extend(_as_items(details.get("description")))
        treatment = details.get("treatment") or {}
        if isinstance(treatment, dict):
            for kind in ("biological", "chemical", "prevention"):
                text_to_translate.extend(_as_items(treatment.get(kind)))
    text_to_translate = list(dict.fromkeys(text for text in text_to_translate if text))
    translation_failed_local = False
    if target_language != "en" and text_to_translate:
        try:
            translation_map.update(translate_batch_cached(tuple(text_to_translate), target_language))
        except Exception:
            translation_failed_local = True

    if not plants:
        st.info(tr("The provider did not return a plant identification. Try a clearer photo showing the whole plant and a close view of the affected leaf."))
    else:
        with st.expander(tr("Plant identification"), expanded=True):
            for suggestion in plants:
                details = suggestion.get("details") or {}
                name = details.get("local_name") or suggestion.get("name") or tr("Unknown plant")
                common_names = _as_items(details.get("common_names"))
                translated_names = ", ".join(tr(item) for item in common_names)
                suffix = f" ({translated_names})" if translated_names else ""
                probability = float(suggestion.get("probability") or 0)
                st.write(f"**{tr(name)}{suffix}** — {probability:.1%}")

    if not conditions:
        st.info(tr("No health conditions were returned. This does not prove the plant is healthy."))
    else:
        with st.expander(tr("Possible health conditions"), expanded=True):
            for suggestion in conditions:
                details = suggestion.get("details") or {}
                name = details.get("local_name") or suggestion.get("name") or tr("Unknown condition")
                probability = float(suggestion.get("probability") or 0)
                st.markdown(f"**{tr(name)}** — {probability:.1%}")
                causes = _as_items(details.get("cause"))
                if causes:
                    st.markdown(f"**{tr('Provider-reported likely cause')}:** {'; '.join(tr(item) for item in causes)}")
                descriptions = _as_items(details.get("description"))
                if descriptions:
                    st.markdown(f"**{tr('Description')}**")
                    for description in descriptions:
                        st.write(tr(description))
                st.markdown(f"**{tr('Treatment guidance from Plant.id / Plant.health')}**")
                treatment = details.get("treatment") or {}
                treatment_found = False
                if isinstance(treatment, dict):
                    for key, label in (("biological", "Biological treatment"), ("chemical", "Chemical treatment"), ("prevention", "Prevention")):
                        items = _as_items(treatment.get(key))
                        if items:
                            treatment_found = True
                            st.markdown(f"**{tr(label)}**")
                            for item in items:
                                st.markdown(f"- {tr(item)}")
                if not treatment_found:
                    st.info(tr("No detailed treatment guidance was returned for this condition."))
                st.caption(tr("The provider does not return a verified local pesticide product label or exact application dose here. Do not infer a dose from general chemical-treatment advice."))
    st.caption(tr("Provider estimates can be wrong and do not confirm the exact pathogen. Compare the result with visible symptoms before acting."))
    st.markdown("Source: [Plant.id / Plant.health](https://www.kindwise.com/plant-health)")
    if not result.get("provider_deleted", False):
        st.caption(tr("The provider may retain this result according to its stated retention period."))
    return translation_failed_local


def pretty_label(label: str) -> str:
    crop, condition = label.split("___", maxsplit=1)
    crop = pretty_crop(crop)
    condition = condition.replace("_", " ").strip()
    condition = condition.replace("Haunglongbing", "Huanglongbing")
    return f"{crop}: {condition}"


def render_selected_condition(label: str, score: float, dose_region: str, target_language: str, translation_map: dict[str, str]) -> bool:
    """Render sourced care details only after the user selects a model candidate."""
    advice = json.loads(REMEDIES_PATH.read_text(encoding="utf-8"))
    recommendation = advice.get(label)
    detail_copy = []
    if recommendation:
        detail_copy.extend([recommendation["title"], recommendation["pathogen"]])
        detail_copy.extend(recommendation["steps"])
        detail_copy.extend(
            item["title"] for item in recommendation.get("treatment_sources", []) if isinstance(item, dict)
        )
        for item in recommendation.get("dose_guidance", []):
            detail_copy.extend(item.get(key, "") for key in ("target", "timing", "frequency", "reentry", "pre_harvest", "note"))
            detail_copy.append(item.get("source_title", ""))
            detail_copy.extend(
                source.get("title", "")
                for source in item.get("additional_sources", [])
                if isinstance(source, dict)
            )

    translation_failed_local = False
    if target_language != "en" and detail_copy:
        try:
            translation_map.update(translate_batch_cached(tuple(detail_copy), target_language))
        except Exception:
            translation_failed_local = True

    with st.container(border=True):
        match_col, score_col = st.columns([3, 1], vertical_alignment="center")
        with match_col:
            st.badge(tr("Selected possible match"), icon=":material/search:", color="blue")
            st.subheader(tr(pretty_label(label)))
        with score_col:
            st.metric(tr("Model score"), f"{score:.1%}", border=True)

    with st.expander(tr("Likely cause"), expanded=True, icon=":material/biotech:"):
        if "healthy" in label.lower():
            st.write(tr("The model matched a healthy class, so no disease pathogen is suggested. Keep monitoring new growth; the model can still miss problems."))
        elif recommendation:
            st.markdown(f"**{tr('Associated pathogen or pest')}:** {tr(recommendation['pathogen'])}")
            st.caption(tr("This is the cause commonly associated with the model's disease label. It is estimated from leaf appearance; the model does not identify the organism directly."))
            st.markdown(f"{tr('Condition reference')}: [{tr('Open source')}]({recommendation['source']})")
        else:
            st.write(tr("No reviewed pathogen mapping is available for this model label. Compare the visible symptoms with trusted crop-disease references before choosing a treatment."))

    with st.expander(tr("Treatment and prevention"), expanded=True, icon=":material/yard:"):
        if "healthy" in label.lower():
            st.write(tr("No disease treatment is suggested for a healthy-class match. Keep monitoring and retake a clear photo if symptoms develop."))
        elif recommendation:
            st.markdown(f"**{tr(recommendation['title'])}**")
            for step in recommendation["steps"]:
                st.markdown(f"- {tr(step)}")
            st.markdown(f"{tr('Care guidance')}: [{tr('Open source')}]({recommendation['source']})")
            treatment_sources = recommendation.get("treatment_sources", [])
            if not treatment_sources:
                treatment_source = recommendation.get("treatment_source")
                treatment_sources = [treatment_source] if treatment_source else []
            for treatment_source in treatment_sources:
                if isinstance(treatment_source, dict):
                    source_title = tr(treatment_source["title"])
                    source_url = treatment_source["url"]
                else:
                    source_title = tr("Treatment reference")
                    source_url = treatment_source
                if source_url and source_url != recommendation["source"]:
                    st.markdown(f"{tr('Treatment reference')}: [{source_title}]({source_url})")
        else:
            st.write(tr("This class does not have a reviewed, condition-specific remedy in the starter guide yet."))
            st.markdown(f"- {tr('Keep the plant separate from healthy plants when practical and avoid handling leaves while wet.')}")
            st.markdown(f"- {tr('Clean tools after use and take a clear photo of the symptoms.')}")
            st.markdown(f"- {tr('Do not apply a pesticide unless its label lists this crop and the suspected disease or pest.')}")
            st.warning(tr("This label has no reviewed treatment entry yet. Avoid pesticide use until the crop and visible symptoms match a product's registered label."))

    with st.expander(tr("Verified dose and usage"), expanded=False, icon=":material/science:"):
        if dose_region == "choose":
            st.info(tr("Choose a dose region above to see country-specific application details."))
        elif dose_region == "other":
            st.info(tr("No verified product dosage is available for the selected country/region yet."))
        elif "healthy" in label.lower():
            st.write(tr("No pesticide dose is suggested for a healthy-class result."))
        elif not recommendation or not recommendation.get("dose_guidance"):
            st.info(tr("No exact dose from an official crop-and-disease source is available here for this label. The app will not estimate pesticide rates or reuse a dose from another crop."))
        else:
            st.warning(tr("These rates are India-specific examples tied to the linked sources. Apply them only if the exact product's current Indian label lists this crop and disease, and follow that label if details differ. Never mix products. A trained adult applicator must follow the label's protective equipment, re-entry, and harvest requirements. Do not use these figures outside India."))
            for option in recommendation["dose_guidance"]:
                st.markdown(f"**{option['product']}**")
                st.write(f"**{tr('Target crop and disease')}:** {tr(option['target'])}")
                st.write(f"**{tr('Dose')}:** {option['rate']}")
                if option.get("water_volume"):
                    st.write(f"**{tr('Water volume')}:** {option['water_volume']}")
                for key, label_text in (
                    ("timing", "Timing"),
                    ("frequency", "Frequency"),
                    ("reentry", "Re-entry period"),
                    ("pre_harvest", "Pre-harvest interval"),
                ):
                    if option.get(key):
                        st.write(f"**{tr(label_text)}:** {tr(option[key])}")
                if option.get("note"):
                    st.caption(f"{tr('Application note')}: {tr(option['note'])}")
                st.markdown(f"{tr('Source label')}: [{tr(option['source_title'])}]({option['source_url']})")
                for source in option.get("additional_sources", []):
                    st.markdown(f"{tr('Additional source')}: [{tr(source['title'])}]({source['url']})")
    return translation_failed_local


upload_option = tr("Upload a photo")
camera_option = tr("Take a photo")
with st.container(border=True):
    st.subheader(tr("Add a leaf photo"), icon=":material/add_a_photo:")
    st.caption(tr("Choose a photo or use your camera to take a clear, close picture of one leaf."))
    if using_plant_api:
        st.caption(tr("The cloud provider receives this photo only after you agree below. Results are estimates; exact local pesticide labels and doses are not supplied by this check."))
    else:
        st.caption(tr("Plant photos are uploaded to the app server for analysis; this demo does not save them to permanent storage."))
        crop_codes = sorted({name.split("___", maxsplit=1)[0] for name in MODEL_CLASS_NAMES})
        crop_filter = st.selectbox(
            tr("Crop in photo (optional)"),
            options=["__not_sure__", *crop_codes],
            format_func=lambda crop: tr("Not sure") if crop == "__not_sure__" else tr(pretty_crop(crop)),
            key="crop_filter",
        )
        st.caption(tr("Select a crop to narrow the candidate list. This does not confirm a disease."))
    photo_source = st.segmented_control(
        tr("Photo source"),
        options=[upload_option, camera_option],
        default=upload_option,
        key=f"photo_source_{target_language}",
    )
    if photo_source == camera_option:
        uploaded = st.camera_input(
            tr("Take a leaf photo"),
            help=tr("Allow camera access, frame one leaf clearly, then capture it."),
            resolution="720p",
        )
    else:
        uploaded = st.file_uploader(
            tr("Choose a leaf photo"),
            type=["jpg", "jpeg", "png"],
        )

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    with st.container(border=True):
        st.image(image, caption=tr("Uploaded leaf photo"), alt=tr("Leaf photo submitted for classification"), width="stretch")

    if using_plant_api:
        image_key = hashlib.sha256(uploaded.getvalue()).hexdigest()[:20]
        st.info(tr("This optional check sends this photo to Plant.id / Plant.health. The provider may store results for up to six months; AgriVision requests deletion after getting the result. Each request may consume API credits and could incur charges. Use the local demo if you do not want to share this photo."))
        if plant_api_key:
            cloud_consent = st.checkbox(
                tr("I agree to send this photo to Plant.id / Plant.health for analysis."),
                key=f"plant_api_consent_{image_key}",
            )
            if not cloud_consent:
                st.info(tr("The photo has not been sent. Agree above to use the cloud check."))
            else:
                key_fingerprint = hashlib.sha256(plant_api_key.encode("utf-8")).hexdigest()[:8]
                result_key = f"plant_api_result_{image_key}_{key_fingerprint}"
                if result_key not in st.session_state:
                    try:
                        with st.spinner(tr("Sending this photo to Plant.id / Plant.health for analysis...")):
                            st.session_state[result_key] = plant_id_assessment(image, plant_api_key)
                    except PlantIdApiError as error:
                        st.session_state[result_key] = {
                            "error": error.category,
                            "status": error.status_code,
                        }
                    except requests.RequestException:
                        st.session_state[result_key] = {"error": "network"}
                    except (ValueError, KeyError, TypeError):
                        st.session_state[result_key] = {"error": "invalid_response"}
                api_result = st.session_state[result_key]
                if api_result.get("error"):
                    error_copy = {
                        "invalid_key": "Plant.id rejected the API key (HTTP 401). Check that the key in Streamlit secrets is active and copied correctly.",
                        "access_denied": "Plant.id denied access (HTTP 403). Check that the key and provider account are enabled for this API.",
                        "credits": "Plant.id reports a billing or credit problem (HTTP 402). Check the provider account's available credits and billing.",
                        "bad_request": "Plant.id rejected the request (HTTP 400/422). Check that the key supports API v3 and review the deployment logs.",
                        "rate_limit": "Plant.id rate limit reached (HTTP 429). Wait a few minutes before trying again.",
                        "provider_unavailable": "Plant.id is temporarily unavailable (HTTP 5xx). Try again later.",
                        "network": "AgriVision could not reach Plant.id. Check the app's network connection and try again.",
                        "invalid_response": "Plant.id returned an unexpected response. The app owner should check the deployment logs.",
                    }
                    if api_result["error"] is True:
                        st.error(tr("A previous cloud request failed before detailed errors were shown. Click Try again to send this photo again and see the provider's specific response. The retry may use API credits."))
                    elif api_result["error"] == "http_error" and api_result.get("status"):
                        message = tr("Plant.id returned an HTTP error. Check the API configuration and provider account.")
                        st.error(f"{message} (HTTP {api_result['status']})")
                    else:
                        st.error(tr(error_copy.get(api_result["error"], "Plant.id returned an HTTP error. Check the API configuration and provider account.")))
                    if st.button(tr("Try again"), key=f"plant_api_retry_{image_key}"):
                        st.session_state.pop(result_key, None)
                        st.rerun()
                else:
                    translation_failed = translation_failed or render_plant_id_result(
                        api_result, target_language, translation_map
                    )
    elif not LABELS_PATH.exists():
        st.error(tr("The model label file is missing from the deployment."))
    else:
        try:
            with st.spinner(tr("Preparing the AI model for the first prediction; this may take a minute...")):
                model_path = ensure_pretrained_model(str(MODEL_PATH))
        except Exception:
            model_path = None

        if model_path is None:
            st.error(tr("The model could not be prepared. Refresh and try again. If it keeps failing, the app owner should check the deployment logs."))
        else:
            with st.spinner(tr("Comparing the image with the model's 38 labels...")):
                session = load_model(model_path)
                all_predictions = predict(session, image, MODEL_CLASS_NAMES)
            if crop_filter != "__not_sure__":
                all_predictions = [
                    item for item in all_predictions if item[0].split("___", maxsplit=1)[0] == crop_filter
                ]
            predictions = all_predictions[:5]
            if not predictions:
                st.warning(tr("No matching labels for the selected crop. Try Not sure."))
            else:
                candidate_copy = [pretty_label(item_label) for item_label, _ in predictions]
                if target_language != "en":
                    try:
                        translation_map.update(translate_batch_cached(tuple(candidate_copy), target_language))
                    except Exception:
                        translation_failed = True

                image_key = hashlib.sha256(uploaded.getvalue()).hexdigest()[:12]
                scores_by_label = dict(predictions)
                with st.container(border=True):
                    st.subheader(tr("Possible matches"), icon=":material/search:")
                    for candidate, candidate_score in predictions:
                        st.write(f"{tr(pretty_label(candidate))} — {candidate_score:.1%}")
                    st.caption(tr("Scores are not calibrated probabilities. Use a clear, close photo of one leaf for better results."))
                    selected_label = st.selectbox(
                        tr("Choose a possible match to see care guidance"),
                        options=["__not_sure__", *[candidate for candidate, _ in predictions]],
                        format_func=lambda candidate: (
                            tr("Not sure / none of these")
                            if candidate == "__not_sure__"
                            else tr(pretty_label(candidate))
                        ),
                        key=f"candidate_{image_key}_{crop_filter}",
                    )
                    st.caption(tr("These are model suggestions, not diagnoses. Choose a match only if its crop and visible symptoms fit. If none fit, leave Not sure and do not use a disease-specific treatment or dose."))

                if selected_label == "__not_sure__":
                    st.info(tr("No disease-specific treatment or dose is shown until you select a candidate that fits. A leaf photo cannot confirm a pathogen."))
                else:
                    failed = render_selected_condition(
                        selected_label, scores_by_label[selected_label], dose_region, target_language, translation_map
                    )
                    translation_failed = translation_failed or failed

st.divider()
st.caption(tr("The bundled pretrained classifier is a Vision Transformer model hosted by Hugging Face, used here for a fast demo. The separate TensorFlow CNN training script is still available in train.py."))
if translation_failed:
    st.warning(tr("Some text could not be translated and is shown in English. Check your internet connection or choose English."))





