"""Streamlit app for pretrained plant leaf classification and safe next steps."""
import json
from pathlib import Path
import re
from urllib.parse import quote_plus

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
SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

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
    "Upload or take a leaf photo to see the closest matching crop and condition, its commonly associated cause, and prevention guidance.",
    "Leaf photo", "AI estimate", "Care steps", "Add a leaf photo", "Closest match",
    "Choose a photo or use your camera to take a clear, close picture of one leaf.",
    "Plant photos are uploaded to the app server for analysis; this demo does not save them to permanent storage.",
    "This demo recognizes only its 38 known PlantVillage labels. It estimates a label from appearance; it does not directly detect a pathogen or diagnose arbitrary plants. Use the treatment panel only when the plant and symptoms fit the predicted class.",
    "Translations use Google Translate for text only. Your uploaded photo is not sent to the translation service.",
    "Photo source", "Upload a photo", "Take a photo", "Take a leaf photo",
    "Allow camera access, frame one leaf clearly, then capture it.", "Choose a leaf photo",
    "Uploaded leaf photo", "Leaf photo submitted for classification",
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
    "Other likely matches",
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
    "Official research finder", "Search official research and pesticide-label sources using your crop, location, and symptom details.", "Crop", "State / union territory",
    "District", "Growth stage", "Observed symptoms and details",
    "Pesticide product / formulation to check (optional)", "Find official sources",
    "Describe the plant and its symptoms first. Add a crop and location for more relevant sources.",
    "When you open a search, your crop, location, symptom, stage, product, and any model-label terms are sent to Google Search. The photo itself is not sent. Avoid personal information.",
    "Official source searches", "IARI", "ICAR", "KAU", "PPQS / CIBRC pesticide labels",
    "IARI (official site)", "ICAR (official site)", "KAU (official site)",
    "PPQS / CIBRC (pesticide labels)", "IARI Agromet Advisory (Delhi / NCR)", "KAU Agromet Advisory (Kerala)",
    "KAU Package of Practices", "Open source search", "ICAR official website",
    "These buttons open Google results restricted to the institution's official website. Check the source date and confirm that its crop and location match your case.",
    "For Kerala district advisories, KAU may be relevant. Its agricultural advisories are region-specific; compare recommendations with your own state and crop.",
    "Dose details in the app are shown only when an official cited record matches the crop and disease. A research advisory is not a pesticide label; follow the current Indian product label.",
    "Seedling / nursery", "Vegetative growth", "Flowering", "Fruit / grain development", "Mature / harvest", "Not sure",
    "e.g., tomato", "e.g., Thrissur",
    "Describe leaf spots, colour changes, affected plant parts, when it began, and recent weather.",
    "Enter the product name and formulation from its label, if known.",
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


dose_region_labels = {
    "choose": "Choose country/region",
    "india": "India (PPQS/CIBRC)",
    "other": "Other country/region",
}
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
    st.write(tr("Upload or take a leaf photo to see the closest matching crop and condition, its commonly associated cause, and prevention guidance."))
    st.caption(tr("This demo recognizes only its 38 known PlantVillage labels. It estimates a label from appearance; it does not directly detect a pathogen or diagnose arbitrary plants. Use the treatment panel only when the plant and symptoms fit the predicted class."))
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
    return sorted(zip(labels, scores.tolist()), key=lambda item: item[1], reverse=True)[:5]


def pretty_label(label: str) -> str:
    crop, condition = label.split("___", maxsplit=1)
    crop = crop.replace("_", " ").replace(",", "").replace("(including sour)", "").strip()
    condition = condition.replace("_", " ").strip()
    condition = condition.replace("Haunglongbing", "Huanglongbing")
    return f"{crop}: {condition}"


OFFICIAL_RESEARCH_SOURCES = [
    ("IARI", "iari.res.in"),
    ("ICAR", "icar.gov.in"),
    ("KAU", "kau.in"),
    ("PPQS / CIBRC pesticide labels", "ppqs.gov.in"),
]


def official_search_url(domain: str, query: str) -> str:
    """Create a query restricted to one official organization domain."""
    return "https://www.google.com/search?q=" + quote_plus(f"site:{domain} {query}")


upload_option = tr("Upload a photo")
camera_option = tr("Take a photo")
with st.container(border=True):
    st.subheader(tr("Add a leaf photo"), icon=":material/add_a_photo:")
    st.caption(tr("Choose a photo or use your camera to take a clear, close picture of one leaf."))
    st.caption(tr("Plant photos are uploaded to the app server for analysis; this demo does not save them to permanent storage."))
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

INDIAN_STATES_AND_UTS = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh", "Goa",
    "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala",
    "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya", "Mizoram", "Nagaland",
    "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura",
    "Uttar Pradesh", "Uttarakhand", "West Bengal", "Andaman and Nicobar Islands",
    "Chandigarh", "Dadra and Nagar Haveli and Daman and Diu", "Delhi",
    "Jammu and Kashmir", "Ladakh", "Lakshadweep", "Puducherry",
]
GROWTH_STAGES = ["Seedling / nursery", "Vegetative growth", "Flowering", "Fruit / grain development", "Mature / harvest", "Not sure"]
with st.container(border=True):
    st.subheader(tr("Official research finder"), icon=":material/travel_explore:")
    st.caption(tr("Search official research and pesticide-label sources using your crop, location, and symptom details."))
    st.caption(tr("When you open a search, your crop, location, symptom, stage, product, and any model-label terms are sent to Google Search. The photo itself is not sent. Avoid personal information."))
    with st.form("research_case_form", clear_on_submit=False):
        case_row_one = st.columns(2)
        with case_row_one[0]:
            case_crop = st.text_input(tr("Crop"), placeholder=tr("e.g., tomato"))
        with case_row_one[1]:
            case_state = st.selectbox(tr("State / union territory"), INDIAN_STATES_AND_UTS, index=12)
        case_row_two = st.columns(2)
        with case_row_two[0]:
            case_district = st.text_input(tr("District"), placeholder=tr("e.g., Thrissur"))
        with case_row_two[1]:
            case_stage = st.selectbox(tr("Growth stage"), GROWTH_STAGES, format_func=tr)
        case_symptoms = st.text_area(
            tr("Observed symptoms and details"),
            placeholder=tr("Describe leaf spots, colour changes, affected plant parts, when it began, and recent weather."),
            max_chars=700,
            height=110,
        )
        case_product = st.text_input(
            tr("Pesticide product / formulation to check (optional)"),
            placeholder=tr("Enter the product name and formulation from its label, if known."),
        )
        research_submit = st.form_submit_button(tr("Find official sources"), type="primary", width="stretch")
    research_case = {
        "crop": case_crop.strip(),
        "state": case_state,
        "district": case_district.strip(),
        "stage": case_stage,
        "symptoms": case_symptoms.strip(),
        "product": case_product.strip(),
    }

model_download_failed = False
if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    with st.container(border=True):
        st.image(image, caption=tr("Uploaded leaf photo"), alt=tr("Leaf photo submitted for classification"), width="stretch")
    try:
        with st.spinner(tr("Preparing the AI model for the first prediction; this may take a minute...")):
            model_path = ensure_pretrained_model(str(MODEL_PATH))
    except Exception:
        model_download_failed = True

predicted_label = None
if not LABELS_PATH.exists():
    st.error(tr("The model label file is missing from the deployment."))
elif uploaded is not None and model_download_failed:
    st.error(tr("The model could not be prepared. Refresh and try again. If it keeps failing, the app owner should check the deployment logs."))
elif uploaded is not None:
    with st.spinner(tr("Comparing the image with the model's 38 labels...")):
        session = load_model(model_path)
        class_names = json.loads(LABELS_PATH.read_text(encoding="utf-8-sig"))
        predictions = predict(session, image, class_names)
    label, score = predictions[0]
    predicted_label = label
    advice = json.loads(REMEDIES_PATH.read_text(encoding="utf-8-sig"))
    recommendation = advice.get(label)
    detail_copy = [pretty_label(item_label) for item_label, _ in predictions]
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
    if target_language != "en":
        try:
            translation_map.update(translate_batch_cached(tuple(detail_copy), target_language))
        except Exception:
            translation_failed = True
    with st.container(border=True):
        match_col, score_col = st.columns([3, 1], vertical_alignment="center")
        with match_col:
            st.badge(tr("Closest match"), icon=":material/search:", color="blue")
            st.subheader(tr(pretty_label(label)))
        with score_col:
            st.metric(tr("Model score"), f"{score:.1%}", border=True)
        st.caption(tr("Scores are not calibrated probabilities. Use a clear, close photo of one leaf for better results."))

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

    with st.expander(tr("Other likely matches"), icon=":material/search:"):
        for other_label, other_score in predictions[1:]:
            st.write(f"{tr(pretty_label(other_label))} — {other_score:.1%}")

if research_submit:
    st.session_state.pop("official_research_query", None)
    if not research_case["crop"] or not research_case["symptoms"]:
        st.error(tr("Describe the plant and its symptoms first. Add a crop and location for more relevant sources."))
    else:
        query_terms = [
            research_case["crop"], research_case["state"], research_case["district"],
            research_case["stage"], research_case["symptoms"], research_case["product"],
        ]
        if predicted_label:
            query_terms.append(pretty_label(predicted_label))
        st.session_state["official_research_query"] = " ".join(term for term in query_terms if term).strip()

research_query = st.session_state.get("official_research_query")
if research_query:
    with st.container(border=True):
        st.markdown(f"**{tr('Official source searches')}**")
        st.caption(tr("These buttons open Google results restricted to the institution's official website. Check the source date and confirm that its crop and location match your case."))
        source_cols = st.columns(2, gap="small")
        for index, (source_name, domain) in enumerate(OFFICIAL_RESEARCH_SOURCES):
            with source_cols[index % 2]:
                st.link_button(tr(source_name), official_search_url(domain, research_query), width="stretch")
        st.caption(tr("For Kerala district advisories, KAU may be relevant. Its agricultural advisories are region-specific; compare recommendations with your own state and crop."))
        direct_cols = st.columns(3, gap="small")
        direct_links = [
            ("IARI Agromet Advisory (Delhi / NCR)", "https://www.iari.res.in/bms/agromet/index.php"),
            ("KAU Agromet Advisory (Kerala)", "https://www.kau.in/aas-bulletin"),
            ("KAU Package of Practices", "https://pop.kau.in/"),
        ]
        for column, (title, url) in zip(direct_cols, direct_links):
            with column:
                st.link_button(tr(title), url, width="stretch")
        st.caption(tr("Dose details in the app are shown only when an official cited record matches the crop and disease. A research advisory is not a pesticide label; follow the current Indian product label."))

st.divider()
st.caption(tr("The bundled pretrained classifier is a Vision Transformer model hosted by Hugging Face, used here for a fast demo. The separate TensorFlow CNN training script is still available in train.py."))
if translation_failed:
    st.warning(tr("Some text could not be translated and is shown in English. Check your internet connection or choose English."))





