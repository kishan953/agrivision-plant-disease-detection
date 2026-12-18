# AgriVision

AgriVision is a beginner-friendly plant leaf image classification demo with a probable-cause and treatment/prevention panel. The app uses a ready-made 38-class Vision Transformer model, downloaded automatically the first time a photo is submitted if it is not already present. `train.py` remains as a separate TensorFlow CNN learning exercise.

Predictions are educational estimates. The model recognizes only 38 known labels; it cannot identify arbitrary plants or directly detect a pathogen from a photo. Choose the crop filter to narrow candidates, then select a possible match only if the visible symptoms fit. Until you select one, AgriVision does not show disease-specific treatment or dose details. A selected match is still not a confirmed diagnosis.

The model author reports 69.1% top-1 accuracy on a 236-image PlantDoc field-photo test set (97% within the top five) and 99.1% on PlantVillage lab photos. Real field results can be wrong; see the [model card](https://huggingface.co/amritrajbhagat31/plant-disease-vit).

Treatment information is general integrated pest-management guidance for the selected candidate. Product registrations, crop labels, resistance, harvest intervals, and safety requirements differ by country and region. Viral diseases and citrus greening have no pesticide cure; the app says so directly. Dose details appear only when a cited source provides an exact crop-and-disease recommendation.

For pesticide use rates, choose the label region in the app; India is selected by default. India-specific dose records are shown only where an official source provides a crop-and-disease rate; other classes show that a dose is unavailable rather than guessing. Apply a rate only when the exact product's current Indian label lists that crop and disease. The current product label takes precedence, and these rates must not be used outside India.

## Language selector

Use the **Language / भाषा** selector at the top to translate the interface and visible treatment guidance into Hindi, Tamil, Telugu, Kannada, Malayalam, Bengali, Marathi, Gujarati, Punjabi, Urdu, Spanish, French, or Arabic. Translation uses a batched Google Translate request at runtime, so internet access is required for non-English languages. Only app text is sent to the translation service. Translations are cached during the session, and if translation is unavailable the app keeps the original English text.

## Quick start

Python 3.12 is recommended for this Windows setup. In PowerShell, from this folder:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe get_pretrained_model.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Upload or capture a clear, close photo of one leaf. AgriVision shows up to five possible model matches. Optionally filter by crop, then select a candidate to view its associated cause, general care guidance, and any dose supported by a cited source. The model download is about 89 MB and happens automatically the first time it is needed.

## Public deployment

AgriVision can be hosted free on [Streamlit Community Cloud](https://share.streamlit.io/). You need a GitHub account and a GitHub repository containing this project.

1. Push the project files to a **public GitHub repository**. `.gitignore` excludes the local virtual environment, working files, training images, model binary, and Streamlit secrets; the app downloads its model when needed.
2. Sign in to Community Cloud with GitHub and choose **Create app**.
3. Select the repository, `main` branch, and `app.py` entrypoint. Choose Python 3.12 in advanced settings.
4. Deploy. Community Cloud will provide a public `*.streamlit.app` link that anyone can open.

See the official [Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) for the current setup flow.

When deployed publicly, a submitted plant photo is uploaded to the app server for inference. This app code does not save photos to persistent storage. Avoid uploading photos that contain people or personal information.

## Optional: train the TensorFlow CNN

The `train.py` script reads class folders from `data/PlantVillage`, creates a training/validation split, and saves a CNN to `models/agrivision.keras`. Install the larger training-only dependencies with `pip install -r requirements-train.txt`. The included app uses the pretrained ONNX model for quick predictions; the CNN script is for learning and further development.

The PlantVillage images used for the optional training exercise are present in `work/PlantVillage-Dataset/raw/color`. Copy or link that folder to `data/PlantVillage` if you want to train locally; review the dataset's source terms before sharing any images. Do not upload the dataset to GitHub.

## Project files

- `app.py` — Streamlit interface, ONNX prediction, probable-cause panel, and treatment guidance.
- `get_pretrained_model.py` — downloads the ready-made model when needed.
- `models/pretrained_class_names.json` — model label order.
- `train.py` — optional TensorFlow CNN training script.
- `remedies.json` — reviewed cause mappings, prevention steps, and cautious treatment notes for the model's disease classes.
- `data/PlantVillage/` — optional class-folder dataset location.
- `models/` — model label files; the large ONNX model downloads automatically and is ignored by Git.

## Model source

The bundled demo model comes from [amritrajbhagat31/plant-disease-vit](https://huggingface.co/amritrajbhagat31/plant-disease-vit), with its inference behavior and class order taken from the author's [demo page](https://huggingface.co/spaces/amritrajbhagat31/plant-disease-detector). The model card reports 99.1% top-1 accuracy on PlantVillage and 69.1% on a 236-image PlantDoc field-photo test set; those figures are the author's reported results and may not match your images. The model is labeled MIT on its model page. Keep the model attribution if you use it.

## Taking a photo

Choose **Take a photo** in the app and allow camera access in the browser. On a phone, open the deployed app in a browser with camera permission; camera access generally requires HTTPS or localhost. You can always choose **Upload a photo** instead.


