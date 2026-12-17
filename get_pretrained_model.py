"""Download AgriVision's ready-to-use 38-class ONNX model."""
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "plant_disease.onnx"
MODEL_URL = "https://huggingface.co/amritrajbhagat31/plant-disease-vit/resolve/main/model_int8.onnx?download=true"


def main() -> None:
    MODEL.parent.mkdir(exist_ok=True)
    if MODEL.exists() and MODEL.stat().st_size > 80_000_000:
        print(f"Model already downloaded: {MODEL}")
        return
    print("Downloading the pretrained model (about 89 MB)...")
    urlretrieve(MODEL_URL, MODEL)
    print(f"Saved model to {MODEL}")


if __name__ == "__main__":
    main()
