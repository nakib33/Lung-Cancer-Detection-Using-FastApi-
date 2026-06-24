"""Download the IQ-OTH/NCCD Lung Cancer Dataset from Kaggle.

Before running, configure Kaggle credentials using one of these methods:
1) Put kaggle.json in ~/.kaggle/kaggle.json
2) Or set environment variables KAGGLE_USERNAME and KAGGLE_KEY

Run:
  python downloaddata.py
"""

from pathlib import Path
import zipfile

DATASET = "adityamahimkar/iqothnccd-lung-cancer-dataset"
OUT_DIR = Path("data")


def main():
    try:
        import kaggle
    except ImportError:
        raise SystemExit("Kaggle package not installed. Run: pip install kaggle")

    OUT_DIR.mkdir(exist_ok=True)
    print(f"Downloading {DATASET} into {OUT_DIR.resolve()} ...")
    kaggle.api.dataset_download_files(DATASET, path=str(OUT_DIR), unzip=False, quiet=False)

    for zip_path in OUT_DIR.glob("*.zip"):
        print(f"Extracting {zip_path.name} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(OUT_DIR)
        print("Done.")

    print("Dataset ready. Now train with: python train_model.py --epochs 12 --batch-size 16")


if __name__ == "__main__":
    main()
