import os
import sys
import uuid
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from predictor import LungCancerPredictor
from report import generate_report_pdf

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "..", "ml_model", "lung_cancer_efficientnet.pth")
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
ALLOWED_EXT = {"png", "jpg", "jpeg", "bmp", "tiff", "tif", "gif"}

os.makedirs(UPLOAD_DIR, exist_ok=True)
torch.set_num_threads(1)

predictor: LungCancerPredictor | None = None
startup_error: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor, startup_error
    try:
        predictor = LungCancerPredictor.get_instance(MODEL_PATH)
        startup_error = None
        print("Lung cancer model loaded ✓")
    except FileNotFoundError as e:
        startup_error = str(e)
        print(f"WARNING: {startup_error}")
    yield


app = FastAPI(title="Lung Cancer Detection", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={"model_loaded": predictor is not None})


@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    if predictor is None:
        return JSONResponse(
            {
                "error": "Model not loaded. Train first with: python train_model.py --epochs 12 --batch-size 16. "
                         "Then run: python app.py"
            },
            status_code=503,
        )

    ext = file.filename.rsplit(".", 1)[-1].lower() if file.filename and "." in file.filename else ""
    if ext not in ALLOWED_EXT:
        return JSONResponse({"error": "Invalid file type. Upload JPG, PNG, BMP, TIFF, or GIF."}, status_code=400)

    base_name = uuid.uuid4().hex
    filename = f"{base_name}.{ext}"
    filepath = os.path.join(UPLOAD_DIR, filename)

    contents = await file.read()
    if len(contents) > 20 * 1024 * 1024:
        return JSONResponse({"error": "File too large. Maximum upload size is 20 MB."}, status_code=400)
    with open(filepath, "wb") as f:
        f.write(contents)

    try:
        image = Image.open(filepath)
        result = predictor.predict(image, save_dir=UPLOAD_DIR, base_name=base_name)

        base_url = str(request.base_url).rstrip("/")
        result["base_name"] = base_name
        result["orig_ext"] = ext
        result["image_url"] = f"{base_url}/static/uploads/{filename}"

        # Unknown images are intentionally returned with HTTP 200 so the UI can show a medical-safe warning.
        if not result.get("accepted", True):
            return JSONResponse(result)

        for key, url_key in [
            ("heatmap_name", "heatmap_url"),
            ("overlay_name", "overlay_url"),
            ("lung_window_name", "lung_window_url"),
            ("pseudo_histo_name", "pseudo_histo_url"),
            ("edge_map_name", "edge_map_url"),
        ]:
            name = result.pop(key)
            result[url_key] = f"{base_url}/static/uploads/{name}"

        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": f"Prediction failed: {str(e)}"}, status_code=500)


@app.post("/report")
async def download_report(request: Request):
    data = await request.json()
    if data.get("unknown"):
        return JSONResponse({"error": "PDF report is not generated for unknown/rejected images."}, status_code=400)

    base_name = data.get("base_name", "")
    orig_ext = data.get("orig_ext", "")
    orig_path = os.path.join(UPLOAD_DIR, f"{base_name}.{orig_ext}")
    paths = {
        "overlay": os.path.join(UPLOAD_DIR, f"{base_name}_overlay.png"),
        "lung_window": os.path.join(UPLOAD_DIR, f"{base_name}_lung_window.png"),
        "pseudo_histo": os.path.join(UPLOAD_DIR, f"{base_name}_pseudo_histo.png"),
        "edge_map": os.path.join(UPLOAD_DIR, f"{base_name}_edge_map.png"),
    }

    try:
        pdf_bytes = generate_report_pdf(data, orig_path, paths)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": 'attachment; filename="lung_cancer_detection_report.pdf"'},
        )
    except Exception as e:
        return JSONResponse({"error": f"PDF generation failed: {str(e)}"}, status_code=500)


@app.get("/health")
async def health():
    return {"status": "ok" if predictor else "model_missing", "model_path": MODEL_PATH, "startup_error": startup_error}
