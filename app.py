"""Run the Lung Cancer Detection FastAPI app with: python app.py

This file exists because the requested workflow is:
  python -m venv venv
  pip install -r requirements.txt
  python app.py
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import uvicorn


def load_fastapi_app():
    main_path = Path(__file__).parent / "app" / "main.py"
    spec = importlib.util.spec_from_file_location("lung_cancer_fastapi_main", main_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load app/main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.app


fastapi_app = load_fastapi_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    # reload=False avoids the root app.py vs app/ package name conflict and keeps user's desired command simple.
    uvicorn.run(fastapi_app, host="0.0.0.0", port=port, reload=False)
