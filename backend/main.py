"""
Wastewater Microscopy API — FastAPI Backend
============================================

Endpoints:
    POST /analyze          — Upload image, queue analysis job, return job_id
    GET  /job/{job_id}     — Poll job status + full results when complete
    GET  /image/{job_id}/{filename} — Serve output images (annotated, crops)

SAM 2 model is loaded once at startup and reused across all requests.

Environment variables:
    SAM2_CHECKPOINT_DIR   Path to SAM 2 checkpoint directory (default: ./sam2/checkpoints)
    SAM2_MODEL_SIZE       tiny | small | base | large (default: large)
    VISION_MODEL          gpt-5.4 | gpt-5.4-mini | gpt-4o | claude-sonnet-4-6 (default: gpt-5.4)
    OPENAI_API_KEY        OpenAI key (used if VISION_MODEL starts with "gpt")
    ANTHROPIC_API_KEY     Anthropic key (used if VISION_MODEL starts with "claude")
"""

import os
import shutil
import threading
import traceback
import uuid
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from pipeline import load_sam2, run_pipeline

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(title="SludgeViz API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# SAM 2 model — loaded once at startup
# ---------------------------------------------------------------------------

SAM2_MODEL = None
SAM2_DEVICE = None
SAM2_LOAD_ERROR = None
_sam2_lock = threading.Lock()


@app.on_event("startup")
def startup_load_sam2():
    global SAM2_MODEL, SAM2_DEVICE, SAM2_LOAD_ERROR
    checkpoint_dir = os.environ.get("SAM2_CHECKPOINT_DIR", "sam2/checkpoints")
    model_size = os.environ.get("SAM2_MODEL_SIZE", "large")
    try:
        print(f"Loading SAM 2 ({model_size}) from {checkpoint_dir}...")
        SAM2_MODEL, SAM2_DEVICE = load_sam2(model_size, checkpoint_dir)
        print(f"SAM 2 loaded on {SAM2_DEVICE}")
    except Exception as e:
        SAM2_LOAD_ERROR = str(e)
        print(f"WARNING: SAM 2 failed to load: {e}")
        print("The server will run but /analyze will return an error until SAM 2 is available.")


# ---------------------------------------------------------------------------
# Job store (in-memory)
# ---------------------------------------------------------------------------

# job_id -> {status, progress, stage, result, error, output_dir}
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()

OUTPUTS_DIR = Path("outputs")
OUTPUTS_DIR.mkdir(exist_ok=True)

UPLOADS_DIR = Path("uploads")
UPLOADS_DIR.mkdir(exist_ok=True)


def _update_job(job_id: str, **kwargs):
    with JOBS_LOCK:
        JOBS[job_id].update(kwargs)


# ---------------------------------------------------------------------------
# Background pipeline runner
# ---------------------------------------------------------------------------

def _run_job(
    job_id: str,
    image_path: str,
    output_dir: str,
    vision_model: str,
    api_key: str,
    sam2_params: dict,
):
    def progress_cb(stage: str, pct: int):
        _update_job(job_id, stage=stage, progress=pct)

    try:
        _update_job(job_id, status="running", stage="starting", progress=0)

        result = run_pipeline(
            image_path=image_path,
            output_dir=output_dir,
            sam2_model=SAM2_MODEL,
            device=SAM2_DEVICE,
            vision_model=vision_model,
            api_key=api_key,
            progress_cb=progress_cb,
            **sam2_params,
        )

        # Store relative paths so frontend can fetch images via /image endpoint
        result["annotated_image_url"] = f"/image/{job_id}/annotated.png"

        _update_job(job_id, status="complete", progress=100, stage="done", result=result)

    except Exception as e:
        _update_job(job_id, status="error", error=str(e), traceback=traceback.format_exc())


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "sam2_loaded": SAM2_MODEL is not None,
        "sam2_error": SAM2_LOAD_ERROR,
        "openai_key_configured": bool(os.environ.get("OPENAI_API_KEY")),
        "anthropic_key_configured": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "google_key_configured": bool(os.environ.get("GOOGLE_API_KEY")),
    }


@app.post("/analyze")
async def analyze(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(...),
    vision_model: str = Form(default="gpt-5.4"),
    api_key: str = Form(default=""),
    points_per_side: int = Form(default=32),
    pred_iou_thresh: float = Form(default=0.70),
    stability_score_thresh: float = Form(default=0.80),
    min_mask_region_area: int = Form(default=50),
    padding: int = Form(default=15),
    containment_thresh: float = Form(default=0.60),
    confidence_threshold: float = Form(default=0.50),
):
    if SAM2_MODEL is None:
        raise HTTPException(
            status_code=503,
            detail=f"SAM 2 model not loaded. {SAM2_LOAD_ERROR or 'Check server logs.'}",
        )

    # Resolve API key: form field takes priority, then env var
    if not api_key:
        if vision_model.startswith("claude"):
            env_var = "ANTHROPIC_API_KEY"
        elif vision_model.startswith("gemini"):
            env_var = "GOOGLE_API_KEY"
        else:
            env_var = "OPENAI_API_KEY"
        api_key = os.environ.get(env_var, "")
    if not api_key:
        raise HTTPException(status_code=400, detail="No API key provided. Add it in the UI or set OPENAI_API_KEY / ANTHROPIC_API_KEY in backend/.env")

    # Validate file type
    suffix = Path(image.filename).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}:
        raise HTTPException(status_code=400, detail=f"Unsupported image format: {suffix}")

    # Save uploaded image
    job_id = str(uuid.uuid4())
    upload_path = UPLOADS_DIR / f"{job_id}{suffix}"
    with open(upload_path, "wb") as f:
        shutil.copyfileobj(image.file, f)

    output_dir = str(OUTPUTS_DIR / job_id)
    os.makedirs(output_dir, exist_ok=True)

    with JOBS_LOCK:
        JOBS[job_id] = {
            "status": "queued",
            "stage": "queued",
            "progress": 0,
            "result": None,
            "error": None,
            "output_dir": output_dir,
        }

    sam2_params = {
        "points_per_side": points_per_side,
        "pred_iou_thresh": pred_iou_thresh,
        "stability_score_thresh": stability_score_thresh,
        "min_mask_region_area": min_mask_region_area,
        "padding": padding,
        "containment_thresh": containment_thresh,
        "confidence_threshold": confidence_threshold,
    }

    background_tasks.add_task(
        _run_job,
        job_id=job_id,
        image_path=str(upload_path),
        output_dir=output_dir,
        vision_model=vision_model,
        api_key=api_key,
        sam2_params=sam2_params,
    )

    return {"job_id": job_id, "status": "queued"}


@app.get("/job/{job_id}")
def get_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    response = {
        "job_id": job_id,
        "status": job["status"],
        "stage": job["stage"],
        "progress": job["progress"],
    }

    if job["status"] == "complete":
        response["result"] = job["result"]
    elif job["status"] == "error":
        response["error"] = job["error"]

    return JSONResponse(content=response)


@app.get("/image/{job_id}/{filename}")
def get_image(job_id: str, filename: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    # Prevent path traversal
    safe_name = Path(filename).name
    image_path = Path(job["output_dir"]) / safe_name

    # Also allow fetching crops
    if not image_path.exists():
        image_path = Path(job["output_dir"]) / "crops" / safe_name

    if not image_path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {safe_name}")

    return FileResponse(str(image_path))
