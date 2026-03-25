"""
Wastewater Microscopy Pipeline — SAM 2 + Vision LLM Classification
====================================================================

Stage 1: SAM 2 automatic mask generation segments every object in the image.
Stage 2: Each cropped region is sent to a vision LLM for classification against
         a fixed taxonomy of wastewater biology. Labels are then applied back
         onto the original image's mask areas for visual output.

Supported vision models (set via VISION_MODEL env var or pass model= to classify):
    - "gpt-5.4"           (default — latest OpenAI, best vision quality, Mar 2026)
    - "gpt-5.4-mini"      (faster, cheaper, slightly lower accuracy)
    - "gpt-4o"            (fallback if gpt-5.4 unavailable on your API tier)
    - "claude-sonnet-4-6" (Anthropic alternative, strong structured output)
"""

import base64
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------

CATEGORIES = [
    "FILAMENT",   # Filamentous bacteria — specific species as subcategory
    "FLOC",       # Activated sludge floc (compact, diffuse, pin, dispersed, etc.)
    "PROTOZOA",   # Protozoan higher life — specific type as subcategory
    "METAZOA",    # Metazoan higher life — specific type as subcategory
    "DEBRIS",     # Non-biological material, grit, artifacts
    "DISMISS",    # Background, image edge, sub-component, or too ambiguous to label
]

# Valid subcategory values per category — used in the prompt to constrain the LLM
FILAMENT_TYPES = [
    "Microthrix parvicella",
    "Beggiatoa",
    "Sphaerotilus natans",
    "Thiothrix",
    "Nocardia",
    "Haliscomenobacter hydrossis",
    "Nostocoida limicola",
    "Type 021N",
    "Type 0041",
    "Unidentified Filament",
]

PROTOZOA_TYPES = [
    "Stalked Ciliate",
    "Free-swimming Ciliate",
    "Flagellate",
    "Free Amoeba",
    "Testate Amoeba",
]

METAZOA_TYPES = [
    "Rotifer",
    "Tardigrade",
    "Nematode",
    "Bristleworm",
    "Crustacean",
]

CLASSIFICATION_PROMPT = f"""You are an expert microbiologist specializing in wastewater treatment and activated sludge microbiology.

This is a cropped region from a brightfield microscopy image of a wastewater/activated sludge sample.

Classify this object using the category and subcategory lists below. You MUST choose a subcategory from the exact list provided for each category.

FILAMENT — filamentous bacteria. Subcategory must be one of:
  {", ".join(FILAMENT_TYPES)}

FLOC — activated sludge floc aggregate. Subcategory: describe structure (compact/ideal, diffuse/weak, pin floc, dispersed growth, zoogleal, etc.)

PROTOZOA — protozoan organism. Classify the whole colony or organism. Subcategory must be one of:
  {", ".join(PROTOZOA_TYPES)}
  If this crop is just one bell/head from a larger stalked ciliate colony rather than the whole colony, use DISMISS instead.

METAZOA — metazoan higher organism. Subcategory must be one of:
  {", ".join(METAZOA_TYPES)}

DEBRIS — non-biological material, grit, chemical precipitate, or image artifact. Subcategory: brief description.

DISMISS — use when the crop is background with no organism, the image border/edge, a fragment or sub-component of a larger organism already captured elsewhere, or too ambiguous to be worth labelling.

Respond ONLY with valid JSON in this exact format:
{{
    "category": "FILAMENT|FLOC|PROTOZOA|METAZOA|DEBRIS|DISMISS",
    "subcategory": "exact value from the list above, or null for DISMISS",
    "confidence": 0.85,
    "notes": "brief morphology observation or process implication, 1-2 sentences max"
}}

The confidence field must be a decimal number from 0.0 to 1.0 representing how certain you are of the classification."""


# ---------------------------------------------------------------------------
# SAM 2 — model loading and mask generation
# ---------------------------------------------------------------------------

def load_sam2(model_size: str = "large", checkpoint_dir: str = "sam2/checkpoints"):
    """Load SAM 2 model. Call once and reuse across requests."""
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    configs = {
        "tiny":  ("configs/sam2.1/sam2.1_hiera_t.yaml",  "sam2.1_hiera_tiny.pt"),
        "small": ("configs/sam2.1/sam2.1_hiera_s.yaml",  "sam2.1_hiera_small.pt"),
        "base":  ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"),
        "large": ("configs/sam2.1/sam2.1_hiera_l.yaml",  "sam2.1_hiera_large.pt"),
    }

    import torch
    model_cfg, ckpt_name = configs[model_size]
    checkpoint = os.path.join(checkpoint_dir, ckpt_name)
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    model = build_sam2(model_cfg, checkpoint, device=device, apply_postprocessing=False)
    return model, device


def generate_masks(
    image: np.ndarray,
    sam2_model,
    device: str,
    points_per_side: int = 32,
    pred_iou_thresh: float = 0.70,
    stability_score_thresh: float = 0.80,
    min_mask_region_area: int = 50,
) -> list:
    """
    Run SAM 2 automatic mask generation. Returns masks sorted by area desc
    so larger objects (floc, metazoa) appear first.

    Tuning guide for dense wastewater samples:
        points_per_side: 32 (default) → 64 for very dense samples (4x slower)
        pred_iou_thresh: lower to 0.6 to catch more low-confidence objects
        min_mask_region_area: raise to 200+ to filter debris/noise
    """
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    generator = SAM2AutomaticMaskGenerator(
        model=sam2_model,
        points_per_side=points_per_side,
        pred_iou_thresh=pred_iou_thresh,
        stability_score_thresh=stability_score_thresh,
        min_mask_region_area=min_mask_region_area,
        box_nms_thresh=0.7,
        crop_n_layers=1,
        crop_n_points_downscale_factor=2,
    )

    masks = generator.generate(image)
    masks = sorted(masks, key=lambda x: x["area"], reverse=True)
    return masks


# ---------------------------------------------------------------------------
# Containment filter — collapse sub-masks into their parent
# ---------------------------------------------------------------------------

def filter_contained_masks(
    masks: list,
    image_shape: tuple,
    containment_thresh: float = 0.6,
    max_parent_fraction: float = 0.15,
) -> list:
    """
    Remove masks that are mostly contained within a larger mask.

    This collapses over-segmentation of colonies (e.g., individual ciliate bells
    within a stalked ciliate colony) into a single parent mask, while preserving
    genuinely distinct adjacent organisms.

    containment_thresh: if this fraction of a mask's pixels lie inside a larger
    mask, it is considered a sub-component and dropped. Default 0.6 (60%).

    max_parent_fraction: masks covering more than this fraction of the total image
    area are NOT used as containment parents. Large diffuse masks (background,
    broad floc regions) would otherwise swallow distinct organisms like metazoa
    sitting inside them. Default 0.15 (15% of image).

    Masks are assumed sorted by area descending (largest first).
    """
    image_area = image_shape[0] * image_shape[1]
    max_parent_area = image_area * max_parent_fraction

    keep = []
    for mask in masks:
        seg = mask["segmentation"]
        area = int(seg.sum())
        is_subcomponent = False
        for larger in keep:
            # Skip large background/diffuse masks as parents
            if larger["area"] > max_parent_area:
                continue
            intersection = np.logical_and(seg, larger["segmentation"]).sum()
            if area > 0 and (intersection / area) >= containment_thresh:
                is_subcomponent = True
                break
        if not is_subcomponent:
            keep.append(mask)
    return keep


# ---------------------------------------------------------------------------
# Cropping
# ---------------------------------------------------------------------------

def crop_regions(
    image: np.ndarray,
    masks: list,
    output_dir: str,
    padding: int = 15,
) -> list:
    """
    Crop each detected region from the full image.

    Saves two versions per region:
        region_NNN.png        — contextual crop with background intact
        region_NNN_masked.png — white background outside the mask (cleaner for LLM)

    Returns list of crop metadata dicts.
    """
    os.makedirs(output_dir, exist_ok=True)
    h, w = image.shape[:2]
    crops = []

    for i, mask_data in enumerate(masks):
        bx, by, bw, bh = [int(v) for v in mask_data["bbox"]]

        x1 = max(0, bx - padding)
        y1 = max(0, by - padding)
        x2 = min(w, bx + bw + padding)
        y2 = min(h, by + bh + padding)

        crop = image[y1:y2, x1:x2].copy()

        # Masked version: isolate object on white background
        seg = mask_data["segmentation"][y1:y2, x1:x2]
        masked = crop.copy()
        masked[~seg] = 255

        crop_path = os.path.join(output_dir, f"region_{i:03d}.png")
        masked_path = os.path.join(output_dir, f"region_{i:03d}_masked.png")
        cv2.imwrite(crop_path, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        cv2.imwrite(masked_path, cv2.cvtColor(masked, cv2.COLOR_RGB2BGR))

        crops.append({
            "index": i,
            "crop_path": crop_path,
            "masked_path": masked_path,
            "bbox": [bx, by, bw, bh],
            "area": mask_data["area"],
            "predicted_iou": float(mask_data["predicted_iou"]),
            "stability_score": float(mask_data["stability_score"]),
        })

    return crops


# ---------------------------------------------------------------------------
# Raw SAM 2 mask visualisation (no classification labels)
# ---------------------------------------------------------------------------

def visualize_sam2_masks(image: np.ndarray, masks: list, output_path: str):
    """
    Draw all SAM 2 masks with random colors and region index numbers.
    Saved before classification so it's available immediately after segmentation.
    """
    annotated = image.copy()
    np.random.seed(42)
    colors = [tuple(int(c) for c in np.random.randint(60, 230, 3)) for _ in range(len(masks))]

    for i, (mask_data, color) in enumerate(zip(masks, colors)):
        seg = mask_data["segmentation"]
        overlay = np.zeros_like(annotated)
        overlay[seg] = color
        annotated = cv2.addWeighted(annotated, 1.0, overlay, 0.4, 0)

        seg_uint8 = seg.astype(np.uint8) * 255
        contours, _ = cv2.findContours(seg_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(annotated, contours, -1, color, 1)

        M = cv2.moments(seg_uint8)
        if M["m00"] > 0:
            cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
        else:
            bx, by, bw, bh = [int(v) for v in mask_data["bbox"]]
            cx, cy = bx + bw // 2, by + bh // 2
        cv2.putText(annotated, f"#{i}", (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    cv2.imwrite(output_path, cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))


# ---------------------------------------------------------------------------
# Annotated image
# ---------------------------------------------------------------------------

CATEGORY_COLORS = {
    "FILAMENT": (255, 100, 50),   # Orange-red
    "FLOC":     (80, 160, 255),   # Blue
    "PROTOZOA": (100, 220, 100),  # Green
    "METAZOA":  (220, 80, 220),   # Purple
    "DEBRIS":   (160, 160, 160),  # Grey
    "DISMISS":  (80, 80, 80),     # Dark grey — not drawn
}
DEFAULT_COLOR = (200, 200, 200)


def annotate_image(
    image: np.ndarray,
    masks: list,
    classifications: list,
    output_path: str,
    confidence_threshold: float = 0.5,
):
    """
    Draw colored mask overlays + bounding boxes + category labels on the image.
    Color-coded by category for quick visual scanning.
    """
    annotated = image.copy()

    for i, (mask_data, result) in enumerate(zip(masks, classifications)):
        c = result.get("classification", {})
        cat = c.get("category", "DISMISS")
        conf = float(c.get("confidence", 0.0))

        # Skip dismissed regions and anything below the confidence threshold
        if cat == "DISMISS" or conf < confidence_threshold:
            continue

        color = CATEGORY_COLORS.get(cat, DEFAULT_COLOR)

        # Semi-transparent mask fill
        seg = mask_data["segmentation"]
        overlay = np.zeros_like(annotated)
        overlay[seg] = color
        annotated = cv2.addWeighted(annotated, 1.0, overlay, 0.45, 0)

        # Mask outline
        seg_uint8 = seg.astype(np.uint8) * 255
        contours, _ = cv2.findContours(seg_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(annotated, contours, -1, color, 2)

        # Label at mask centroid
        M = cv2.moments(seg_uint8)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
        else:
            bx, by, bw, bh = [int(v) for v in mask_data["bbox"]]
            cx, cy = bx + bw // 2, by + bh // 2

        sub = c.get("subcategory") or ""
        label = f"#{result['index']} {cat}" + (f": {sub}" if sub else "") + f" ({conf:.0%})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        lx = max(0, cx - tw // 2)
        ly = max(th + 4, cy)
        cv2.rectangle(annotated, (lx - 2, ly - th - 3), (lx + tw + 4, ly + 2), (0, 0, 0), -1)
        cv2.putText(annotated, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    cv2.imwrite(output_path, cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
    return output_path


# ---------------------------------------------------------------------------
# Vision LLM classification
# ---------------------------------------------------------------------------

def _encode_image(path: str) -> tuple[str, str]:
    """Return (base64_data, media_type) for an image file."""
    ext = Path(path).suffix.lower()
    media_type = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}.get(ext, "image/png")
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8"), media_type


def _parse_json_response(text: str) -> dict:
    """Parse JSON from LLM response, tolerating markdown code fences."""
    clean = text.strip()
    if clean.startswith("```"):
        clean = clean.split("```")[1]
        if clean.startswith("json"):
            clean = clean[4:]
    clean = clean.strip().rstrip("`").strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        return {"category": "DISMISS", "subcategory": None, "confidence": 0.0, "notes": f"Parse error: {text[:120]}"}


def classify_with_gpt(crop_path: str, api_key: str, model: str = "gpt-5.4") -> dict:
    """Classify a crop using OpenAI GPT-4o vision."""
    import httpx

    image_data, media_type = _encode_image(crop_path)

    response = httpx.post(
        "https://api.openai.com/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "max_completion_tokens": 350,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{media_type};base64,{image_data}",
                                "detail": "high",
                            },
                        },
                        {"type": "text", "text": CLASSIFICATION_PROMPT},
                    ],
                }
            ],
        },
        timeout=30.0,
    )
    response.raise_for_status()
    text = response.json()["choices"][0]["message"]["content"]
    return _parse_json_response(text)


def classify_with_gemini(crop_path: str, api_key: str, model: str = "gemini-2.5-pro") -> dict:
    """Classify a crop using Google Gemini vision (AI Studio REST API)."""
    import httpx

    image_data, media_type = _encode_image(crop_path)

    # Strip "models/" prefix if present
    model_id = model.removeprefix("models/")

    response = httpx.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent",
        params={"key": api_key},
        headers={"Content-Type": "application/json"},
        json={
            "contents": [{
                "parts": [
                    {"inline_data": {"mime_type": media_type, "data": image_data}},
                    {"text": CLASSIFICATION_PROMPT},
                ]
            }],
            "generationConfig": {
                "maxOutputTokens": 600,
                "responseMimeType": "application/json",
            },
        },
        timeout=90.0,
    )
    response.raise_for_status()
    text = response.json()["candidates"][0]["content"]["parts"][0]["text"]
    return _parse_json_response(text)


def classify_with_claude(crop_path: str, api_key: str, model: str = "claude-sonnet-4-6") -> dict:
    """Classify a crop using Anthropic Claude vision."""
    import httpx

    image_data, media_type = _encode_image(crop_path)

    response = httpx.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": model,
            "max_tokens": 350,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": media_type, "data": image_data},
                        },
                        {"type": "text", "text": CLASSIFICATION_PROMPT},
                    ],
                }
            ],
        },
        timeout=30.0,
    )
    response.raise_for_status()
    text = response.json()["content"][0]["text"]
    return _parse_json_response(text)


def classify_region(crop_path: str, model: str, api_key: str) -> dict:
    """
    Route to the correct vision API based on model name.

    GPT models  → OpenAI API       (gpt-5.4, gpt-4o, etc.)
    Claude      → Anthropic API    (claude-sonnet-4-6, etc.)
    Gemini      → Google AI Studio (gemini-2.5-pro, gemini-2.5-flash, etc.)
    """
    if model.startswith("gpt"):
        return classify_with_gpt(crop_path, api_key, model)
    elif model.startswith("claude"):
        return classify_with_claude(crop_path, api_key, model)
    elif model.startswith("gemini"):
        return classify_with_gemini(crop_path, api_key, model)
    else:
        raise ValueError(f"Unknown model: {model}. Use gpt-5.4, claude-sonnet-4-6, or gemini-2.5-pro.")


# ---------------------------------------------------------------------------
# Full pipeline (called by FastAPI background task)
# ---------------------------------------------------------------------------

def run_pipeline(
    image_path: str,
    output_dir: str,
    sam2_model,
    device: str,
    vision_model: str,
    api_key: str,
    points_per_side: int = 32,
    pred_iou_thresh: float = 0.70,
    stability_score_thresh: float = 0.80,
    min_mask_region_area: int = 50,
    padding: int = 15,
    containment_thresh: float = 0.60,
    confidence_threshold: float = 0.50,
    progress_cb=None,
) -> dict:
    """
    Full two-stage pipeline. Returns a results dict suitable for JSON serialisation.

    progress_cb: optional callable(stage: str, pct: int) for live status updates.
    """
    def progress(stage, pct):
        if progress_cb:
            progress_cb(stage, pct)

    # Load image
    progress("loading", 2)
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    image = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # --- Stage 1: SAM 2 segmentation ---
    progress("segmenting", 5)
    masks = generate_masks(
        image, sam2_model, device,
        points_per_side=points_per_side,
        pred_iou_thresh=pred_iou_thresh,
        stability_score_thresh=stability_score_thresh,
        min_mask_region_area=min_mask_region_area,
    )

    # Remove sub-masks that are mostly contained within a larger mask.
    # Large background masks (>15% of image) are excluded as parents so they
    # don't swallow distinct organisms like metazoa sitting inside them.
    before = len(masks)
    masks = filter_contained_masks(masks, image_shape=image.shape, containment_thresh=containment_thresh)
    print(f"Containment filter: {before} → {len(masks)} masks")

    # Save raw SAM 2 visualisation immediately — visible in UI before classification finishes
    sam2_viz_path = os.path.join(output_dir, "sam2_masks.png")
    visualize_sam2_masks(image, masks, sam2_viz_path)
    progress("segmenting", 40)

    # Crop regions
    crops_dir = os.path.join(output_dir, "crops")
    crops = crop_regions(image, masks, crops_dir, padding=padding)
    progress("cropping", 45)

    # --- Stage 2: Vision LLM classification (parallel) ---
    n = len(crops)
    results = [None] * n
    completed_count = 0

    def _classify_one(crop):
        try:
            return classify_region(crop["masked_path"], vision_model, api_key)
        except Exception as e:
            return {
                "category": "DISMISS",
                "subcategory": None,
                "confidence": 0.0,
                "notes": f"Error: {str(e)[:100]}",
            }

    # 4 workers is a safe default — enough parallelism without hammering rate limits
    with ThreadPoolExecutor(max_workers=4) as executor:
        future_to_idx = {executor.submit(_classify_one, crop): i for i, crop in enumerate(crops)}
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            results[idx] = {**crops[idx], "classification": future.result()}
            completed_count += 1
            pct = 45 + int((completed_count / max(n, 1)) * 50)
            progress("classifying", pct)

    # --- Annotated output image ---
    progress("annotating", 96)
    annotated_path = os.path.join(output_dir, "annotated.png")
    annotate_image(image, masks, results, annotated_path, confidence_threshold=confidence_threshold)

    # Save full JSON results
    results_path = os.path.join(output_dir, "results.json")
    # Strip numpy types for JSON serialisation
    serialisable = json.loads(json.dumps(results, default=lambda o: int(o) if isinstance(o, np.integer) else float(o) if isinstance(o, np.floating) else str(o)))
    with open(results_path, "w") as f:
        json.dump(serialisable, f, indent=2)

    progress("done", 100)

    # Category summary
    summary = {}
    for r in results:
        cat = r["classification"].get("category", "UNKNOWN")
        summary[cat] = summary.get(cat, 0) + 1

    return {
        "total_regions": len(results),
        "summary": summary,
        "annotated_image": annotated_path,
        "results_json": results_path,
        "regions": serialisable,
    }
