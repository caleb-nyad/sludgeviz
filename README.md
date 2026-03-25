# SludgeViz

Automated wastewater microscopy analysis pipeline. Detects and classifies every biological object in a brightfield microscopy image using SAM 2 for segmentation and a vision LLM for identification.

![Pipeline](docs/pipeline.png)

## What it does

1. **Upload** a microscopy image via the web UI
2. **SAM 2** automatically segments every object in the image — floc, filaments, protozoa, metazoa, debris — with no manual prompting required
3. Each region is cropped and sent in parallel to a **vision LLM** (Gemini 3 Flash by default) for classification against a defined wastewater biology taxonomy
4. Results are displayed as an **annotated image** with mask outlines and labels, alongside a per-region results table

---

## Pipeline architecture

```
Image
  └─► SAM 2 (automatic mask generation, MPS/GPU accelerated)
        └─► Containment filter (collapse colony sub-masks)
              └─► Per-region crops (masked + contextual)
                    └─► Vision LLM × N (parallel, 4 workers)
                          └─► Annotated image + results table
```

### Stage 1 — SAM 2 segmentation

SAM 2's `AutomaticMaskGenerator` samples a dense grid of prompt points across the image and generates masks for every detected object. No prior knowledge of what's in the image is needed.

A **containment filter** then removes masks that are mostly inside a larger mask (e.g. individual ciliate bells within a colony), while respecting a maximum parent size limit so large background regions don't swallow distinct organisms.

### Stage 2 — Vision LLM classification

Each masked crop is sent to the configured vision model. Requests run in parallel (4 concurrent workers) using a thread pool. The LLM returns a structured JSON response with category, subcategory, confidence score, and morphology notes.

Regions with confidence below the threshold (default 0.5) or classified as DISMISS are excluded from the annotated output image.

---

## Taxonomy

### Filaments
| Subcategory |
|---|
| Microthrix parvicella |
| Beggiatoa |
| Sphaerotilus natans |
| Thiothrix |
| Nocardia |
| Haliscomenobacter hydrossis |
| Nostocoida limicola |
| Type 021N |
| Type 0041 |
| Unidentified Filament |

### Protozoa
| Subcategory |
|---|
| Stalked Ciliate |
| Free-swimming Ciliate |
| Flagellate |
| Free Amoeba |
| Testate Amoeba |

### Metazoa
| Subcategory |
|---|
| Rotifer |
| Tardigrade |
| Nematode |
| Bristleworm |
| Crustacean |

### Other categories
- **FLOC** — activated sludge floc (compact, diffuse, pin, dispersed, zoogleal)
- **DEBRIS** — non-biological material, grit, chemical precipitate, image artifact
- **DISMISS** — background, image edge, sub-component of a larger organism, or too ambiguous to label

---

## Setup

### Requirements
- Python 3.11+
- Apple Silicon Mac (MPS GPU) or NVIDIA GPU (CUDA)
- OpenAI, Google, or Anthropic API key

### 1. Create virtual environment

```bash
cd sludgeviz
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r backend/requirements.txt
pip install git+https://github.com/facebookresearch/sam2.git
```

### 3. SAM 2 checkpoint

Download the large checkpoint (recommended):

```bash
mkdir -p backend/sam2/checkpoints
wget -P backend/sam2/checkpoints \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
```

Or point to an existing checkpoint by setting `SAM2_CHECKPOINT_DIR` in `backend/.env`.

### 4. Configure environment

Copy the example and fill in your values:

```bash
cp backend/.env.example backend/.env
```

```env
SAM2_CHECKPOINT_DIR=/path/to/sam2/checkpoints
SAM2_MODEL_SIZE=large

VISION_MODEL=gemini-3-flash-preview

OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=AIza...
ANTHROPIC_API_KEY=sk-ant-...
```

Only the key for your chosen vision model is required.

### 5. Start the backend

```bash
cd backend
source ../.venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000
```

SAM 2 loads on startup (~10s). The server log will confirm the device: `SAM 2 loaded on mps`.

### 6. Open the frontend

Open `frontend/index.html` directly in your browser.

---

## Vision model options

| Model | Provider | Notes |
|---|---|---|
| `gemini-3-flash-preview` | Google | Default — fast, strong vision |
| `gemini-3.1-pro-preview` | Google | Slower, highest quality |
| `gemini-2.5-pro` | Google | Good balance |
| `gpt-5.4` | OpenAI | Excellent for microscopy |
| `gpt-4o` | OpenAI | Fallback if gpt-5.4 unavailable |
| `claude-sonnet-4-6` | Anthropic | Strong structured output |

---

## SAM 2 parameter guide

| Parameter | Default | Effect |
|---|---|---|
| Points per side | 32 | Grid density — higher finds more objects, slower. Try 64 for dense samples |
| Min area (px) | 400 | Minimum mask size — raise to filter noise, lower to catch small organisms |
| IoU threshold | 0.65 | SAM 2 mask confidence — lower to catch transparent organisms (water bears, nematodes) |
| Stability score | 0.75 | Mask consistency — lower for diffuse or transparent organisms |
| Crop padding (px) | 20 | Context around each crop sent to LLM |
| Colony containment | 0.60 | Fraction of overlap to merge sub-masks (e.g. ciliate colony heads) |
| Min confidence | 0.50 | LLM confidence threshold — regions below this are hidden from annotated output |

---

## Output

Each job saves to `backend/outputs/{job_id}/`:

```
annotated.png          — original image with mask outlines + LLM labels
sam2_masks.png         — raw SAM 2 segmentation (no classification)
results.json           — full classification results for all regions
crops/
    region_NNN.png         — contextual crop (background intact)
    region_NNN_masked.png  — white background outside mask (sent to LLM)
```

---

## Frontend

The single-page UI (`frontend/index.html`) communicates with the backend over HTTP. No build step required — open directly in a browser.

**Tabs:**
- **Compare** — original / SAM 2 raw segments / classified output side by side
- **Annotated** — full-size classified image
- **Results** — per-region table with crop thumbnail, category, subcategory, confidence, area, and LLM notes. Dismissed/low-confidence regions are shown dimmed.

API keys set in `backend/.env` are detected automatically on page load — the key field shows "set in .env" and can be left blank.
