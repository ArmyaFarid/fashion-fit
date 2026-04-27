# Fashion Fit — Virtual Try-On

GAN-based virtual try-on system trained on the [VITON-HD](https://github.com/shadow2496/VITON-HD) dataset. Select a model photo and a clothing item to see the result.

## Project structure

```
production/
  api/            FastAPI backend
  model/          Generator architecture + inference
  preprocessing/  Image preprocessing pipeline
  checkpoints/    model weights (auto-downloaded on first run)
  data/
    image/        person model photos
    cloth/        clothing item photos
    agnostic/     preprocessed person masks
    dense-pose/   preprocessed body maps
  requirements.txt

frontend/         Vite + React + Tailwind UI
Dockerfile.backend
Dockerfile.frontend
docker-compose.yml
```

---

## Setup

### 1. Download the test data

Download the test data folder from Google Drive and extract it into `production/data/`:

**[Download test data](Yhttps://drive.google.com/drive/folders/1vELyVe058jgWU8LLUxBLRqw7N6k7YO8o?usp=sharing)**

After extraction the folder structure should look like:

```
production/data/
  image/        ← person photos
  cloth/        ← clothing photos
  agnostic/     ← preprocessed masks
  dense-pose/   ← preprocessed body maps
```

### 2. Build and launch

```bash
docker compose up --build
```

- UI  → http://localhost:5173
- API → http://localhost:8000

> **First build takes ~30–40 minutes** — detectron2 compiles C++ extensions from source.
> Subsequent builds are instant (Docker layer cache).

> **First startup downloads model weights automatically (~900 MB, needs internet):**
> - Generator checkpoint (~357 MB)
> - DensePose weights (~250 MB)
> - SegFormer segmentation model (~450 MB)
> - Background removal model (~180 MB)

---

## Running without Docker

```bash
# Install detectron2 (compiles from source — needs git + build tools)
pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git#subdirectory=projects/DensePose'

# Install remaining dependencies
pip install -r production/requirements.txt

# Start the API
cp production/.env.example production/.env
uvicorn production.api.main:app --host 0.0.0.0 --port 8000 --reload

# Start the frontend (separate terminal)
cd frontend && npm install && npm run dev
```

Open http://localhost:5173

---

## Environment variables (`production/.env`)

| Variable | Default | Description |
|---|---|---|
| `CHECKPOINT_PATH` | `./checkpoints/model.pth` | Generator checkpoint (auto-downloaded if missing) |
| `DEVICE` | auto | `cuda` or `cpu` |
| `DATA_DIR` | `./production/data` | Root of the data folder |

---

## API

| Endpoint | Method | Description |
|---|---|---|
| `/try-on` | POST | Try-on with uploaded photos (`person_image`, `cloth_image`) |
| `/try-on/dataset` | POST | Try-on with dataset images (`model_id`, `cloth_id`) |
| `/dataset/models` | GET | List available model photos |
| `/dataset/clothes` | GET | List available clothing photos |
| `/health` | GET | `{"status": "ok", "device": "..."}` |
