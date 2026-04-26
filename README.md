# Fashion Fit — Virtual Try-On

GAN-based virtual try-on system (Pix2Pix / Res-UNet+). Upload a person photo and a clothing item, get back a photo of the person wearing that item.

## Project structure

```
production/
  api/            FastAPI backend  (/try-on, /health)
  model/          Generator architecture + inference
  preprocessing/  Image preprocessing pipeline
  checkpoints/    ← place your .pth file here
  requirements.txt
  .env.example

training/         Notebook code extracted into clean .py files
frontend/         Vite + React UI

Dockerfile.backend
Dockerfile.frontend
docker-compose.yml
```

## Prerequisites

- Python 3.10+
- Node 20+
- Docker + Docker Compose (optional)
- Your checkpoint file: `production/checkpoints/model.pth`

## Quick start with Docker

```bash
# 1. Place your checkpoint
cp your_checkpoint.pth production/checkpoints/model.pth

# 2. Copy env file
cp production/.env.example production/.env

# 3. Launch everything
docker-compose up --build
```

- API → http://localhost:8000
- UI  → http://localhost:5173

## Quick start without Docker

### Backend

```bash
cd /path/to/Fashion-fit/code

cp production/.env.example production/.env
# Edit .env: set CHECKPOINT_PATH to your .pth file

pip install -r production/requirements.txt

# On first run, controlnet-aux will download the DensePose ONNX model (~200 MB)
# rembg will download U2-Net (~170 MB)

uvicorn production.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Frontend

```bash
cd frontend

cp .env.example .env
npm install
npm run dev
```

Open http://localhost:5173

### Training (optional)

```bash
cd /path/to/Fashion-fit/code

cp training/.env.example training/.env
# Edit .env: set DATA_PATH to the VITON-HD dataset root

pip install -r training/requirements.txt
python -m training.train
```

## Checkpoint placement

```
production/
  checkpoints/
    model.pth       ← rename your file to model.pth
                       OR set CHECKPOINT_PATH in production/.env
```

## Environment variables

### `production/.env`

| Variable | Default | Description |
|---|---|---|
| `CHECKPOINT_PATH` | `./checkpoints/model.pth` | Path to Generator .pth file |
| `DEVICE` | auto | `cuda` or `cpu` |
| `PORT` | `8000` | API port |

### `frontend/.env`

| Variable | Default | Description |
|---|---|---|
| `VITE_API_URL` | `http://localhost:8000` | Backend URL |

## API

### `POST /try-on`

| Field | Type | Description |
|---|---|---|
| `person_image` | `UploadFile` | Photo of the person (JPEG/PNG) |
| `cloth_image`  | `UploadFile` | Photo of the clothing item (JPEG/PNG) |

Returns a `image/jpeg` response — the person wearing the clothing item.

### `GET /health`

Returns `{"status": "ok", "device": "cuda"}`.

## Preprocessing pipeline

The backend runs these steps automatically on every request:

1. **smart_pad** — pad both images to square using border color, resize to 256×256
2. **remove_cloth_background** — remove cloth background (rembg / U²-Net)
3. **generate_agnostic** — mask the torso clothing region (MediaPipe Pose)
4. **extract_dense_pose** — extract UV body map (controlnet-aux DensePose ONNX)

## Known limitations

| Limitation | Detail |
|---|---|
| CPU inference | ~10–30 s per image on CPU; <1 s on GPU |
| Image resolution | Model output is fixed at 256×256 |
| Agnostic quality | MediaPipe may miss coverage on unusual poses — use dataset agnostics for best results |
| Dense pose accuracy | ONNX model is slightly less accurate than full detectron2 DensePose on extreme poses |
| Model quality | Checkpoint is epoch 47/100 — not fully converged |
