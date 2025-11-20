# Story App

A minimal full-stack starter that exposes the existing Diffusers/ControlNet pipeline via a FastAPI backend and a Vite + React frontend.

## Backend

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# backend only
./run_dev.sh

# or start backend + frontend together (frontend on 5174)
../run_fullstack.sh
```

Environment variables (via `.env`) you may want to set:

- `SD_MODEL_PATH`: local checkpoint directory or safetensors file
- `HF_TOKEN`: Hugging Face token if the model needs auth
- `OLLAMA_BASE_URL`, `OLLAMA_MODEL`: for the story/blueprint generator
- `CONTROLNET_*_PATH`: point to custom ControlNet weights

## Frontend

```bash
cd frontend
npm install
npm run dev
```

The dev server proxies `/api` requests to `http://localhost:8004` by default.

If you deploy or preview the frontend without the Vite dev proxy, set `VITE_API_BASE_URL` in `frontend/.env` (for example `VITE_API_BASE_URL=http://localhost:8004/api`) so that browser requests go directly to the FastAPI backend.

## API Docs

Call `GET /api/docs` to receive a JSON list of every registered route if you need a quick overview without Swagger.
