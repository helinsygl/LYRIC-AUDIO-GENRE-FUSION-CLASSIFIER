"""
FastAPI backend for demo_ui.html.

Run:
  source venv/bin/activate
  uvicorn api_server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Optional

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import config
from data_loader import build_manifest
from predict import predict as predict_genre


app = FastAPI(title="Music Genre Classifier API", version="1.0")
app.mount("/static", StaticFiles(directory=os.path.dirname(__file__)), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"ok": True}

@app.get("/api/samples")
def samples():
    sample_list = []
    audio_root = os.path.join(config.MAIN_DATASET_ROOT, "Audio")
    lyrics_root = os.path.join(config.MAIN_DATASET_ROOT, "Lyrics")
    if not os.path.isdir(audio_root):
        return {"samples": []}

    for genre in config.GENRES:
        genre_audio_dir = os.path.join(audio_root, genre)
        genre_lyrics_dir = os.path.join(lyrics_root, genre)
        if not os.path.isdir(genre_audio_dir):
            continue
        files = sorted([f for f in os.listdir(genre_audio_dir) if f.lower().endswith('.mp3')])
        if not files:
            continue
        sample_file = files[0]
        stem = os.path.splitext(sample_file)[0]
        
        # Get audio path
        audio_rel_path = os.path.join(config.MAIN_DATASET_ROOT, 'Audio', genre, sample_file).replace(os.path.sep, '/')
        
        # Try to get lyrics
        lyrics_text = None
        if os.path.isdir(genre_lyrics_dir):
            lyrics_file = os.path.join(genre_lyrics_dir, stem + '.txt')
            if os.path.isfile(lyrics_file):
                try:
                    with open(lyrics_file, 'r', encoding='utf-8') as f:
                        lyrics_text = f.read()
                except:
                    lyrics_text = None
        
        sample_list.append({
            "name": f"{genre} sample",
            "genre": genre,
            "audio_url": f"/static/{audio_rel_path}",
            "lyrics": lyrics_text or "",
        })
        if len(sample_list) >= 8:
            break

    return {"samples": sample_list}


@app.get("/")
def root():
    # Serve the HTML UI directly at the root address
    ui_path = os.path.join(os.path.dirname(__file__), "demo_ui.html")
    if os.path.isfile(ui_path):
        return FileResponse(ui_path)
    return {
        "service": "Music Genre Classifier API",
        "health": "/api/health",
        "predict": "/api/predict",
        "results": "/api/results",
        "stats": "/api/stats",
        "docs": "/docs",
    }


@app.get("/api/results")
def results():
    path = os.path.join(config.RESULTS_DIR, "results_summary.json")
    if not os.path.isfile(path):
        return {"models": [], "path": path}
    with open(path, "r", encoding="utf-8") as f:
        models = json.load(f)
    return {"models": models, "path": path}


@app.get("/api/stats")
def stats():
    df_main = build_manifest(dataset_root=config.MAIN_DATASET_ROOT, max_per_genre=None)
    df_cross = build_manifest(dataset_root=config.CROSS_DATASET_ROOT, max_per_genre=None)
    return {
        "main": {
            "total": int(len(df_main)),
            "per_genre": df_main["genre"].value_counts().to_dict(),
        },
        "cross": {
            "total": int(len(df_cross)),
            "per_genre": df_cross["genre"].value_counts().to_dict(),
        },
        "genres": config.GENRES,
    }


@app.post("/api/predict")
async def predict(
    text: Optional[str] = Form(default=None),
    top_k: int = Form(default=6),
    audio: Optional[UploadFile] = File(default=None),
    model_type: str = Form(default="auto"),
):
    text = (text or "").strip()

    audio_path = None
    tmp_path = None
    try:
        if audio is not None:
            suffix = os.path.splitext(audio.filename or "")[1] or ".mp3"
            fd, tmp_path = tempfile.mkstemp(prefix="upload_", suffix=suffix)
            os.close(fd)
            with open(tmp_path, "wb") as f:
                f.write(await audio.read())
            audio_path = tmp_path

        label, conf, top = predict_genre(
            audio_path=audio_path,
            lyrics_path=None,
            text=text if text else None,
            model_type=model_type,
            top_k=int(top_k),
        )

        if audio_path and text:
            modality = "Multimodal (audio + lyrics)"
        elif audio_path:
            modality = "Audio only"
        else:
            modality = "Lyrics only"

        return {
            "label": label,
            "confidence": float(conf),
            "top_k": [{"genre": g, "prob": float(p)} for g, p in top],
            "modality": modality,
        }
    finally:
        if tmp_path and os.path.isfile(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

