"""
predict.py
──────────
Inference script: predict the genre for a new (audio, lyrics) pair.

Usage examples:
    # Give both modalities (best accuracy):
    python predict.py --audio song.mp3 --lyrics song.txt

    # Audio only:
    python predict.py --audio song.mp3

    # Lyrics only (uses lyric embedding MLP):
    python predict.py --lyrics song.txt

    # Raw lyrics string directly:
    python predict.py --text "I used to roll the dice, fear the devil's eyes"

Output:
    Predicted genre : ROCK
    Confidence      : 87.3 %

    Top-3 predictions:
      1. ROCK            87.3 %
      2. METAL           8.1 %
      3. BLUES           2.4 %
"""

import argparse
import os
import pickle
import sys
import numpy as np

import config
from audio_features import extract_audio_features
from lyric_features  import load_lyrics, embed_lyrics_batch


# ─── Load models ──────────────────────────────────────────────────────────────

def _load(name: str):
    path = os.path.join(config.MODELS_DIR, f"{name}.pkl")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Model '{path}' not found. Run train.py first.")
    with open(path, "rb") as f:
        return pickle.load(f)


def _load_cache_data():
    cache_path = config.FEATURE_CACHE
    if not os.path.isfile(cache_path):
        raise FileNotFoundError(
            f"Feature cache '{cache_path}' not found. Run train.py first.")
    with open(cache_path, "rb") as f:
        return pickle.load(f)


# ─── Core prediction ──────────────────────────────────────────────────────────

def predict(audio_path: str = None,
            lyrics_path: str = None,
            text: str = None,
            model_type: str = "auto",
            top_k: int = 3):
    """
    Predict genre from audio path, lyrics path, raw text, or utilizing a specific model type.
    """
    cache = _load_cache_data()
    le = cache["label_encoder"]
    tfidf_pipeline = cache.get("tfidf_pipeline")
    svd_transformer = cache.get("svd_transformer")

    # Determine input plain text
    raw_text = None
    if lyrics_path or text:
        raw_text = text if text else load_lyrics(lyrics_path)

    # Auto model type selection
    if model_type == "auto":
        if audio_path and raw_text:
            model_type = "early_fusion_gated_mlp"
        elif audio_path:
            model_type = "audio_mlp"
        elif raw_text:
            model_type = "lyric_mlp"
        else:
            raise ValueError("Provide at least one input modality (audio or lyric text).")

    # Modality presence verification
    need_audio = model_type in ["audio_mlp", "cnn_audio_mel", "early_fusion_gated_mlp", "weighted_late_fusion_ensemble"]
    need_lyric = model_type in ["lyric_mlp", "tfidf_svm", "early_fusion_gated_mlp", "weighted_late_fusion_ensemble"]

    if need_audio and not audio_path:
        raise ValueError(f"Model '{model_type}' requires an audio file.")
    if need_lyric and not raw_text:
        raise ValueError(f"Model '{model_type}' requires lyrics or text input.")

    # Extract audio features
    audio_feats = None
    mel_img = None
    if need_audio:
        audio_feats = extract_audio_features(audio_path).reshape(1, -1)
        if model_type in ["cnn_audio_mel", "weighted_late_fusion_ensemble"]:
            from audio_features import extract_mel_spectrogram_image
            mel_img = extract_mel_spectrogram_image(audio_path).reshape(1, 3, config.N_MELS, config.MEL_IMG_FRAMES)

    # Extract lyric features
    lyric_emb = None
    if need_lyric:
        if model_type != "tfidf_svm":
            lyric_emb_raw = embed_lyrics_batch([raw_text], show_progress=False)
            if tfidf_pipeline is not None and svd_transformer is not None:
                X_tfidf = tfidf_pipeline.transform([raw_text])
                X_lsa = svd_transformer.transform(X_tfidf).astype(np.float32)
                lyric_emb = np.concatenate([lyric_emb_raw, X_lsa], axis=1)
            else:
                lyric_emb = lyric_emb_raw

    # Load model and predict
    model = _load(model_type)

    if model_type == "audio_mlp":
        probs = model.predict_proba(audio_feats)[0]
    elif model_type == "cnn_audio_mel":
        probs = model.predict_proba(mel_img)[0]
    elif model_type == "lyric_mlp":
        probs = model.predict_proba(lyric_emb)[0]
    elif model_type == "tfidf_svm":
        probs = model.predict_proba([raw_text])[0]
    elif model_type == "early_fusion_gated_mlp":
        probs = model.predict_proba(audio_feats, lyric_emb)[0]
    elif model_type == "weighted_late_fusion_ensemble":
        probs = model.predict_proba(audio_feats, mel_img, lyric_emb, [raw_text])[0]
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    top_idx  = np.argsort(probs)[::-1]
    top_preds = [(le.classes_[i], float(probs[i])) for i in top_idx[:top_k]]

    predicted_label = top_preds[0][0]
    confidence      = top_preds[0][1]

    return predicted_label, confidence, top_preds


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Predict genre from audio and/or lyrics")
    parser.add_argument("--audio",   type=str, default=None, help="Path to .mp3 file")
    parser.add_argument("--lyrics",  type=str, default=None, help="Path to .txt lyrics file")
    parser.add_argument("--text",    type=str, default=None, help="Raw lyrics string")
    parser.add_argument("--top",     type=int, default=3,    help="Show top-N predictions")
    args = parser.parse_args()

    if not any([args.audio, args.lyrics, args.text]):
        parser.print_help()
        sys.exit(1)

    label, conf, top_k = predict(
        audio_path=args.audio,
        lyrics_path=args.lyrics,
        text=args.text,
        top_k=args.top,
    )

    print(f"\n  Predicted genre : {label}")
    print(f"  Confidence      : {conf*100:.1f} %")
    print(f"\n  Top-{args.top} predictions:")
    for rank, (genre, prob) in enumerate(top_k, 1):
        bar = "█" * int(prob * 30)
        print(f"    {rank}. {genre:<20} {prob*100:5.1f} %  {bar}")
    print()


if __name__ == "__main__":
    main()
