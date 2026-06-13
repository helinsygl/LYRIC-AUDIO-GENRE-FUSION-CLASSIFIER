"""
audio_features.py
─────────────────
Extract acoustic features from .mp3 files using librosa.

Features extracted per song (all summarised as mean + std over time):
  • MFCC (40 coefficients)            →  80 dims
  • Delta MFCC                        →  80 dims
  • Chroma STFT (12 bins)             →  24 dims
  • Spectral contrast (7 bands)       →  14 dims
  • Mel-spectrogram (128 bins)        → 256 dims
  • Spectral centroid                 →   2 dims
  • Spectral rolloff                  →   2 dims
  • Zero-crossing rate                →   2 dims
  • Tempo (single scalar)             →   1 dim
  ──────────────────────────────────────────────
  Total audio feature vector         → 461 dims
"""

import os
import numpy as np
import librosa
from librosa.util import fix_length
import warnings
warnings.filterwarnings("ignore")

import config


def _load_segments(audio_path: str, sr: int, augment: bool = False):
    """
    Load three 15-second segments (Beginning, Middle/Chorus, End) efficiently.
    Avoids loading/decoding the entire audio file. Supports noise injection augmentation.
    """
    part_duration = config.SEGMENT_DURATION
    part_samples = int(part_duration * sr)
    
    try:
        duration = librosa.get_duration(path=audio_path)
    except Exception:
        duration = 0.0

    if duration <= part_duration * 3:
        y, _ = librosa.load(audio_path, sr=sr, mono=True)
        total_samples = len(y)
        if total_samples < part_samples:
            y = np.pad(y, (0, part_samples - total_samples), mode='constant')
            total_samples = len(y)
        y_beg = y[:part_samples]
        mid = total_samples // 2
        start_mid = max(0, mid - part_samples // 2)
        y_mid = y[start_mid:start_mid + part_samples]
        start_end = max(0, total_samples - part_samples)
        y_end = y[start_end:]
    else:
        y_beg, _ = librosa.load(audio_path, sr=sr, mono=True, offset=0.0, duration=part_duration)

        mid_time = duration / 2.0
        start_mid = max(0.0, mid_time - part_duration / 2.0)
        if start_mid + part_duration > duration:
            start_mid = max(0.0, duration - part_duration)
        y_mid, _ = librosa.load(audio_path, sr=sr, mono=True, offset=start_mid, duration=part_duration)

        start_end = max(0.0, duration - part_duration)
        y_end, _ = librosa.load(audio_path, sr=sr, mono=True, offset=start_end, duration=part_duration)

    def pad_if_short(y_seg):
        if len(y_seg) < part_samples:
            return np.pad(y_seg, (0, part_samples - len(y_seg)), mode='constant')
        return y_seg[:part_samples]

    y_beg = pad_if_short(y_beg)
    y_mid = pad_if_short(y_mid)
    y_end = pad_if_short(y_end)

    if augment:
        # Subtle Gaussian noise injection (standard MIR audio data augmentation)
        noise_factor = 0.005
        y_beg = y_beg + noise_factor * np.random.randn(len(y_beg))
        y_mid = y_mid + noise_factor * np.random.randn(len(y_mid))
        y_end = y_end + noise_factor * np.random.randn(len(y_end))

    return y_beg.astype(np.float32), y_mid.astype(np.float32), y_end.astype(np.float32)



def extract_single_segment_features(y: np.ndarray, sr: int) -> np.ndarray:
    """Extract 1-D feature vector for a single segment of audio."""
    feats = []

    # ── MFCC ──────────────────────────────────────────────────────────────────
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr,
        n_mfcc=config.N_MFCC,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH,
    )
    feats.extend(_stats(mfcc))   # 200 dims

    # ── Delta MFCC ────────────────────────────────────────────────────────────
    delta_mfcc = librosa.feature.delta(mfcc)
    feats.extend(_stats(delta_mfcc))   # 200 dims

    # ── Delta2 MFCC ───────────────────────────────────────────────────────────
    delta2_mfcc = librosa.feature.delta(mfcc, order=2)
    feats.extend(_stats(delta2_mfcc))   # 200 dims

    # ── Chroma STFT ───────────────────────────────────────────────────────────
    chroma = librosa.feature.chroma_stft(
        y=y, sr=sr,
        n_chroma=config.N_CHROMA,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH,
    )
    feats.extend(_stats(chroma))   # 60 dims

    # ── Chroma CENS ───────────────────────────────────────────────────────────
    chroma_cens = librosa.feature.chroma_cens(
        y=y, sr=sr,
        n_chroma=config.N_CHROMA,
        hop_length=config.HOP_LENGTH,
    )
    feats.extend(_stats(chroma_cens))   # 60 dims

    # ── Spectral Contrast ─────────────────────────────────────────────────────
    contrast = librosa.feature.spectral_contrast(
        y=y, sr=sr,
        n_bands=config.N_CONTRAST,
        fmin=40.0,
        hop_length=config.HOP_LENGTH,
    )
    feats.extend(_stats(contrast))   # 40 dims (8 rows * 5 stats)

    # ── Mel-spectrogram ───────────────────────────────────────────────────────
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr,
        n_mels=config.N_MELS,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    feats.extend(_stats(mel_db))   # 640 dims

    # ── Spectral Centroid ─────────────────────────────────────────────────────
    centroid = librosa.feature.spectral_centroid(
        y=y, sr=sr,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH,
    )
    feats.extend(_stats(centroid))   # 5 dims

    # ── Spectral Bandwidth ────────────────────────────────────────────────────
    bandwidth = librosa.feature.spectral_bandwidth(
        y=y, sr=sr,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH,
    )
    feats.extend(_stats(bandwidth))   # 5 dims

    # ── Spectral Flatness ─────────────────────────────────────────────────────
    flatness = librosa.feature.spectral_flatness(
        y=y,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH,
    )
    feats.extend(_stats(flatness))   # 5 dims

    # ── Spectral Rolloff ──────────────────────────────────────────────────────
    rolloff = librosa.feature.spectral_rolloff(
        y=y, sr=sr,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH,
    )
    feats.extend(_stats(rolloff))   # 5 dims

    # ── Zero-Crossing Rate ────────────────────────────────────────────────────
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=config.HOP_LENGTH)
    feats.extend(_stats(zcr))   # 5 dims

    # ── RMS Energy ────────────────────────────────────────────────────────────
    rms = librosa.feature.rms(y=y, hop_length=config.HOP_LENGTH)
    feats.extend(_stats(rms))   # 5 dims

    # ── Tonnetz ───────────────────────────────────────────────────────────────
    y_harmonic = librosa.effects.harmonic(y)
    tonnetz = librosa.feature.tonnetz(y=y_harmonic, sr=sr)
    feats.extend(_stats(tonnetz))   # 30 dims

    # ── Tempo ─────────────────────────────────────────────────────────────────
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    feats.append(float(tempo) if np.isscalar(tempo) else float(tempo[0]))   # 1 dim

    return np.array(feats, dtype=np.float32)


def extract_audio_features(audio_path: str, augment: bool = False) -> np.ndarray:
    """
    Load an audio file and return a concatenated 1-D feature vector
    across three 15-second segments (Beginning, Middle/Chorus, End).
    Returns a zero vector of the correct length on failure.
    """
    try:
        y_beg, y_mid, y_end = _load_segments(audio_path, config.SAMPLE_RATE, augment=augment)
    except Exception as e:
        print(f"[audio_features] ERROR loading {audio_path}: {e}")
        return np.zeros(_feature_dim(), dtype=np.float32)

    try:
        feats_beg = extract_single_segment_features(y_beg, config.SAMPLE_RATE)
        feats_mid = extract_single_segment_features(y_mid, config.SAMPLE_RATE)
        feats_end = extract_single_segment_features(y_end, config.SAMPLE_RATE)
        return np.concatenate([feats_beg, feats_mid, feats_end], axis=0)
    except Exception as e:
        print(f"[audio_features] ERROR extracting features from {audio_path}: {e}")
        return np.zeros(_feature_dim(), dtype=np.float32)


def extract_mel_spectrogram_image(audio_path: str, augment: bool = False) -> np.ndarray:
    """
    Return a fixed-size log-mel image for CNN input: (3, N_MELS, MEL_IMG_FRAMES).
    The three channels represent: Beginning, Middle/Chorus, and End segments.
    """
    try:
        y_beg, y_mid, y_end = _load_segments(audio_path, config.SAMPLE_RATE, augment=augment)
    except Exception as e:
        print(f"[audio_features] ERROR loading for mel image {audio_path}: {e}")
        return np.zeros((3, config.N_MELS, config.MEL_IMG_FRAMES), dtype=np.float32)

    imgs = []
    for y in [y_beg, y_mid, y_end]:
        mel = librosa.feature.melspectrogram(
            y=y,
            sr=config.SAMPLE_RATE,
            n_mels=config.N_MELS,
            n_fft=config.N_FFT,
            hop_length=config.HOP_LENGTH,
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_db = fix_length(mel_db, size=config.MEL_IMG_FRAMES, axis=1)

        # Per-sample normalisation for stable CNN training
        mel_db = (mel_db - np.mean(mel_db)) / (np.std(mel_db) + 1e-8)
        imgs.append(mel_db)

    return np.stack(imgs, axis=0).astype(np.float32)


# ─── helpers ──────────────────────────────────────────────────────────────────

def _stats(matrix: np.ndarray):
    """Return [mean, std, median, min, max] for each row."""
    return (
        list(np.mean(matrix, axis=1)) +
        list(np.std(matrix, axis=1)) +
        list(np.median(matrix, axis=1)) +
        list(np.min(matrix, axis=1)) +
        list(np.max(matrix, axis=1))
    )


def _single_segment_dim() -> int:
    return (
        5 * config.N_MFCC              # MFCC (40)
        + 5 * config.N_MFCC            # delta MFCC (40)
        + 5 * config.N_MFCC            # delta2 MFCC (40)
        + 5 * config.N_CHROMA          # chroma (12)
        + 5 * config.N_CHROMA          # chroma_cens (12)
        + 5 * (config.N_CONTRAST + 1)  # spectral contrast (8 rows)
        + 5 * config.N_MELS            # mel (128)
        + 5                            # centroid
        + 5                            # bandwidth
        + 5                            # flatness
        + 5                            # rolloff
        + 5                            # ZCR
        + 5                            # RMS
        + 5 * 6                        # Tonnetz (6)
        + 1                            # tempo
    )


def _feature_dim() -> int:
    """Return total number of concatenated audio features across 3 segments."""
    return _single_segment_dim() * 3


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        vec = extract_audio_features(sys.argv[1])
        print(f"Feature vector shape: {vec.shape}")
        print(vec[:10])
