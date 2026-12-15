"""
Üye 4 Sorumluluk Modülü: Russell 4-Bölge (Valence-Arousal) Eşleştirme ve Faz 1 Yerel Müzik Çalar
- 4 Bölge: Happy (+V, +A), Angry (-V, +A), Sad (-V, -A), Relaxed (+V, -A)
- Faz 1: data/music/{happy,angry,sad,relaxed}/ altındaki telifsiz (CC0) MP3/WAV dosyalarını çalar.
- Klasörler henüz boşsa ilk deneme için otomatik telifsiz akor melodileri (.wav) üretir.
"""

import random
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Russell 4 Bölge merkez koordinatları: (Valence, Arousal) in [-1, +1]
QUADRANT_ANCHORS: Dict[str, Tuple[float, float]] = {
    "Happy": (0.70, 0.70),
    "Angry": (-0.70, 0.70),
    "Sad": (-0.70, -0.70),
    "Relaxed": (0.70, -0.70),
}

EMOTION_DISPLAY_LABELS: Dict[str, str] = {
    "Happy": "Happy (Positive, High Arousal)",
    "Angry": "Angry (Negative, High Arousal)",
    "Sad": "Sad (Negative, Low Arousal)",
    "Relaxed": "Relaxed (Positive, Low Arousal)",
}

# Backwards-compatible alias
EMOTION_TURKISH_LABELS = EMOTION_DISPLAY_LABELS

AUDIO_EXTENSIONS = {".mp3", ".wav", ".ogg", ".m4a"}


def compute_valence_arousal(probabilities: Dict[str, float]) -> Tuple[float, float]:
    """4 duygu olasılığının ağırlıklı ortalamasıyla (Valence, Arousal) koordinatını hesaplar."""
    valence = 0.0
    arousal = 0.0
    for emotion, prob in probabilities.items():
        v_anchor, a_anchor = QUADRANT_ANCHORS.get(emotion, (0.0, 0.0))
        valence += prob * v_anchor
        arousal += prob * a_anchor
    return float(np.clip(valence, -1.0, 1.0)), float(np.clip(arousal, -1.0, 1.0))


def _synthesize_chord_wav(
    filepath: Path, chord_freqs_seq: List[List[float]], bpm_note_sec: float, sample_rate: int = 22050
) -> None:
    """MP3 eklenmeden önce sistemin hemen ses çalabilmesi için telifsiz akor dizisi üretir."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    segments = []
    for freqs in chord_freqs_seq:
        n_samples = int(sample_rate * bpm_note_sec)
        t = np.linspace(0.0, bpm_note_sec, n_samples, endpoint=False)
        envelope = np.minimum(1.0, t / 0.04) * np.exp(-1.6 * t / bpm_note_sec)
        sig = np.zeros_like(t)
        for f in freqs:
            sig += np.sin(2.0 * np.pi * f * t) + 0.25 * np.sin(2.0 * np.pi * (2.0 * f) * t)
        sig = (sig / max(1, len(freqs))) * envelope * 0.35
        segments.append(sig)

    full_audio = np.concatenate(segments)
    pcm16 = np.clip(full_audio * 32767.0, -32768, 32767).astype(np.int16)

    with wave.open(str(filepath), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def ensure_music_folders_and_demos(music_root: Path) -> None:
    """
    data/music/{happy,angry,sad,relaxed} klasörlerini oluşturur.
    Eğer bir klasörde henüz kullanıcı tarafından eklenmiş MP3 yoksa örnek bir WAV oluşturur.
    """
    demo_specs = {
        "happy": (
            "demo_happy_upbeat.wav",
            [[261.63, 329.63, 392.00], [293.66, 369.99, 440.00], [329.63, 415.30, 493.88], [392.00, 493.88, 587.33]] * 3,
            0.42,
        ),
        "angry": (
            "demo_angry_energetic.wav",
            [[110.00, 164.81, 220.00], [116.54, 174.61, 233.08], [110.00, 164.81, 220.00], [98.00, 146.83, 196.00]] * 4,
            0.30,
        ),
        "sad": (
            "demo_sad_melancholic.wav",
            [[220.00, 261.63, 329.63], [174.61, 220.00, 261.63], [146.83, 174.61, 220.00], [164.81, 196.00, 246.94]] * 2,
            1.15,
        ),
        "relaxed": (
            "demo_relaxed_ambient.wav",
            [[196.00, 246.94, 293.66, 369.99], [174.61, 220.00, 261.63, 329.63], [196.00, 246.94, 293.66, 369.99]] * 2,
            1.35,
        ),
    }

    for folder_name, (filename, seq, dur) in demo_specs.items():
        folder = music_root / folder_name
        folder.mkdir(parents=True, exist_ok=True)
        existing = [
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
        ]
        if not existing:
            _synthesize_chord_wav(folder / filename, seq, dur)


def list_tracks_for_emotion(music_root: Path, dominant_emotion: str) -> List[Path]:
    """Baskın duyguya ait klasördeki ses dosyalarını döndürür (gerçek MP3'lere öncelik verir)."""
    ensure_music_folders_and_demos(music_root)
    folder = music_root / dominant_emotion.lower()
    all_tracks = sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS]
    )
    user_tracks = [p for p in all_tracks if not p.name.startswith("demo_")]
    return user_tracks if user_tracks else all_tracks


def pick_track(
    music_root: Path, dominant_emotion: str, exclude_path: Optional[Path] = None
) -> Optional[Path]:
    """İlgili duygu klasöründen uygun bir şarkı seçer."""
    tracks = list_tracks_for_emotion(music_root, dominant_emotion)
    if not tracks:
        return None
    if len(tracks) > 1 and exclude_path in tracks:
        candidates = [t for t in tracks if t != exclude_path]
        return random.choice(candidates)
    return random.choice(tracks)
