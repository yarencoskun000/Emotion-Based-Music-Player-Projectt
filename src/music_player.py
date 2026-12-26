"""
Member 4 Module: Russell 4-Quadrant (Valence-Arousal) Matching, Spotify Embed Catalog & Offline Audio Player
- 4 Quadrants: Happy (+V, +A), Angry (-V, +A), Sad (-V, -A), Relaxed (+V, -A)
- Online Mode: Official Spotify Embedded Player (zero API key / no deprecated endpoint limits)
  with real Valence-Energy coordinates and Euclidean distance matching.
- Offline Backup Mode: Royalty-free Pixabay/CC0 MP3 & WAV tracks in data/music/{happy,angry,sad,relaxed}/.
- Recommendation Modes: 'matching' (match detected emotion) or 'regulation' (gently uplift negative mood).
"""

import random
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Russell 4-Quadrant anchor coordinates: (Valence, Arousal) in [-1, +1]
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


@dataclass(frozen=True)
class SpotifyTrack:
    track_id: str
    title: str
    artist: str
    quadrant: str
    valence: float  # [0, 1]
    energy: float   # [0, 1]

    @property
    def embed_url(self) -> str:
        return f"https://open.spotify.com/embed/track/{self.track_id}?utm_source=generator&theme=0"

    @property
    def open_url(self) -> str:
        return f"https://open.spotify.com/track/{self.track_id}"


# Curated Spotify catalog mapped to Russell's 4 Quadrants (verified Spotify Track IDs)
SPOTIFY_CATALOG: Dict[str, List[SpotifyTrack]] = {
    "Happy": [
        SpotifyTrack("60nZcImufyMA1MKQY3dcCH", "Happy", "Pharrell Williams", "Happy", 0.96, 0.82),
        SpotifyTrack("32OlwWuMpZ6b0aN2RZOeMS", "Uptown Funk", "Mark Ronson ft. Bruno Mars", "Happy", 0.93, 0.61),
        SpotifyTrack("39LLxExYz6ewLAcYrzQQyP", "Levitating", "Dua Lipa", "Happy", 0.91, 0.83),
        SpotifyTrack("2grjqo0Frpf2okIBiifQKs", "September", "Earth, Wind & Fire", "Happy", 0.98, 0.83),
    ],
    "Angry": [
        SpotifyTrack("2nLtzopw4rPReszdYBJU6h", "Numb", "Linkin Park", "Angry", 0.24, 0.86),
        SpotifyTrack("0pqnGHJpmpxLKifKRmU6WP", "Believer", "Imagine Dragons", "Angry", 0.38, 0.78),
        SpotifyTrack("5ghIJDpPoe3CfHMGu71E6T", "Smells Like Teen Spirit", "Nirvana", "Angry", 0.40, 0.91),
        SpotifyTrack("3VqHuw0wFlIHcIPWkhIbdQ", "Enter Sandman", "Metallica", "Angry", 0.42, 0.83),
    ],
    "Sad": [
        SpotifyTrack("5lkpeJwmQKgY3bX2zChjxX", "Someone Like You", "Adele", "Sad", 0.29, 0.33),
        SpotifyTrack("7LVHVU3tWfcxj5aiPFEW4Q", "Fix You", "Coldplay", "Sad", 0.12, 0.42),
        SpotifyTrack("7qEHsqek33rTcFNT9PFqLf", "Someone You Loved", "Lewis Capaldi", "Sad", 0.45, 0.41),
        SpotifyTrack("43zdsphuZLzwA9k4DJhU0I", "when the party's over", "Billie Eilish", "Sad", 0.20, 0.11),
    ],
    "Relaxed": [
        SpotifyTrack("3weNRklVDqb4Rr5MhKBR3D", "Nuvole Bianche", "Ludovico Einaudi", "Relaxed", 0.55, 0.15),
        SpotifyTrack("1zNXF2svmdlNxfS5XeNUgr", "Don't Know Why", "Norah Jones", "Relaxed", 0.68, 0.20),
        SpotifyTrack("4VywXu6umkIQ2OS0m1I79y", "Better Together", "Jack Johnson", "Relaxed", 0.68, 0.35),
        SpotifyTrack("4fbvXwMTXPWaFyaMWUm9CR", "Holocene", "Bon Iver", "Relaxed", 0.52, 0.26),
    ],
}


def resolve_target_mood(dominant_emotion: str, strategy: str = "matching") -> Tuple[str, str]:
    """
    Maps detected dominant emotion to target music quadrant based on strategy:
    - 'matching': plays tracks matching the user's current mood (empathy / isomorphic).
    - 'regulation': gently transitions negative states (Angry/Sad) toward Relaxed/Happy.
    """
    if strategy == "regulation":
        if dominant_emotion == "Angry":
            return "Relaxed", "Mood Regulation: Calming high-arousal negative mood with Relaxed tracks."
        if dominant_emotion == "Sad":
            return "Relaxed", "Mood Regulation: Gently uplifting low-valence mood with warm Relaxed acoustics."
    return dominant_emotion, f"Mood Matching: Playing {dominant_emotion} tracks aligned with your facial expression."


def compute_valence_arousal(probabilities: Dict[str, float]) -> Tuple[float, float]:
    """Computes continuous (Valence, Arousal) coordinates via probability-weighted average."""
    valence = 0.0
    arousal = 0.0
    for emotion, prob in probabilities.items():
        v_anchor, a_anchor = QUADRANT_ANCHORS.get(emotion, (0.0, 0.0))
        valence += prob * v_anchor
        arousal += prob * a_anchor
    return float(np.clip(valence, -1.0, 1.0)), float(np.clip(arousal, -1.0, 1.0))


def pick_spotify_track(
    target_mood: str,
    user_valence: float,
    user_arousal: float,
    exclude_track_id: Optional[str] = None,
) -> SpotifyTrack:
    """
    Selects a Spotify track from the target quadrant, prioritizing closest Euclidean distance
    in normalized [0, 1] Valence-Energy space (or shuffling to another track on user request).
    """
    tracks = SPOTIFY_CATALOG.get(target_mood, SPOTIFY_CATALOG["Relaxed"])
    if exclude_track_id is not None and len(tracks) > 1:
        candidates = [t for t in tracks if t.track_id != exclude_track_id]
        return random.choice(candidates)

    # Map user (V, A) from [-1, 1] -> [0, 1] to match Spotify audio feature scale
    uv = (user_valence + 1.0) / 2.0
    ua = (user_arousal + 1.0) / 2.0
    ranked = sorted(
        tracks,
        key=lambda t: float(np.hypot(t.valence - uv, t.energy - ua)),
    )
    # Pick randomly among top-2 closest tracks for natural variety
    return random.choice(ranked[: min(2, len(ranked))])


def _synthesize_chord_wav(
    filepath: Path, chord_freqs_seq: List[List[float]], bpm_note_sec: float, sample_rate: int = 22050
) -> None:
    """Generates royalty-free fallback WAV chord progressions if local music folders are empty."""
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
    """Ensures local music folders exist and creates demo WAVs if empty."""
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
    """Returns local audio files for the target emotion (prioritizes user MP3s over demo WAVs)."""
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
    """Selects a local audio track for offline playback."""
    tracks = list_tracks_for_emotion(music_root, dominant_emotion)
    if not tracks:
        return None
    if len(tracks) > 1 and exclude_path in tracks:
        candidates = [t for t in tracks if t != exclude_path]
        return random.choice(candidates)
    return random.choice(tracks)
