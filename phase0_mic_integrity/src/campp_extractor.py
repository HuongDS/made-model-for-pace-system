"""WeSpeaker CAM++ Speaker Embedding Extractor (GPU-ready for Kaggle, CPU-compatible)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf


class CAMPPExtractor:
    """Thin wrapper around WeSpeaker pretrained CAM++ model."""

    def __init__(self, lang: str = "chinese", device: str = "auto") -> None:
        import torch
        import wespeaker

        if device == "auto":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = wespeaker.load_model(lang)
        self.model.set_device(self.device)
        print(f"[CAM++] Loaded WeSpeaker ({lang}) on {self.device}")

    def extract_from_array(self, wav: np.ndarray, sr: int = 16000) -> Optional[np.ndarray]:
        """Extract an L2-normalized speaker embedding from a 1D float32 numpy waveform."""
        if wav is None or len(wav) < int(sr * 0.3):
            return None

        wav = np.asarray(wav, dtype=np.float32)
        if np.max(np.abs(wav)) < 1e-5:
            return None

        # WeSpeaker provides extract_embedding_from_pcm or wav path depending on version
        if hasattr(self.model, "extract_embedding_from_pcm"):
            import torch

            pcm = torch.from_numpy(wav).unsqueeze(0)
            emb = self.model.extract_embedding_from_pcm(pcm, sr)
        else:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                sf.write(tmp.name, wav, sr)
                emb = self.model.extract_embedding(tmp.name)

        if emb is None:
            return None
        vec = np.asarray(emb, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-8:
            return None
        return vec / norm

    @staticmethod
    def cosine_similarity(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
        if a is None or b is None:
            return 0.0
        return float(np.clip(np.dot(a, b), -1.0, 1.0))
