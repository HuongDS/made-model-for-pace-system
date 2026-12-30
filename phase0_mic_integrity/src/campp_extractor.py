"""WeSpeaker ONNX Speaker Embedding Extractor (synced with WhisperLiveKit-PACE).

Default model: `onnx-community/wespeaker-voxceleb-resnet34-LM`
Runs cleanly on both CPU (Kaggle/PACE backend) and GPU via ONNX Runtime without
requiring compiling `wespeaker` from source.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import onnxruntime as ort


def _compute_fbank_80(wav: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Compute 80-bin Kaldi-compatible log-mel filterbank with CMN (shape: [1, T, 80])."""
    try:
        import torch
        import torchaudio.compliance.kaldi as kaldi

        waveform = torch.from_numpy(wav).float().unsqueeze(0)
        # WeSpeaker expects waveform scaled to 16-bit PCM range for Kaldi fbank
        if waveform.abs().max().item() <= 1.5:
            waveform = waveform * 32768.0
        feats = kaldi.fbank(
            waveform,
            num_mel_bins=80,
            frame_length=25,
            frame_shift=10,
            dither=0.0,
            sample_frequency=float(sr),
            window_type="hamming",
            use_energy=False,
        )
        feats = feats - feats.mean(dim=0, keepdim=True)
        return feats.unsqueeze(0).numpy().astype(np.float32)
    except Exception:
        # Pure librosa fallback if torchaudio is unavailable
        import librosa

        mel = librosa.feature.melspectrogram(
            y=wav.astype(np.float32),
            sr=sr,
            n_fft=400,
            hop_length=160,
            win_length=400,
            n_mels=80,
            fmin=20.0,
            fmax=sr / 2.0,
        )
        log_mel = np.log(np.maximum(mel, 1e-10)).T  # [T, 80]
        log_mel = log_mel - np.mean(log_mel, axis=0, keepdims=True)
        return log_mel[np.newaxis, :, :].astype(np.float32)


class WeSpeakerONNXExtractor:
    """ONNX Runtime extractor synced with PACE's `onnx-community/wespeaker-voxceleb-resnet34-LM`."""

    def __init__(
        self,
        hf_repo: str = "onnx-community/wespeaker-voxceleb-resnet34-LM",
        onnx_filename: str = "onnx/model.onnx",
        device: str = "auto",
    ) -> None:
        from huggingface_hub import hf_hub_download, list_repo_files

        try:
            model_path = hf_hub_download(repo_id=hf_repo, filename=onnx_filename)
        except Exception:
            files = list_repo_files(hf_repo)
            onnx_files = [f for f in files if f.endswith(".onnx")]
            if not onnx_files:
                raise RuntimeError(f"No .onnx file found in HuggingFace repo {hf_repo}")
            chosen = next((f for f in onnx_files if "quantized" not in f and "int8" not in f), onnx_files[0])
            model_path = hf_hub_download(repo_id=hf_repo, filename=chosen)

        avail = ort.get_available_providers()
        if device == "auto" and "CUDAExecutionProvider" in avail:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self.sess = ort.InferenceSession(model_path, providers=providers)
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.input_rank = len(inp.shape)
        self.output_name = self.sess.get_outputs()[0].name
        print(
            f"[WeSpeaker-ONNX] Loaded {hf_repo} ({providers[0]}) | "
            f"input={self.input_name} shape={inp.shape} rank={self.input_rank}"
        )

    def extract_from_array(self, wav: np.ndarray, sr: int = 16000) -> Optional[np.ndarray]:
        """Extract an L2-normalized speaker embedding from a 1D float32 waveform."""
        if wav is None or len(wav) < int(sr * 0.3):
            return None

        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        if float(np.max(np.abs(wav))) < 1e-5:
            return None

        if self.input_rank == 3:
            model_input = _compute_fbank_80(wav, sr)
        elif self.input_rank == 2:
            model_input = wav[np.newaxis, :].astype(np.float32)
        else:
            model_input = wav[np.newaxis, np.newaxis, :].astype(np.float32)

        outputs = self.sess.run([self.output_name], {self.input_name: model_input})
        vec = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-8:
            return None
        return vec / norm

    @staticmethod
    def cosine_similarity(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
        if a is None or b is None:
            return 0.0
        return float(np.clip(np.dot(a, b), -1.0, 1.0))


# Backwards-compatible alias
CAMPPExtractor = WeSpeakerONNXExtractor
