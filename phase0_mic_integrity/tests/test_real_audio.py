"""Real-Audio Tester for `mic_integrity.onnx` + PACE `wespeaker-voxceleb-resnet34-LM`.

Usage example (PowerShell):
  python tests/test_real_audio.py ^
      --enroll-owner samples/sv_a_enroll.wav ^
      --enroll-peer samples/sv_b_enroll.wav ^
      --self-mic samples/test_mic_a.wav ^
      --peer-mic samples/test_mic_b.wav

If `--peer-mic` is omitted, peer mics are assumed silent at noise floor (-45 dBFS).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import librosa
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.campp_extractor import WeSpeakerONNXExtractor
from src.runtime_adapter import MicIntegrityGuard
from src.schema import MicWindowFeatures

DEFAULT_MODEL = PROJECT_ROOT / "notebooks" / "output" / "mic_integrity.onnx"
SR = 16000
EPS = 1e-8


def load_mono_16k(path: str) -> np.ndarray:
    try:
        wav, _ = librosa.load(path, sr=SR, mono=True)
        return wav.astype(np.float32)
    except Exception:
        # Fallback to PyAV (bundled FFmpeg) for .m4a, .aac, .mp4, .webm, .mp3 on Windows
        import av

        with av.open(path) as container:
            stream = container.streams.audio[0]
            resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=SR)
            chunks = []
            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray()
                    chunks.append(arr.reshape(-1))
            if not chunks:
                raise RuntimeError(f"No audio frames decoded from {path}")
            return np.concatenate(chunks).astype(np.float32)


def rms_db(wav: np.ndarray) -> float:
    return float(20.0 * np.log10(max(float(np.sqrt(np.mean(wav**2) + EPS)), 1e-6)))


def estimate_noise_floor_db(wav: np.ndarray) -> float:
    frame_len = int(SR * 0.05)
    if len(wav) < frame_len:
        return -45.0
    frames = librosa.util.frame(wav, frame_length=frame_len, hop_length=frame_len)
    frame_db = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(frames**2, axis=0) + EPS), 1e-6))
    return float(np.clip(np.percentile(frame_db, 10), -55.0, -30.0))


def speech_activity_and_zcr(wav: np.ndarray, noise_floor_db: float) -> tuple[float, float]:
    frame_len = int(SR * 0.025)
    hop = int(SR * 0.010)
    if len(wav) < frame_len:
        return 0.0, 0.0
    frames = librosa.util.frame(wav, frame_length=frame_len, hop_length=hop)
    frame_db = 20.0 * np.log10(np.maximum(np.sqrt(np.mean(frames**2, axis=0) + EPS), 1e-6))
    active = float(np.mean(frame_db > (noise_floor_db + 6.0)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(wav, frame_length=frame_len, hop_length=hop)))
    return active, zcr


def main() -> None:
    parser = argparse.ArgumentParser(description="Test mic_integrity.onnx on real audio recordings.")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL))
    parser.add_argument("--enroll-owner", type=str, required=True, help="Phase 0 audio of mic owner")
    parser.add_argument(
        "--enroll-peer",
        type=str,
        action="append",
        default=[],
        help="Phase 0 audio of peer student(s) (optional; omit for 2-file same/different speaker test).",
    )
    parser.add_argument("--self-mic", type=str, required=True, help="Exam audio from owner's mic")
    parser.add_argument(
        "--peer-mic",
        type=str,
        action="append",
        default=[],
        help="Simultaneous exam audio from peer mic(s) (optional, order matches --enroll-peer)",
    )
    parser.add_argument("--window-sec", type=float, default=1.5)
    parser.add_argument("--step-sec", type=float, default=0.75)
    args = parser.parse_args()

    guard = MicIntegrityGuard(args.model)
    extractor = WeSpeakerONNXExtractor()

    owner_emb = extractor.extract_from_array(load_mono_16k(args.enroll_owner), SR)
    if owner_emb is None:
        raise RuntimeError("Could not extract embedding from --enroll-owner audio.")

    peer_embs: List[np.ndarray] = []
    for p in args.enroll_peer:
        emb = extractor.extract_from_array(load_mono_16k(p), SR)
        if emb is None:
            raise RuntimeError(f"Could not extract embedding from --enroll-peer: {p}")
        peer_embs.append(emb)

    self_wav = load_mono_16k(args.self_mic)
    self_nf = estimate_noise_floor_db(self_wav)
    full_emb = extractor.extract_from_array(self_wav, SR)
    full_sim_owner = extractor.cosine_similarity(full_emb, owner_emb)

    peer_wavs = [load_mono_16k(p) for p in args.peer_mic]
    peer_nfs = [estimate_noise_floor_db(w) for w in peer_wavs]

    win_len = int(args.window_sec * SR)
    step_len = int(args.step_sec * SR)

    mode_str = "2-FILE (Cung nguoi / Khac nguoi)" if not peer_embs else f"MULTI-PEER ({len(peer_embs)} peers)"
    print(
        f"\nMode: {mode_str} | File: {args.self_mic} ({len(self_wav)/SR:.2f}s) | "
        f"noise_floor={self_nf:.1f} dBFS | full_sim_owner={full_sim_owner:.3f}\n"
    )
    print(f"{'Time(s)':<11} {'Label':<16} {'Conf':<6} {'SimOwn':<7} {'SimPeer':<7} {'SelfdB':<7} {'PeerdB':<7} Alert")
    print("-" * 92)

    votes = {"OWNER_OK": 0, "PEER_BLEED": 0, "UNKNOWN_VOICE": 0, "NOISE_UNCERTAIN": 0}
    sim_owner_list: List[float] = []

    for start in range(0, max(1, len(self_wav) - win_len + 1), step_len):
        end = start + win_len
        chunk = self_wav[start:end]
        if len(chunk) < win_len:
            chunk = np.pad(chunk, (0, win_len - len(chunk)))

        emb = extractor.extract_from_array(chunk, SR)
        sim_owner = extractor.cosine_similarity(emb, owner_emb)
        sim_owner_list.append(sim_owner)

        if peer_embs:
            peer_sims = [(i, extractor.cosine_similarity(emb, pe)) for i, pe in enumerate(peer_embs)]
            peer_sims.sort(key=lambda x: x[1], reverse=True)
            best_peer_idx, max_sim_peer = peer_sims[0]
            second_sim_peer = peer_sims[1][1] if len(peer_sims) > 1 else 0.0
            enroll_sim_owner_peer = extractor.cosine_similarity(owner_emb, peer_embs[best_peer_idx])
        else:
            best_peer_idx = 0
            max_sim_peer = 0.20
            second_sim_peer = 0.18
            enroll_sim_owner_peer = 0.20

        self_rms = rms_db(chunk)
        vad_ratio, zcr = speech_activity_and_zcr(chunk, self_nf)

        if peer_wavs:
            peer_rms_vals = []
            active_peers = 0
            for idx_p, pw in enumerate(peer_wavs):
                pchunk = pw[start:end]
                if len(pchunk) < win_len:
                    pchunk = np.pad(pchunk, (0, win_len - len(pchunk)))
                prms = rms_db(pchunk)
                peer_rms_vals.append(prms)
                if (prms - peer_nfs[idx_p]) > 8.0:
                    active_peers += 1
            max_peer_rms = max(peer_rms_vals)
            matched_peer_rms = (
                peer_rms_vals[best_peer_idx] if best_peer_idx < len(peer_rms_vals) else max_peer_rms
            )
            peer_vad_cnt = float(active_peers)
        else:
            max_peer_rms = -45.0
            matched_peer_rms = -45.0
            peer_vad_cnt = 0.0

        feats = MicWindowFeatures(
            sim_owner=sim_owner,
            max_sim_peer=max_sim_peer,
            second_sim_peer=second_sim_peer,
            margin_owner_peer=sim_owner - max_sim_peer,
            sim_peer_gap=max_sim_peer - second_sim_peer,
            enroll_sim_owner_peer=enroll_sim_owner_peer,
            self_rms_db=self_rms,
            self_noise_floor_db=self_nf,
            self_snr_db=self_rms - self_nf,
            speech_activity_ratio=vad_ratio,
            zero_crossing_rate=zcr,
            max_peer_rms_db=max_peer_rms,
            energy_ratio_self_peer_db=self_rms - max_peer_rms,
            peer_vad_active_count=peer_vad_cnt,
            matched_peer_rms_db=matched_peer_rms,
        )
        dec = guard.predict(feats)
        votes[dec.label] = votes.get(dec.label, 0) + 1
        t_str = f"{start/SR:4.1f}-{end/SR:4.1f}"
        print(
            f"{t_str:<11} {dec.label:<16} {dec.confidence:<6.3f} "
            f"{sim_owner:<7.3f} {max_sim_peer:<7.3f} {self_rms:<7.1f} {max_peer_rms:<7.1f} {dec.alert_type}"
        )

    print("-" * 92)
    avg_sim = float(np.mean(sim_owner_list)) if sim_owner_list else 0.0
    speech_votes = {k: v for k, v in votes.items() if k != "NOISE_UNCERTAIN"}
    top_label = max(speech_votes, key=speech_votes.get) if any(speech_votes.values()) else "NOISE_UNCERTAIN"
    verdict_map = {
        "OWNER_OK": "CUNG 1 NGUOI (Dung giong chu may)",
        "UNKNOWN_VOICE": "KHAC NGUOI (Phat hien giong noi la)",
        "PEER_BLEED": "LOT GIONG BAN CUNG PHONG (Ngoi qua gan nhau)",
        "NOISE_UNCERTAIN": "KHONG RO / NHIEU NEN (Chua du tieng noi)",
    }
    print(f"Thong ke cua so : {votes}")
    print(f"Do giong TB     : {avg_sim:.3f} (Toan file: {full_sim_owner:.3f})")
    print(f"KET LUAN        : {verdict_map[top_label]}")


if __name__ == "__main__":
    main()
