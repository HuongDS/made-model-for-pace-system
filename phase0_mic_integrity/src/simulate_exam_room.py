"""Multi-mic Exam Room Acoustic Simulator + Feature Extractor.

Simulates an oral exam room with 4-5 students, each with their own laptop microphone:
- Phase 0: Each student records a 6s near-field enrollment clip -> CAM++ voiceprint + noise floor.
- Exam runtime: 1.5s multi-mic windows simulated with pyroomacoustics (ShoeBox RT60) + MUSAN/RIRS noise
  + optional WebRTC AGC gain boost, producing physically realistic signals across all mics simultaneously.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import librosa
import numpy as np
import pyroomacoustics as pra
import soundfile as sf
import yaml
from tqdm import tqdm

from src.campp_extractor import CAMPPExtractor
from src.schema import FEATURE_NAMES, LABEL_TO_ID, MicWindowFeatures

EPS = 1e-8


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_wav(path: str, sr: int = 16000) -> np.ndarray:
    wav, file_sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = np.mean(wav, axis=-1)
    if file_sr != sr:
        wav = librosa.resample(wav, orig_sr=file_sr, target_sr=sr)
    return wav


def rms_db(wav: np.ndarray) -> float:
    val = float(np.sqrt(np.mean(np.square(wav)) + EPS))
    return float(20.0 * np.log10(max(val, 1e-6)))


def normalize_rms(wav: np.ndarray, target_db: float) -> np.ndarray:
    cur = rms_db(wav)
    gain = 10.0 ** ((target_db - cur) / 20.0)
    return np.clip(wav * gain, -1.0, 1.0)


def crop_or_pad(wav: np.ndarray, n_samples: int, rng: random.Random) -> np.ndarray:
    if len(wav) == n_samples:
        return wav
    if len(wav) > n_samples:
        start = rng.randint(0, len(wav) - n_samples)
        return wav[start : start + n_samples]
    # Loop-pad short utterance
    reps = int(np.ceil(n_samples / max(len(wav), 1)))
    tiled = np.tile(wav, reps)
    return tiled[:n_samples]


def speech_activity_and_zcr(wav: np.ndarray, noise_floor_db: float, sr: int = 16000) -> Tuple[float, float]:
    frame_len = int(sr * 0.025)
    hop = int(sr * 0.010)
    if len(wav) < frame_len:
        return 0.0, 0.0
    frames = librosa.util.frame(wav, frame_length=frame_len, hop_length=hop)
    frame_rms = np.sqrt(np.mean(frames**2, axis=0) + EPS)
    frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-6))
    active = float(np.mean(frame_db > (noise_floor_db + 6.0)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(wav, frame_length=frame_len, hop_length=hop)))
    return active, zcr


def build_room_geometry(
    num_students: int,
    room_cfg: Dict[str, Any],
    close_pair: Tuple[int, int] | None,
    bleed_dist_range: List[float],
    normal_dist_range: List[float],
    rng: random.Random,
) -> Tuple[List[float], float, np.ndarray, np.ndarray]:
    """Return room_dim, rt60, mouth_positions [N, 3], mic_positions [N, 3]."""
    L = rng.uniform(*room_cfg["length_range"])
    W = rng.uniform(*room_cfg["width_range"])
    H = rng.uniform(*room_cfg["height_range"])
    rt60 = rng.uniform(*room_cfg["rt60_range"])

    # Place students along desks inside room margin
    mics = []
    mouths = []
    for i in range(num_students):
        if close_pair and i == close_pair[1]:
            # Place student i very close to close_pair[0]
            ref_x, ref_y, _ = mics[close_pair[0]]
            dist = rng.uniform(*bleed_dist_range)
            angle = rng.uniform(0, 2 * np.pi)
            x = float(np.clip(ref_x + dist * np.cos(angle), 0.5, L - 0.5))
            y = float(np.clip(ref_y + dist * np.sin(angle), 0.5, W - 0.5))
        else:
            min_d = normal_dist_range[0]
            x, y = rng.uniform(0.7, L - 0.7), rng.uniform(0.7, W - 0.7)
            for _ in range(25):
                cand_x = rng.uniform(0.7, L - 0.7)
                cand_y = rng.uniform(0.7, W - 0.7)
                if all(np.hypot(cand_x - mx, cand_y - my) >= min_d for mx, my, _ in mics):
                    x, y = cand_x, cand_y
                    break
        mic_z = rng.uniform(0.85, 1.05)
        # Mouth is ~0.35-0.45m in front of laptop mic
        mouth_offset_angle = rng.uniform(0, 2 * np.pi)
        mouth_x = float(np.clip(x + 0.38 * np.cos(mouth_offset_angle), 0.3, L - 0.3))
        mouth_y = float(np.clip(y + 0.38 * np.sin(mouth_offset_angle), 0.3, W - 0.3))
        mouth_z = mic_z + rng.uniform(0.15, 0.25)
        mics.append([x, y, mic_z])
        mouths.append([mouth_x, mouth_y, mouth_z])

    return [L, W, H], rt60, np.array(mouths, dtype=np.float32), np.array(mics, dtype=np.float32)


def simulate_multimic_capture(
    room_dim: List[float],
    rt60: float,
    mic_positions: np.ndarray,
    active_sources: List[Tuple[np.ndarray, np.ndarray]],
    sr: int,
    n_samples: int,
) -> np.ndarray:
    """Propagate 1 or more speech sources to all student mics via pyroomacoustics."""
    try:
        e_absorption, max_order = pra.inverse_sabine(rt60, room_dim)
        max_order = min(int(max_order), 6)
    except ValueError:
        e_absorption, max_order = 0.35, 4

    room = pra.ShoeBox(
        room_dim,
        fs=sr,
        materials=pra.Material(e_absorption),
        max_order=max_order,
    )
    room.add_microphone_array(mic_positions.T)
    for pos, sig in active_sources:
        room.add_source(pos.tolist(), signal=sig)
    room.simulate()
    signals = room.mic_array.signals[:, :n_samples]
    if signals.shape[1] < n_samples:
        signals = np.pad(signals, ((0, 0), (0, n_samples - signals.shape[1])))
    return signals.astype(np.float32)


def apply_noise_and_agc(
    mic_signals: np.ndarray,
    noise_paths: List[str],
    snr_range: List[float],
    agc_prob: float,
    sr: int,
    rng: random.Random,
) -> Tuple[np.ndarray, List[float]]:
    """Calibrate room-captured signals to realistic laptop mic levels, add per-mic
    hardware gain jitter, independent room/device noise, and optional WebRTC AGC."""
    n_mics, n_samples = mic_signals.shape

    # 1. Calibrate overall room capture so the loudest active mic lands in realistic
    # laptop speech range [-26, -13] dBFS (prevents pyroomacoustics scale artifacts).
    raw_rms = [rms_db(mic_signals[i]) for i in range(n_mics)]
    max_raw_db = max(raw_rms)
    if max_raw_db > -60.0:
        target_peak_db = rng.uniform(-26.0, -13.0)
        global_gain = 10.0 ** ((target_peak_db - max_raw_db) / 20.0)
        mic_signals = mic_signals * global_gain

    out = np.zeros_like(mic_signals)
    noise_floors = []

    for i in range(n_mics):
        # 2. Per-laptop hardware microphone sensitivity jitter (-6 dB to +6 dB)
        hw_gain_db = rng.uniform(-6.0, 6.0)
        sig = mic_signals[i] * (10.0 ** (hw_gain_db / 20.0))

        noise_db = rng.uniform(-52.0, -36.0)
        if noise_paths and rng.random() < 0.85:
            n_wav = load_wav(rng.choice(noise_paths), sr)
            n_wav = crop_or_pad(n_wav, n_samples, rng)
            n_wav = normalize_rms(n_wav, noise_db)
        else:
            n_wav = np.random.normal(0.0, 10.0 ** (noise_db / 20.0), size=n_samples).astype(np.float32)

        mixed = sig + n_wav

        # 3. Simulate WebRTC AGC boosting quiet channels (a major real-world trap!)
        if rng.random() < agc_prob:
            cur_db = rms_db(mixed)
            if cur_db < -24.0:
                boost = min(rng.uniform(4.0, 12.0), -18.0 - cur_db)
                mixed = np.clip(mixed * (10.0 ** (boost / 20.0)), -1.0, 1.0)
                noise_db += boost * 0.6

        out[i] = np.clip(mixed, -1.0, 1.0)
        noise_floors.append(float(noise_db))
    return out, noise_floors


def extract_window_features(
    target_idx: int,
    mic_signals: np.ndarray,
    noise_floors: List[float],
    enroll_embs: List[np.ndarray],
    extractor: CAMPPExtractor,
    sr: int,
) -> MicWindowFeatures:
    target_sig = mic_signals[target_idx]
    self_rms = rms_db(target_sig)
    self_nf = noise_floors[target_idx]
    self_snr = self_rms - self_nf
    vad_ratio, zcr = speech_activity_and_zcr(target_sig, self_nf, sr)

    emb = extractor.extract_from_array(target_sig, sr)
    sim_owner = extractor.cosine_similarity(emb, enroll_embs[target_idx])

    peer_indices = [i for i in range(len(enroll_embs)) if i != target_idx]
    peer_sims = [(i, extractor.cosine_similarity(emb, enroll_embs[i])) for i in peer_indices]
    peer_sims.sort(key=lambda x: x[1], reverse=True)

    best_peer_idx, max_sim_peer = peer_sims[0]
    second_sim_peer = peer_sims[1][1] if len(peer_sims) > 1 else 0.0
    enroll_sim_owner_peer = extractor.cosine_similarity(enroll_embs[target_idx], enroll_embs[best_peer_idx])

    peer_rms_list = [rms_db(mic_signals[i]) for i in peer_indices]
    max_peer_rms = max(peer_rms_list)
    matched_peer_rms = rms_db(mic_signals[best_peer_idx])
    peer_vad_active_count = float(
        sum(1 for i in peer_indices if (rms_db(mic_signals[i]) - noise_floors[i]) > 8.0)
    )

    return MicWindowFeatures(
        sim_owner=sim_owner,
        max_sim_peer=max_sim_peer,
        second_sim_peer=second_sim_peer,
        margin_owner_peer=sim_owner - max_sim_peer,
        sim_peer_gap=max_sim_peer - second_sim_peer,
        enroll_sim_owner_peer=enroll_sim_owner_peer,
        self_rms_db=self_rms,
        self_noise_floor_db=self_nf,
        self_snr_db=self_snr,
        speech_activity_ratio=vad_ratio,
        zero_crossing_rate=zcr,
        max_peer_rms_db=max_peer_rms,
        energy_ratio_self_peer_db=self_rms - max_peer_rms,
        peer_vad_active_count=peer_vad_active_count,
        matched_peer_rms_db=matched_peer_rms,
    )


def generate_split(
    split_name: str,
    cfg: Dict[str, Any],
    extractor: CAMPPExtractor,
    rng: random.Random,
) -> Path:
    sr = int(cfg["sample_rate"])
    sim_cfg = cfg["simulation"]
    n_win = int(float(sim_cfg["window_sec"]) * sr)
    n_enroll = int(float(sim_cfg["enroll_sec"]) * sr)
    n_samples_target = int(sim_cfg["samples_per_split"][split_name])

    manifest_dir = Path(cfg["paths"]["manifest_dir"])
    spk_rows = load_jsonl(manifest_dir / f"speakers_{split_name}.jsonl")
    noise_paths = [r["path"] for r in load_jsonl(manifest_dir / "noises.jsonl")]

    by_spk: Dict[str, List[str]] = defaultdict(list)
    for r in spk_rows:
        by_spk[r["speaker_id"]].append(r["path"])
    speakers = list(by_spk.keys())

    # Precompute enrollment embeddings per speaker (first utterance(s) concatenated)
    print(f"[{split_name}] Computing Phase 0 enrollment embeddings for {len(speakers)} speakers ...")
    enroll_emb_cache: Dict[str, np.ndarray] = {}
    eval_utts: Dict[str, List[str]] = {}

    for spk in tqdm(speakers, desc=f"Enroll-{split_name}"):
        utts = list(by_spk[spk])
        rng.shuffle(utts)
        enroll_chunks = []
        used = 0
        for p in utts:
            enroll_chunks.append(load_wav(p, sr))
            used += 1
            if sum(len(c) for c in enroll_chunks) >= n_enroll or used >= max(1, len(utts) // 3):
                break
        enroll_wav = np.concatenate(enroll_chunks)[:n_enroll]
        emb = extractor.extract_from_array(enroll_wav, sr)
        if emb is not None and len(utts) > used:
            enroll_emb_cache[spk] = emb
            eval_utts[spk] = utts[used:]

    valid_speakers = list(enroll_emb_cache.keys())
    if len(valid_speakers) < 6:
        raise RuntimeError(f"Split {split_name} has only {len(valid_speakers)} valid speakers (need >=6).")

    ratios = sim_cfg["class_ratios"]
    class_names = list(ratios.keys())
    class_weights = [float(ratios[c]) for c in class_names]

    out_path = Path(cfg["paths"]["feature_dir"]) / f"{split_name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[{split_name}] Simulating {n_samples_target} multi-mic exam windows ...")
    with open(out_path, "w", encoding="utf-8") as fout:
        for _ in tqdm(range(n_samples_target), desc=f"Sim-{split_name}"):
            label = rng.choices(class_names, weights=class_weights, k=1)[0]
            num_students = rng.randint(*sim_cfg["num_students_range"])
            session_spks = rng.sample(valid_speakers, num_students)
            intruder_pool = [s for s in valid_speakers if s not in session_spks]
            intruder_spk = rng.choice(intruder_pool)

            target_idx = 0
            peer_idx = rng.randint(1, num_students - 1)
            close_pair = (target_idx, peer_idx) if label == "PEER_BLEED" else None

            room_dim, rt60, mouths, mics = build_room_geometry(
                num_students=num_students,
                room_cfg=sim_cfg["room_dims_m"],
                close_pair=close_pair,
                bleed_dist_range=sim_cfg["bleed_distance_m"],
                normal_dist_range=sim_cfg["normal_distance_m"],
                rng=rng,
            )

            active_sources: List[Tuple[np.ndarray, np.ndarray]] = []

            if label == "OWNER_OK":
                sig = crop_or_pad(load_wav(rng.choice(eval_utts[session_spks[target_idx]]), sr), n_win, rng)
                sig = normalize_rms(sig, rng.uniform(-22.0, -14.0))
                active_sources.append((mouths[target_idx], sig))

            elif label == "PEER_BLEED":
                peer_sig = crop_or_pad(load_wav(rng.choice(eval_utts[session_spks[peer_idx]]), sr), n_win, rng)
                peer_sig = normalize_rms(peer_sig, rng.uniform(-20.0, -12.0))
                active_sources.append((mouths[peer_idx], peer_sig))
                # 20% chance of light overlap where owner also speaks quietly
                if rng.random() < 0.20:
                    owner_sig = crop_or_pad(
                        load_wav(rng.choice(eval_utts[session_spks[target_idx]]), sr), n_win, rng
                    )
                    owner_sig = normalize_rms(owner_sig, rng.uniform(-32.0, -25.0))
                    active_sources.append((mouths[target_idx], owner_sig))

            elif label == "UNKNOWN_VOICE":
                # Intruder sits next to target student (cheating/coaching) while other mics are quiet
                intr_pos = np.clip(
                    mics[target_idx] + np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), 0.2]),
                    [0.3, 0.3, 0.8],
                    [room_dim[0] - 0.3, room_dim[1] - 0.3, room_dim[2] - 0.3],
                )
                intr_sig = crop_or_pad(load_wav(rng.choice(eval_utts[intruder_spk]), sr), n_win, rng)
                intr_sig = normalize_rms(intr_sig, rng.uniform(-24.0, -14.0))
                active_sources.append((intr_pos, intr_sig))
                # 20% hard negative: another peer in the room is also speaking softly far away
                # so the model relies on speaker identity + energy ratio, not just peer silence
                if rng.random() < 0.20:
                    far_peer = rng.randint(1, num_students - 1)
                    far_sig = crop_or_pad(load_wav(rng.choice(eval_utts[session_spks[far_peer]]), sr), n_win, rng)
                    far_sig = normalize_rms(far_sig, rng.uniform(-30.0, -22.0))
                    active_sources.append((mouths[far_peer], far_sig))

            elif label == "NOISE_UNCERTAIN":
                # Pure room noise or ultra-short speech fragment (<0.25s)
                if rng.random() < 0.30:
                    short_len = int(sr * rng.uniform(0.08, 0.22))
                    raw_sig = crop_or_pad(
                        load_wav(rng.choice(eval_utts[session_spks[target_idx]]), sr), short_len, rng
                    )
                    padded = np.zeros(n_win, dtype=np.float32)
                    offset = rng.randint(0, n_win - short_len)
                    padded[offset : offset + short_len] = normalize_rms(raw_sig, rng.uniform(-30.0, -22.0))
                    active_sources.append((mouths[target_idx], padded))

            if active_sources:
                mic_signals = simulate_multimic_capture(room_dim, rt60, mics, active_sources, sr, n_win)
            else:
                mic_signals = np.zeros((num_students, n_win), dtype=np.float32)

            mic_signals, noise_floors = apply_noise_and_agc(
                mic_signals=mic_signals,
                noise_paths=noise_paths,
                snr_range=sim_cfg["snr_db_range"],
                agc_prob=float(sim_cfg["simulate_agc_prob"]),
                sr=sr,
                rng=rng,
            )

            enroll_embs = [enroll_emb_cache[s] for s in session_spks]
            feats = extract_window_features(
                target_idx=target_idx,
                mic_signals=mic_signals,
                noise_floors=noise_floors,
                enroll_embs=enroll_embs,
                extractor=extractor,
                sr=sr,
            )

            row = {
                "label": label,
                "label_id": LABEL_TO_ID[label],
                "features": feats.to_dict(),
            }
            fout.write(json.dumps(row) + "\n")

    print(f"[{split_name}] Saved feature dataset -> {out_path.resolve()} ({len(FEATURE_NAMES)} features)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate multi-mic exam rooms and extract CAM++ features.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    rng = random.Random(int(cfg.get("seed", 42)))

    emb_cfg = cfg.get("speaker_embedding", {})
    extractor = CAMPPExtractor(
        hf_repo=emb_cfg.get("hf_repo", "onnx-community/wespeaker-voxceleb-resnet34-LM"),
        onnx_filename=emb_cfg.get("onnx_filename", "onnx/model.onnx"),
        device=emb_cfg.get("device", "auto"),
    )

    for split_name in ["train", "val", "test"]:
        generate_split(split_name, cfg, extractor, rng)


if __name__ == "__main__":
    main()
