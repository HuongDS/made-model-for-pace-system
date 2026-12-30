"""Download and prepare datasets for Phase 0 & Mic Integrity training on Kaggle/Cloud.

Sources supported:
1. VIVOS (Vietnamese speech with speaker IDs) - automatic via HuggingFace
2. Mozilla Common Voice Vietnamese (optional, requires HF_TOKEN)
3. OpenSLR RIRS_NOISES (Room Impulse Responses & point-source noises) - public direct URL
4. OpenSLR MUSAN (Background noise subset) - public direct URL

Produces strict speaker-disjoint train / val / test manifests so test speakers are
never leaked into training.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import librosa
import numpy as np
import requests
import soundfile as sf
import yaml
from tqdm import tqdm


def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024 * 1024:
        print(f"[SKIP] Already downloaded: {dest}")
        return dest

    print(f"[DOWNLOAD] {url} -> {dest}")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    return dest


def save_wav_16k(audio_array: np.ndarray, orig_sr: int, out_path: Path, target_sr: int = 16000) -> float:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wav = np.asarray(audio_array, dtype=np.float32)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=-1)
    if orig_sr != target_sr:
        wav = librosa.resample(wav, orig_sr=orig_sr, target_sr=target_sr)
    peak = float(np.max(np.abs(wav))) if wav.size > 0 else 0.0
    if peak > 1.0:
        wav = wav / peak
    sf.write(str(out_path), wav, target_sr)
    return float(len(wav) / target_sr)


def prepare_vivos(cfg: Dict[str, Any], raw_dir: Path, target_sr: int) -> List[Dict[str, Any]]:
    vivos_cfg = cfg["data_sources"]["vivos"]
    if not vivos_cfg.get("enabled", True):
        return []

    vivos_root = raw_dir / "vivos"
    if not (vivos_root / "train" / "waves").exists():
        url = vivos_cfg.get("url", "https://zenodo.org/records/7068130/files/vivos.tar.gz?download=1")
        tar_path = download_file(url, raw_dir / "vivos.tar.gz")
        print(f"[VIVOS] Extracting {tar_path} -> {raw_dir} ...")
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(path=raw_dir)
        tar_path.unlink(missing_ok=True)

    records: List[Dict[str, Any]] = []
    per_spk_count: Dict[str, int] = defaultdict(int)
    max_speakers = int(vivos_cfg.get("max_speakers", 65))
    max_utts = int(vivos_cfg.get("max_utts_per_speaker", 40))

    for split_name in ["train", "test"]:
        waves_dir = vivos_root / split_name / "waves"
        if not waves_dir.exists():
            continue
        wav_files = sorted(waves_dir.rglob("*.wav"))
        for wav_path in tqdm(wav_files, desc=f"VIVOS-{split_name}"):
            spk = wav_path.parent.name
            spk_key = f"vivos_{spk}"
            if spk_key not in per_spk_count and len(per_spk_count) >= max_speakers:
                continue
            if per_spk_count[spk_key] >= max_utts:
                continue

            try:
                info = sf.info(str(wav_path))
                dur = float(info.duration)
            except Exception:
                continue
            if dur < 1.2:
                continue

            per_spk_count[spk_key] += 1
            records.append(
                {
                    "speaker_id": spk_key,
                    "source": "vivos",
                    "path": str(wav_path.resolve()),
                    "duration_sec": round(dur, 3),
                }
            )

    print(f"[VIVOS] Collected {len(records)} utterances from {len(per_spk_count)} speakers.")
    return records


def find_mdc_common_voice_root(mdc_local_dir: str, raw_dir: Path) -> Path | None:
    """Locate extracted Mozilla Data Collective folder (or auto-extract .tar.gz) in /kaggle/input/."""
    if not mdc_local_dir:
        return None
    search_roots = [Path("/kaggle/input")] if mdc_local_dir == "auto" else [Path(mdc_local_dir)]

    # 1. Check already-extracted validated.tsv + clips/
    for root in search_roots:
        if not root.exists():
            continue
        for tsv_path in root.rglob("validated.tsv"):
            clips_dir = tsv_path.parent / "clips"
            if clips_dir.is_dir():
                return tsv_path.parent

    # 2. Check if already extracted into work/raw_data/mdc_extracted
    extract_dir = raw_dir / "mdc_extracted"
    if extract_dir.exists():
        for tsv_path in extract_dir.rglob("validated.tsv"):
            if (tsv_path.parent / "clips").is_dir():
                return tsv_path.parent

    # 3. Auto-extract .tar.gz archive from /kaggle/input/ (e.g. cv-corpus-28.0-...-vi.tar.gz)
    for root in search_roots:
        if not root.exists():
            continue
        archives = list(root.rglob("*.tar.gz")) + list(root.rglob("*.tgz"))
        for arc in archives:
            print(f"[COMMON_VOICE_MDC] Extracting archive {arc} -> {extract_dir} ...")
            extract_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(arc, "r:gz") as tf:
                tf.extractall(path=extract_dir)
            for tsv_path in extract_dir.rglob("validated.tsv"):
                if (tsv_path.parent / "clips").is_dir():
                    return tsv_path.parent

    return None


def prepare_common_voice_vi(cfg: Dict[str, Any], raw_dir: Path, target_sr: int) -> List[Dict[str, Any]]:
    import csv

    cv_cfg = cfg["data_sources"]["common_voice_vi"]
    if not cv_cfg.get("enabled", False):
        return []

    out_dir = raw_dir / "common_voice_vi"
    out_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    per_spk_count: Dict[str, int] = defaultdict(int)
    seen_clip_names: set[str] = set()
    max_speakers = int(cv_cfg.get("max_speakers", 180))
    max_utts = int(cv_cfg.get("max_utts_per_speaker", 15))

    # --- Source A: Mozilla Data Collective (local / Kaggle Input) ---
    mdc_root = find_mdc_common_voice_root(str(cv_cfg.get("mdc_local_dir", "auto")), raw_dir)
    if mdc_root is not None:
        tsv_path = mdc_root / "validated.tsv"
        clips_dir = mdc_root / "clips"
        print(f"[COMMON_VOICE_MDC] Found Mozilla Data Collective dataset at {mdc_root}")
        with open(tsv_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for idx, row in enumerate(tqdm(reader, desc="CommonVoice-MDC")):
                client_id = str(row.get("client_id", "")).strip()[:12]
                clip_rel = str(row.get("path", "")).strip()
                if not client_id or not clip_rel:
                    continue
                clip_name = Path(clip_rel).name
                if clip_name in seen_clip_names:
                    continue

                spk_key = f"cv_{client_id}"
                if spk_key not in per_spk_count and len(per_spk_count) >= max_speakers:
                    if all(c >= max_utts for c in per_spk_count.values()):
                        break
                    continue
                if per_spk_count[spk_key] >= max_utts:
                    continue

                src_audio = clips_dir / clip_rel
                if not src_audio.exists():
                    src_audio = clips_dir / clip_name
                if not src_audio.exists():
                    continue

                try:
                    wav, file_sr = librosa.load(str(src_audio), sr=target_sr, mono=True)
                except Exception:
                    continue
                dur = float(len(wav) / target_sr)
                if dur < 1.5:
                    continue

                wav_path = out_dir / spk_key / f"mdc_{idx:06d}.wav"
                save_wav_16k(wav, target_sr, wav_path, target_sr)
                seen_clip_names.add(clip_name)
                per_spk_count[spk_key] += 1
                records.append(
                    {
                        "speaker_id": spk_key,
                        "source": "common_voice_mdc",
                        "path": str(wav_path.resolve()),
                        "duration_sec": round(dur, 3),
                    }
                )
        print(
            f"[COMMON_VOICE_MDC] Loaded {len(records)} utterances across {len(per_spk_count)} speakers."
        )
    else:
        print("[COMMON_VOICE_MDC] No local/Kaggle MDC folder found -> will use HF mirror only.")

    # --- Source B: Optional HuggingFace Mirror (only if HF_TOKEN is set) ---
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token and cv_cfg.get("hf_datasets"):
        from datasets import load_dataset

        candidates = cv_cfg.get("hf_datasets", [])
        lang = cv_cfg.get("language", "vi")

        ds = None
        for repo_id in candidates:
            try:
                print(f"[COMMON_VOICE_HF] Trying streaming {repo_id} ({lang}) ...")
                ds = load_dataset(repo_id, lang, split="train", token=hf_token, streaming=True)
                _ = next(iter(ds))
                ds = load_dataset(repo_id, lang, split="train", token=hf_token, streaming=True)
                print(f"[COMMON_VOICE_HF] Connected to {repo_id} ({lang})")
                break
            except Exception as exc:
                print(f"[COMMON_VOICE_HF] Could not load {repo_id}: {exc}")
                ds = None

        if ds is not None:
            for idx, row in enumerate(tqdm(ds, desc="CommonVoice-HF")):
                client_id = str(row.get("client_id", "")).strip()[:12]
                if not client_id:
                    continue
                clip_name = Path(str(row.get("path", f"hf_{idx}"))).name
                if clip_name in seen_clip_names:
                    continue

                spk_key = f"cv_{client_id}"
                if spk_key not in per_spk_count and len(per_spk_count) >= max_speakers:
                    if all(c >= max_utts for c in per_spk_count.values()):
                        break
                    continue
                if per_spk_count[spk_key] >= max_utts:
                    continue

                audio = row["audio"]
                wav_path = out_dir / spk_key / f"hf_{idx:06d}.wav"
                dur = save_wav_16k(audio["array"], int(audio["sampling_rate"]), wav_path, target_sr)
                if dur < 1.5:
                    wav_path.unlink(missing_ok=True)
                    continue

                seen_clip_names.add(clip_name)
                per_spk_count[spk_key] += 1
                records.append(
                    {
                        "speaker_id": spk_key,
                        "source": "common_voice_hf",
                        "path": str(wav_path.resolve()),
                        "duration_sec": round(dur, 3),
                    }
                )

    # Keep only speakers with at least 3 utterances (need >=1 enroll + >=2 eval)
    valid_spks = {s for s, c in per_spk_count.items() if c >= 3}
    records = [r for r in records if r["speaker_id"] in valid_spks]
    print(f"[COMMON_VOICE] Total deduplicated: {len(records)} utterances from {len(valid_spks)} speakers.")
    return records


def prepare_rirs_noises(cfg: Dict[str, Any], raw_dir: Path) -> Dict[str, List[str]]:
    rirs_cfg = cfg["data_sources"]["rirs_noises"]
    if not rirs_cfg.get("enabled", True):
        return {"rirs": [], "point_noises": []}

    extract_root = raw_dir / "RIRS_NOISES"
    if not extract_root.exists():
        zip_path = download_file(rirs_cfg["url"], raw_dir / "rirs_noises.zip")
        print(f"[EXTRACT] {zip_path} -> {raw_dir}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)
        zip_path.unlink(missing_ok=True)

    rirs = [str(p.resolve()) for p in (extract_root / "simulated_rirs").rglob("*.wav")]
    real_rirs = [str(p.resolve()) for p in (extract_root / "real_rirs_isotropic_noises").rglob("*.wav")]
    point_noises = [str(p.resolve()) for p in (extract_root / "pointsource_noises").rglob("*.wav")]

    all_rirs = rirs + real_rirs
    print(f"[RIRS_NOISES] Found {len(all_rirs)} RIRs and {len(point_noises)} point-source noises.")
    return {"rirs": all_rirs, "point_noises": point_noises}


def prepare_musan(cfg: Dict[str, Any], raw_dir: Path) -> List[str]:
    musan_cfg = cfg["data_sources"]["musan"]
    if not musan_cfg.get("enabled", True):
        return []

    musan_noise_dir = raw_dir / "musan" / "noise"
    if not musan_noise_dir.exists():
        tar_path = download_file(musan_cfg["url"], raw_dir / "musan.tar.gz")
        extract_subdirs = tuple(musan_cfg.get("extract_subdirs", ["musan/noise"]))
        print(f"[EXTRACT] Extracting {extract_subdirs} from {tar_path} ...")
        with tarfile.open(tar_path, "r:gz") as tf:
            members = [m for m in tf.getmembers() if m.name.startswith(extract_subdirs)]
            tf.extractall(path=raw_dir, members=members)
        tar_path.unlink(missing_ok=True)

    noises = [str(p.resolve()) for p in musan_noise_dir.rglob("*.wav")]
    print(f"[MUSAN] Found {len(noises)} noise wav files.")
    return noises


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & index datasets for Phase 0 Mic Integrity.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    rng = random.Random(int(cfg.get("seed", 42)))
    sr = int(cfg.get("sample_rate", 16000))

    raw_dir = Path(cfg["paths"]["raw_data_dir"])
    manifest_dir = Path(cfg["paths"]["manifest_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    speech_records = []
    speech_records.extend(prepare_vivos(cfg, raw_dir, sr))
    speech_records.extend(prepare_common_voice_vi(cfg, raw_dir, sr))

    if not speech_records:
        raise RuntimeError("No speech datasets were prepared! Check VIVOS/CommonVoice config.")

    # Strict speaker-disjoint split
    by_spk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in speech_records:
        by_spk[r["speaker_id"]].append(r)

    # Filter speakers with enough audio for enrollment + exam turns
    speakers = [s for s, utts in by_spk.items() if len(utts) >= 3]
    rng.shuffle(speakers)

    n_total = len(speakers)
    n_train = max(6, int(n_total * float(cfg["split"]["train_speaker_ratio"])))
    n_val = max(6, int(n_total * float(cfg["split"]["val_speaker_ratio"])))
    train_spks = set(speakers[:n_train])
    val_spks = set(speakers[n_train : n_train + n_val])
    test_spks = set(speakers[n_train + n_val :])

    if len(test_spks) < 6:
        raise RuntimeError(
            f"Not enough speakers for test split ({len(test_spks)}). Need at least 6 speakers per split."
        )

    for split_name, spk_set in [("train", train_spks), ("val", val_spks), ("test", test_spks)]:
        rows = [r for s in sorted(spk_set) for r in by_spk[s]]
        write_jsonl(manifest_dir / f"speakers_{split_name}.jsonl", rows)
        print(f"[SPLIT] {split_name}: {len(spk_set)} speakers, {len(rows)} utterances")

    rirs_bundle = prepare_rirs_noises(cfg, raw_dir)
    musan_noises = prepare_musan(cfg, raw_dir)

    all_noises = rirs_bundle["point_noises"] + musan_noises
    write_jsonl(manifest_dir / "rirs.jsonl", [{"path": p} for p in rirs_bundle["rirs"]])
    write_jsonl(manifest_dir / "noises.jsonl", [{"path": p} for p in all_noises])
    print(f"[DONE] Manifests saved to {manifest_dir.resolve()}")


if __name__ == "__main__":
    main()
