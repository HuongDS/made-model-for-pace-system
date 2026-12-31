"""Scenario & Latency Test Suite for trained `mic_integrity.onnx`.

Runs directly on CPU using `onnxruntime` (no audio files or mic required) to verify:
1. OWNER_OK: Owner speaking clearly into their own mic.
2. PEER_BLEED (clear): Peer voice leaking into owner's mic while peer's mic is loud.
3. PEER_BLEED (far-field degraded): Peer embedding degraded by distance/reverb, rescued by Cross-Mic Sync.
4. UNKNOWN_VOICE: Unenrolled intruder speaking while all peer mics are quiet.
5. NOISE_UNCERTAIN: Room noise / very short non-speech burst.
6. Phase 0 Active Bleed Check (`check_phase0_active_bleed`).
7. Local CPU ONNX latency benchmark (p50 / p95).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime_adapter import MicIntegrityGuard
from src.schema import MicWindowFeatures

DEFAULT_MODEL = PROJECT_ROOT / "notebooks" / "output" / "mic_integrity.onnx"


SCENARIOS = [
    (
        "1. OWNER_OK (Chu may noi ro)",
        "OWNER_OK",
        MicWindowFeatures(
            sim_owner=0.76,
            max_sim_peer=0.22,
            second_sim_peer=0.18,
            margin_owner_peer=0.54,
            sim_peer_gap=0.04,
            enroll_sim_owner_peer=0.24,
            self_rms_db=-18.0,
            self_noise_floor_db=-44.0,
            self_snr_db=26.0,
            speech_activity_ratio=0.82,
            zero_crossing_rate=0.06,
            max_peer_rms_db=-42.0,
            energy_ratio_self_peer_db=24.0,
            peer_vad_active_count=0.0,
            matched_peer_rms_db=-43.0,
        ),
    ),
    (
        "2. PEER_BLEED (SV khac ngoi gan lot giong ro)",
        "PEER_BLEED",
        MicWindowFeatures(
            sim_owner=0.20,
            max_sim_peer=0.64,
            second_sim_peer=0.19,
            margin_owner_peer=-0.44,
            sim_peer_gap=0.45,
            enroll_sim_owner_peer=0.21,
            self_rms_db=-30.0,
            self_noise_floor_db=-44.0,
            self_snr_db=14.0,
            speech_activity_ratio=0.65,
            zero_crossing_rate=0.07,
            max_peer_rms_db=-16.0,
            energy_ratio_self_peer_db=-14.0,
            peer_vad_active_count=1.0,
            matched_peer_rms_db=-16.0,
        ),
    ),
    (
        "3. PEER_BLEED (Far-field meo embedding, Cross-Mic Sync cuu)",
        "PEER_BLEED",
        MicWindowFeatures(
            sim_owner=0.18,
            max_sim_peer=0.34,
            second_sim_peer=0.20,
            margin_owner_peer=-0.16,
            sim_peer_gap=0.14,
            enroll_sim_owner_peer=0.22,
            self_rms_db=-33.0,
            self_noise_floor_db=-45.0,
            self_snr_db=12.0,
            speech_activity_ratio=0.55,
            zero_crossing_rate=0.08,
            max_peer_rms_db=-15.5,
            energy_ratio_self_peer_db=-17.5,
            peer_vad_active_count=1.0,
            matched_peer_rms_db=-15.5,
        ),
    ),
    (
        "4. UNKNOWN_VOICE (Giong la nhac bai, cac mic khac im lang)",
        "UNKNOWN_VOICE",
        MicWindowFeatures(
            sim_owner=0.19,
            max_sim_peer=0.23,
            second_sim_peer=0.21,
            margin_owner_peer=-0.04,
            sim_peer_gap=0.02,
            enroll_sim_owner_peer=0.20,
            self_rms_db=-20.0,
            self_noise_floor_db=-44.0,
            self_snr_db=24.0,
            speech_activity_ratio=0.78,
            zero_crossing_rate=0.06,
            max_peer_rms_db=-43.0,
            energy_ratio_self_peer_db=23.0,
            peer_vad_active_count=0.0,
            matched_peer_rms_db=-43.5,
        ),
    ),
    (
        "5. NOISE_UNCERTAIN (Nhieu phong / khong co tieng noi)",
        "NOISE_UNCERTAIN",
        MicWindowFeatures(
            sim_owner=0.05,
            max_sim_peer=0.08,
            second_sim_peer=0.04,
            margin_owner_peer=-0.03,
            sim_peer_gap=0.04,
            enroll_sim_owner_peer=0.22,
            self_rms_db=-43.5,
            self_noise_floor_db=-44.0,
            self_snr_db=0.5,
            speech_activity_ratio=0.03,
            zero_crossing_rate=0.18,
            max_peer_rms_db=-43.0,
            energy_ratio_self_peer_db=-0.5,
            peer_vad_active_count=0.0,
            matched_peer_rms_db=-43.5,
        ),
    ),
    (
        "6. PEER_BLEED (Thiet bi thu nho -33/-41 dBFS nhu dien thoai/laptop that)",
        "PEER_BLEED",
        MicWindowFeatures(
            sim_owner=0.26,
            max_sim_peer=0.41,
            second_sim_peer=0.18,
            margin_owner_peer=-0.15,
            sim_peer_gap=0.23,
            enroll_sim_owner_peer=0.22,
            self_rms_db=-41.4,
            self_noise_floor_db=-55.0,
            self_snr_db=13.6,
            speech_activity_ratio=0.60,
            zero_crossing_rate=0.07,
            max_peer_rms_db=-33.2,
            energy_ratio_self_peer_db=-8.2,
            peer_vad_active_count=1.0,
            matched_peer_rms_db=-33.2,
        ),
    ),
]


def main() -> None:
    if not DEFAULT_MODEL.exists():
        raise FileNotFoundError(f"Model not found: {DEFAULT_MODEL}")

    guard = MicIntegrityGuard(DEFAULT_MODEL)
    print(f"Loaded ONNX model: {DEFAULT_MODEL} ({DEFAULT_MODEL.stat().st_size / 1024:.1f} KB)\n")

    passed = 0
    for title, expected, feats in SCENARIOS:
        dec = guard.predict(feats)
        ok = dec.label == expected
        passed += int(ok)
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {title}")
        print(f"       Expected={expected} | Predicted={dec.label} (conf={dec.confidence:.4f})")
        print(f"       Alert={dec.alert_type} -> {dec.message}")
        print(f"       Probs={dec.probabilities}\n")

    # Test Phase 0 Active Bleed Check
    print("--- Phase 0 Active Bleed Test ---")
    warnings = MicIntegrityGuard.check_phase0_active_bleed(
        speaking_student_id="SV_A",
        mic_rms_db_by_student={"SV_A": -16.0, "SV_B": -29.0, "SV_C": -44.0},
        noise_floor_db_by_student={"SV_A": -44.0, "SV_B": -45.0, "SV_C": -45.0},
        bleed_snr_threshold_db=10.0,
    )
    print(f"Warnings detected: {len(warnings)}")
    for w in warnings:
        print(f"  -> {w['message']}")

    # Benchmark local CPU latency
    sample_feat = SCENARIOS[0][2]
    latencies = []
    for _ in range(300):
        t0 = time.perf_counter()
        guard.predict(sample_feat)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    print("\n--- Local CPU ONNX Latency (300 runs) ---")
    print(f"p50 = {np.percentile(latencies, 50):.3f} ms | p95 = {np.percentile(latencies, 95):.3f} ms")
    print(f"\nSUMMARY: {passed}/{len(SCENARIOS)} scenarios passed.")

    if passed != len(SCENARIOS):
        sys.exit(1)


if __name__ == "__main__":
    main()
