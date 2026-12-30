"""Realtime Multi-Machine Mic Integrity Demo Server (FastAPI + WebSocket).

Designed for Hugging Face Spaces (Docker, port 7860) and local testing.
Runs model v2 (`mic_integrity.onnx`) + PACE `onnx-community/wespeaker-voxceleb-resnet34-LM`
continuously across all connected student microphones in a room.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import librosa
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

# Resolve project root so we can import src.* both locally and inside Docker
DEMO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DEMO_DIR.parent
for candidate in [DEMO_DIR, PROJECT_ROOT]:
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from src.campp_extractor import WeSpeakerONNXExtractor
from src.runtime_adapter import MicIntegrityGuard
from src.schema import MicWindowFeatures

SR = 16000
WINDOW_SEC = 1.5
WINDOW_SAMPLES = int(SR * WINDOW_SEC)
EVAL_INTERVAL_SEC = 1.0
EPS = 1e-8

# Locate mic_integrity.onnx (Docker path or local repo path)
DEFAULT_MODEL_CANDIDATES = [
    Path(os.environ.get("MIC_INTEGRITY_MODEL", "")),
    DEMO_DIR / "mic_integrity.onnx",
    PROJECT_ROOT / "notebooks" / "output" / "mic_integrity.onnx",
]


def resolve_model_path() -> Path:
    for p in DEFAULT_MODEL_CANDIDATES:
        if p and str(p) != "." and p.is_file():
            return p
    raise FileNotFoundError(
        "Could not find mic_integrity.onnx. Set MIC_INTEGRITY_MODEL or place it next to server.py."
    )


def rms_db(wav: np.ndarray) -> float:
    if wav.size == 0:
        return -60.0
    val = float(np.sqrt(np.mean(np.square(wav)) + EPS))
    return float(20.0 * np.log10(max(val, 1e-6)))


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


@dataclass
class StudentState:
    student_id: str
    websocket: WebSocket
    ring_buffer: np.ndarray = field(default_factory=lambda: np.zeros(WINDOW_SAMPLES, dtype=np.float32))
    noise_floor_db: float = -45.0
    noise_calibrated: bool = False
    embedding: Optional[np.ndarray] = None
    enrolled: bool = False
    monitoring: bool = False
    last_rms_db: float = -60.0
    last_audio_ts: float = 0.0
    recent_labels: deque = field(default_factory=lambda: deque(maxlen=2))

    # Recording state for Phase 0 (noise calibration / enrollment)
    capture_mode: Optional[str] = None  # None | "noise" | "enroll"
    capture_target_samples: int = 0
    capture_chunks: List[np.ndarray] = field(default_factory=list)
    capture_bleed_rms: Dict[str, List[float]] = field(default_factory=dict)

    def push_audio(self, pcm: np.ndarray) -> None:
        n = len(pcm)
        if n == 0:
            return
        if n >= WINDOW_SAMPLES:
            self.ring_buffer[:] = pcm[-WINDOW_SAMPLES:]
        else:
            self.ring_buffer[:-n] = self.ring_buffer[n:]
            self.ring_buffer[-n:] = pcm
        self.last_rms_db = rms_db(pcm)
        self.last_audio_ts = time.time()


class RoomManager:
    def __init__(self) -> None:
        self.rooms: Dict[str, Dict[str, StudentState]] = {}

    def get_room(self, room_id: str) -> Dict[str, StudentState]:
        return self.rooms.setdefault(room_id, {})

    async def broadcast(self, room_id: str, payload: dict) -> None:
        room = self.rooms.get(room_id, {})
        dead: List[str] = []
        msg = json.dumps(payload, ensure_ascii=False)
        for sid, st in list(room.items()):
            try:
                await st.websocket.send_text(msg)
            except Exception:
                dead.append(sid)
        for sid in dead:
            room.pop(sid, None)

    def room_roster(self, room_id: str) -> List[dict]:
        room = self.rooms.get(room_id, {})
        return [
            {
                "student_id": sid,
                "noise_calibrated": st.noise_calibrated,
                "noise_floor_db": round(st.noise_floor_db, 1),
                "enrolled": st.enrolled,
                "monitoring": st.monitoring,
                "rms_db": round(st.last_rms_db, 1),
                "capture_mode": st.capture_mode,
            }
            for sid, st in sorted(room.items())
        ]


app = FastAPI(title="Phase 0 & Mic Integrity Realtime Demo")
manager = RoomManager()
extractor: Optional[WeSpeakerONNXExtractor] = None
guard: Optional[MicIntegrityGuard] = None


@app.on_event("startup")
async def startup_event() -> None:
    global extractor, guard
    model_path = resolve_model_path()
    guard = MicIntegrityGuard(model_path)
    extractor = WeSpeakerONNXExtractor()
    print(f"[STARTUP] MicIntegrityGuard loaded from {model_path}")
    asyncio.create_task(realtime_eval_loop())


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": guard is not None and extractor is not None,
        "rooms": {rid: len(r) for rid, r in manager.rooms.items()},
    }


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    html_path = DEMO_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


async def finish_phase0_capture(room_id: str, st: StudentState) -> None:
    mode = st.capture_mode
    chunks = st.capture_chunks
    bleed_log = st.capture_bleed_rms
    st.capture_mode = None
    st.capture_chunks = []
    st.capture_bleed_rms = {}

    if not chunks:
        return
    wav = np.concatenate(chunks).astype(np.float32)

    if mode == "noise":
        st.noise_floor_db = float(np.clip(rms_db(wav), -58.0, -28.0))
        st.noise_calibrated = True
        await manager.broadcast(
            room_id,
            {
                "type": "phase0_event",
                "student_id": st.student_id,
                "event": "noise_done",
                "noise_floor_db": round(st.noise_floor_db, 1),
                "message": f"{st.student_id}: Da do nhieu nen xong ({st.noise_floor_db:.1f} dBFS).",
            },
        )

    elif mode == "enroll":
        assert extractor is not None
        emb = extractor.extract_from_array(wav, SR)
        if emb is None:
            await manager.broadcast(
                room_id,
                {
                    "type": "phase0_event",
                    "student_id": st.student_id,
                    "event": "enroll_failed",
                    "message": f"{st.student_id}: Khong trich duoc giong noi, vui long noi to va ro hon!",
                },
            )
            return

        st.embedding = emb
        st.enrolled = True

        # Check voice similarity against already enrolled peers
        room = manager.get_room(room_id)
        sim_warnings = []
        for other_id, other_st in room.items():
            if other_id != st.student_id and other_st.enrolled and other_st.embedding is not None:
                sim = extractor.cosine_similarity(emb, other_st.embedding)
                if sim > 0.72:
                    sim_warnings.append(
                        f"Giong {st.student_id} kha giong {other_id} (sim={sim:.2f})."
                    )

        # Phase 0 Active Bleed Test across other connected mics
        mic_rms_map = {st.student_id: rms_db(wav)}
        nf_map = {st.student_id: st.noise_floor_db}
        for other_id, vals in bleed_log.items():
            if vals and other_id in room:
                mic_rms_map[other_id] = float(np.percentile(vals, 85))
                nf_map[other_id] = room[other_id].noise_floor_db

        bleed_warnings = MicIntegrityGuard.check_phase0_active_bleed(
            speaking_student_id=st.student_id,
            mic_rms_db_by_student=mic_rms_map,
            noise_floor_db_by_student=nf_map,
            bleed_snr_threshold_db=10.0,
        )

        await manager.broadcast(
            room_id,
            {
                "type": "phase0_event",
                "student_id": st.student_id,
                "event": "enroll_done",
                "message": f"{st.student_id}: Da dang ky giong noi Pha 0 thanh cong!",
                "sim_warnings": sim_warnings,
                "bleed_warnings": bleed_warnings,
            },
        )

    await manager.broadcast(room_id, {"type": "roster", "students": manager.room_roster(room_id)})


async def realtime_eval_loop() -> None:
    """Periodically evaluate every actively monitored student's 1.5s audio window."""
    while True:
        await asyncio.sleep(EVAL_INTERVAL_SEC)
        if extractor is None or guard is None:
            continue

        now = time.time()
        for room_id, room in list(manager.rooms.items()):
            if not room:
                continue

            # Broadcast live VU meters / roster
            await manager.broadcast(room_id, {"type": "roster", "students": manager.room_roster(room_id)})

            for sid, st in list(room.items()):
                if not st.monitoring or not st.enrolled or st.embedding is None:
                    continue
                if st.capture_mode is not None:
                    continue
                if (now - st.last_audio_ts) > 2.5:
                    continue

                # Snapshot current 1.5s window of target mic & all peer mics
                self_wav = st.ring_buffer.copy()
                self_rms = rms_db(self_wav)
                self_nf = st.noise_floor_db
                self_snr = self_rms - self_nf
                vad_ratio, zcr = speech_activity_and_zcr(self_wav, self_nf)

                emb = extractor.extract_from_array(self_wav, SR)
                sim_owner = extractor.cosine_similarity(emb, st.embedding)

                peers = [
                    (oid, ost)
                    for oid, ost in room.items()
                    if oid != sid and ost.enrolled and ost.embedding is not None
                ]

                if peers:
                    peer_sims = [
                        (oid, ost, extractor.cosine_similarity(emb, ost.embedding))
                        for oid, ost in peers
                    ]
                    peer_sims.sort(key=lambda x: x[2], reverse=True)
                    best_peer_id, best_peer_st, max_sim_peer = peer_sims[0]
                    second_sim_peer = peer_sims[1][2] if len(peer_sims) > 1 else 0.0
                    enroll_sim_owner_peer = extractor.cosine_similarity(st.embedding, best_peer_st.embedding)

                    peer_rms_list = [rms_db(ost.ring_buffer) for _, ost in peers]
                    max_peer_rms = max(peer_rms_list)
                    matched_peer_rms = rms_db(best_peer_st.ring_buffer)
                    peer_vad_cnt = float(
                        sum(1 for _, ost in peers if (rms_db(ost.ring_buffer) - ost.noise_floor_db) > 8.0)
                    )
                else:
                    best_peer_id = "-"
                    max_sim_peer = 0.20
                    second_sim_peer = 0.18
                    enroll_sim_owner_peer = 0.20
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
                    self_snr_db=self_snr,
                    speech_activity_ratio=vad_ratio,
                    zero_crossing_rate=zcr,
                    max_peer_rms_db=max_peer_rms,
                    energy_ratio_self_peer_db=self_rms - max_peer_rms,
                    peer_vad_active_count=peer_vad_cnt,
                    matched_peer_rms_db=matched_peer_rms,
                )

                t0 = time.perf_counter()
                dec = guard.predict(feats)
                infer_ms = (time.perf_counter() - t0) * 1000.0

                st.recent_labels.append(dec.label)
                debounced_alert = (
                    dec.alert_type
                    if (
                        dec.alert_type != "NONE"
                        and len(st.recent_labels) == 2
                        and st.recent_labels[0] == st.recent_labels[1] == dec.label
                    )
                    else "NONE"
                )

                await manager.broadcast(
                    room_id,
                    {
                        "type": "eval",
                        "ts": time.strftime("%H:%M:%S"),
                        "student_id": sid,
                        "best_peer_id": best_peer_id,
                        "label": dec.label,
                        "confidence": dec.confidence,
                        "alert_type": dec.alert_type,
                        "debounced_alert": debounced_alert,
                        "message": dec.message,
                        "infer_ms": round(infer_ms, 2),
                        "metrics": {
                            "sim_owner": round(sim_owner, 3),
                            "max_sim_peer": round(max_sim_peer, 3),
                            "self_rms_db": round(self_rms, 1),
                            "max_peer_rms_db": round(max_peer_rms, 1),
                            "self_snr_db": round(self_snr, 1),
                        },
                    },
                )


@app.websocket("/ws/{room_id}/{student_id}")
async def ws_endpoint(websocket: WebSocket, room_id: str, student_id: str) -> None:
    await websocket.accept()
    room = manager.get_room(room_id)
    st = StudentState(student_id=student_id, websocket=websocket)
    room[student_id] = st
    await manager.broadcast(room_id, {"type": "roster", "students": manager.room_roster(room_id)})

    try:
        while True:
            msg = await websocket.receive()
            if "bytes" in msg and msg["bytes"] is not None:
                pcm = np.frombuffer(msg["bytes"], dtype=np.float32)
                st.push_audio(pcm)

                # If currently capturing Phase 0 noise or enrollment
                if st.capture_mode is not None:
                    st.capture_chunks.append(pcm.copy())
                    if st.capture_mode == "enroll":
                        # Record simultaneous RMS of all other mics for Active Bleed Test
                        for oid, ost in room.items():
                            if oid != student_id:
                                st.capture_bleed_rms.setdefault(oid, []).append(ost.last_rms_db)
                    total_samples = sum(len(c) for c in st.capture_chunks)
                    if total_samples >= st.capture_target_samples:
                        await finish_phase0_capture(room_id, st)

            elif "text" in msg and msg["text"] is not None:
                data = json.loads(msg["text"])
                action = data.get("action")

                if action == "start_noise_cal":
                    st.capture_mode = "noise"
                    st.capture_target_samples = int(SR * 3.0)
                    st.capture_chunks = []
                    await manager.broadcast(room_id, {"type": "roster", "students": manager.room_roster(room_id)})

                elif action == "start_enroll":
                    st.capture_mode = "enroll"
                    st.capture_target_samples = int(SR * 6.0)
                    st.capture_chunks = []
                    st.capture_bleed_rms = {}
                    await manager.broadcast(room_id, {"type": "roster", "students": manager.room_roster(room_id)})

                elif action == "set_monitoring":
                    st.monitoring = bool(data.get("enabled", False))
                    st.recent_labels.clear()
                    await manager.broadcast(room_id, {"type": "roster", "students": manager.room_roster(room_id)})

    except WebSocketDisconnect:
        pass
    finally:
        if room.get(student_id) is st:
            room.pop(student_id, None)
        await manager.broadcast(room_id, {"type": "roster", "students": manager.room_roster(room_id)})
