---
title: Phase 0 & Mic Integrity Realtime Test
emoji: 🎙️
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
---

# Phase 0 & Mic Integrity — Realtime Multi-Machine Test (Model v2)

Demo realtime cho hệ thống giám sát micro kiến trúc **mỗi sinh viên 1 máy**:
- Đăng ký giọng nói Pha 0 + đo nhiễu nền + Active Bleed Check.
- Giám sát xuyên suốt buổi thi bằng **`onnx-community/wespeaker-voxceleb-resnet34-LM`** + **`mic_integrity.onnx` (v2)**.
