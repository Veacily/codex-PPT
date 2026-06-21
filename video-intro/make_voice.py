from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "assets" / "kokoro-v1.0.int8.onnx"
VOICES = ROOT / "assets" / "voices-v1.0.bin"
OUT = ROOT / "assets" / "narration.wav"
TIMING = ROOT / "assets" / "narration-timing.json"

SENTENCES = [
    "这是一个手作作品展示网页，把绒花和捏捏作品放在同一页。",
    "上半部分先讲清楚我是谁、我做什么；下半部分分成作品展示和商品橱窗，让浏览更直接。",
    "你可以先看作品图片、尺寸和简介，再往下看现货、预售、评价和价格。",
    "如果你喜欢，也可以直接扫码联系我，继续了解、下单，或者慢慢聊作品细节。",
]


def main() -> None:
    tts = Kokoro(str(MODEL), str(VOICES))
    sentence_files: list[Path] = []
    timings = []
    cursor = 0.0
    gap = 0.18

    for idx, sentence in enumerate(SENTENCES, start=1):
        audio, sample_rate = tts.create(sentence, voice="zf_xiaobei", speed=1.35, lang="cmn")
        sentence_path = ROOT / "assets" / f"narration_{idx}.wav"
        sf.write(str(sentence_path), audio, sample_rate)
        duration = len(audio) / sample_rate
        sentence_files.append(sentence_path)
        timings.append(
            {
                "text": sentence,
                "start": round(cursor, 3),
                "end": round(cursor + duration, 3),
            }
        )
        cursor += duration + gap

    parts = []
    final_sample_rate = None
    for idx, sentence_path in enumerate(sentence_files):
        audio, sr = sf.read(str(sentence_path), dtype="float32")
        if final_sample_rate is None:
            final_sample_rate = sr
        parts.append(audio)
        if idx < len(sentence_files) - 1:
            silence = np.zeros(int(sr * gap), dtype=np.float32)
            parts.append(silence)

    combined = np.concatenate(parts)
    sf.write(str(OUT), combined, final_sample_rate)
    TIMING.write_text(
        json.dumps(
            {
                "lines": timings,
                "duration": round(len(combined) / final_sample_rate, 3),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {OUT}")
    print(f"wrote {TIMING}")


if __name__ == "__main__":
    main()
