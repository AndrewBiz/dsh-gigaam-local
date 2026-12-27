#!/usr/bin/env python3
"""Warm GigaAM-v4 worker used by the DSH local speech provider.

The protocol is newline-delimited JSON on stdin/stdout. Human-readable
diagnostics go to stderr. Only lines prefixed with ``@@GIGAAM@@ `` are protocol
frames, so library output can never be mistaken for a transcript.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
import wave

PREFIX = "@@GIGAAM@@ "
PROTOCOL_VERSION = 1
SHORT_FORM_LIMIT_SECONDS = 30.0


def emit(message: dict) -> None:
    sys.stdout.write(PREFIX + json.dumps(message, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def log(message: str) -> None:
    sys.stderr.write(message.rstrip() + "\n")
    sys.stderr.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GigaAM-v4 DSH worker")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--threads", type=int, default=4)
    return parser.parse_args()


def inspect_wav(path: str) -> float:
    """Validate the canonical DSH recording and return its duration."""
    with wave.open(path, "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError("GigaAM expects a mono PCM16 WAV recording")
        if source.getframerate() != 16000:
            raise ValueError("GigaAM expects a 16 kHz WAV recording")
        frames = source.getnframes()
        if frames <= 0:
            raise ValueError("The recording is empty")
        return frames / source.getframerate()


def result_text(result: object) -> str:
    """Extract the formatted e2e transcript from a v4 result object."""
    if isinstance(result, dict):
        if "e2e" in result:
            result = result["e2e"]
        elif "raw" in result:
            result = result["raw"]
        elif len(result) == 1:
            result = next(iter(result.values()))
    if isinstance(result, dict):
        text = result.get("text", "")
    else:
        text = getattr(result, "text", "")
    # Dictation is inserted as one draft fragment; collapse layout-only whitespace.
    return " ".join(str(text).split())


def main() -> int:
    args = parse_args()

    try:
        import torch
        from transformers import AutoModel

        torch.set_num_threads(max(1, args.threads))
        # PyTorch 2.16's oneDNN RNN primitive fails on macOS arm64 with
        # "could not create a primitive". The RNN-T decoder LSTM runs on the
        # native CPU path instead; the encoder still uses SDPA.
        if hasattr(torch.backends, "mkldnn"):
            torch.backends.mkldnn.enabled = False
        emit({"type": "booting", "protocol": PROTOCOL_VERSION})
    except BaseException as error:  # pragma: no cover - startup diagnostics only
        traceback.print_exc(file=sys.stderr)
        emit({"type": "error", "stage": "import", "error": f"{type(error).__name__}: {error}"})
        return 1

    model = None
    load_seconds = 0.0

    def load() -> None:
        nonlocal model, load_seconds
        if model is not None:
            return
        started = time.monotonic()
        log(f"Loading GigaAM-v4 from {args.model_dir}")
        model = AutoModel.from_pretrained(
            args.model_dir,
            trust_remote_code=True,
            local_files_only=True,
        )
        model.eval()
        load_seconds = time.monotonic() - started
        log(f"GigaAM-v4 loaded in {load_seconds:.2f}s")
        emit({"type": "loaded", "protocol": PROTOCOL_VERSION, "loadSeconds": load_seconds})

    try:
        load()
    except BaseException as error:  # pragma: no cover - startup diagnostics only
        traceback.print_exc(file=sys.stderr)
        emit({"type": "error", "stage": "load", "error": f"{type(error).__name__}: {error}"})
        return 1

    for line in sys.stdin:
        if not line.strip():
            continue
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            operation = request.get("type")
            if operation == "ping":
                emit({"id": request_id, "ok": True, "pong": True})
                continue
            if operation != "transcribe":
                raise ValueError(f"Unsupported operation: {operation!r}")
            path = request.get("path")
            if not isinstance(path, str) or not path:
                raise ValueError("Missing recording path")
            audio_seconds = inspect_wav(path)
            requested_language = request.get("language")
            language = requested_language if requested_language in ("ru", "en") else None
            started = time.monotonic()
            if audio_seconds > SHORT_FORM_LIMIT_SECONDS:
                result = model.transcribe_longform(path, language=language)
            else:
                result = model.transcribe(path, language=language)
            inference_seconds = time.monotonic() - started
            text = result_text(result)
            emit({
                "id": request_id,
                "ok": True,
                "text": text,
                "audioSeconds": audio_seconds,
                "inferenceSeconds": inference_seconds,
                "modelLoadSeconds": load_seconds,
            })
        except BaseException as error:
            traceback.print_exc(file=sys.stderr)
            emit({"id": request_id, "ok": False, "error": f"{type(error).__name__}: {error}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
