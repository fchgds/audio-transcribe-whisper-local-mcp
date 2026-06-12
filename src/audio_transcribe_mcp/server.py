from __future__ import annotations

import base64
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP

# Every native DLL used by the transcription path MUST be loaded at startup,
# before mcp.run() starts the stdio transport: loading a DLL for the first
# time inside a tool handler deadlocks the Windows DLL loader, so the first
# tools/call never returns. `import librosa` alone is not enough — it uses
# lazy_loader and defers soundfile (libsndfile) and the resampler (soxr).
import librosa  # noqa: E402
import openvino as ov  # noqa: E402
import openvino_genai  # noqa: E402


def _warm_native_libs() -> None:
    import io

    import numpy as np
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.zeros(1600, dtype="float32"), 8000, format="WAV")
    buf.seek(0)
    librosa.load(buf, sr=16000, mono=True)


_warm_native_libs()

DEFAULT_MODEL_DIR = "models/whisper-large-v3-turbo"
DEFAULT_DEVICE = "GPU"

mcp = FastMCP("audio-transcribe")


@dataclass(frozen=True)
class PipelineKey:
    model_dir: str
    device: str


_pipeline_lock = threading.Lock()
_pipelines: dict[PipelineKey, Any] = {}


def _resolve_model_dir(model_dir: str | None) -> Path:
    configured = model_dir or os.getenv("WHISPER_MODEL_DIR") or DEFAULT_MODEL_DIR
    path = Path(configured).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(
            f"OpenVINO Whisper model directory does not exist: {path}. "
            "Run `export-whisper-openvino --model openai/whisper-large-v3-turbo "
            "--output models/whisper-large-v3-turbo` first."
        )
    return path


def _normalize_language(language: str | None) -> str | None:
    if not language:
        return None
    value = language.strip()
    if not value:
        return None
    if value.startswith("<|") and value.endswith("|>"):
        return value
    return f"<|{value}|>"


def _read_audio_16khz(audio_path: Path) -> list[float]:
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file does not exist: {audio_path}")
    samples, _sample_rate = librosa.load(str(audio_path), sr=16000, mono=True)
    return samples.astype("float32").tolist()


def _get_pipeline(model_dir: Path, device: str):
    key = PipelineKey(str(model_dir), device.upper())
    with _pipeline_lock:
        pipe = _pipelines.get(key)
        if pipe is None:
            # CACHE_DIR persists compiled models so reloads skip recompilation
            # across server restarts.
            cache_dir = model_dir / ".ov_cache"
            pipe = openvino_genai.WhisperPipeline(str(model_dir), key.device, CACHE_DIR=str(cache_dir))
            _pipelines[key] = pipe
        return pipe


def _chunk_to_dict(chunk: Any) -> dict[str, Any]:
    return {
        "start": float(getattr(chunk, "start_ts", 0.0)),
        "end": float(getattr(chunk, "end_ts", 0.0)),
        "text": str(getattr(chunk, "text", "")),
    }


def _result_to_dict(result: Any, include_timestamps: bool) -> dict[str, Any]:
    text = getattr(result, "text", None)
    if text is None:
        texts = getattr(result, "texts", None)
        if texts:
            text = texts[0]
    if text is None:
        text = str(result)

    payload: dict[str, Any] = {"text": str(text).strip()}
    chunks = getattr(result, "chunks", None)
    if include_timestamps and chunks is not None:
        payload["chunks"] = [_chunk_to_dict(chunk) for chunk in chunks]
    return payload


def _transcribe_path(
    audio_path: str,
    model_dir: str | None,
    device: str,
    language: str | None,
    task: Literal["transcribe", "translate"],
    return_timestamps: bool,
    initial_prompt: str | None,
    hotwords: str | None,
) -> dict[str, Any]:
    resolved_model_dir = _resolve_model_dir(model_dir)
    resolved_audio_path = Path(audio_path).expanduser().resolve()
    audio = _read_audio_16khz(resolved_audio_path)
    pipe = _get_pipeline(resolved_model_dir, device)

    generate_kwargs: dict[str, Any] = {
        "task": task,
        "return_timestamps": return_timestamps,
    }
    normalized_language = _normalize_language(language)
    if normalized_language:
        generate_kwargs["language"] = normalized_language
    if initial_prompt:
        generate_kwargs["initial_prompt"] = initial_prompt
    if hotwords:
        generate_kwargs["hotwords"] = hotwords

    result = pipe.generate(audio, **generate_kwargs)
    payload = _result_to_dict(result, return_timestamps)
    payload.update(
        {
            "audio_path": str(resolved_audio_path),
            "model_dir": str(resolved_model_dir),
            "device": device.upper(),
            "task": task,
            "language": normalized_language or "auto",
        }
    )
    return payload


@mcp.tool()
def transcribe_audio_file(
    audio_path: str,
    model_dir: str | None = None,
    device: str = DEFAULT_DEVICE,
    language: str | None = None,
    task: Literal["transcribe", "translate"] = "transcribe",
    return_timestamps: bool = False,
    initial_prompt: str | None = None,
    hotwords: str | None = None,
) -> dict[str, Any]:
    """Transcribe a local audio file with a local OpenVINO Whisper model.

    Args:
        audio_path: Path to an audio file on this machine. WAV is safest; other formats need ffmpeg/audioread support.
        model_dir: Directory containing an exported OpenVINO Whisper model. Defaults to WHISPER_MODEL_DIR or models/whisper-large-v3-turbo.
        device: OpenVINO device, for example CPU, GPU, NPU, AUTO, or HETERO:GPU,CPU.
        language: Optional ISO-like language token such as es, en, fr. Auto-detects when omitted.
        task: transcribe keeps the source language; translate returns English text.
        return_timestamps: Include sentence-level timestamp chunks when supported by the model.
        initial_prompt: Optional text prompt to bias spelling, style, or vocabulary.
        hotwords: Optional recurring terms/names to bias recognition across all windows.
    """

    return _transcribe_path(
        audio_path=audio_path,
        model_dir=model_dir,
        device=device,
        language=language,
        task=task,
        return_timestamps=return_timestamps,
        initial_prompt=initial_prompt,
        hotwords=hotwords,
    )


@mcp.tool()
def transcribe_audio_base64(
    audio_base64: str,
    suffix: str = ".wav",
    model_dir: str | None = None,
    device: str = DEFAULT_DEVICE,
    language: str | None = None,
    task: Literal["transcribe", "translate"] = "transcribe",
    return_timestamps: bool = False,
    initial_prompt: str | None = None,
    hotwords: str | None = None,
) -> dict[str, Any]:
    """Transcribe audio sent as a base64 string.

    Prefer transcribe_audio_file for large files because MCP payloads are not ideal for large binary data.
    """

    safe_suffix = suffix if suffix.startswith(".") else f".{suffix}"
    with tempfile.NamedTemporaryFile(delete=False, suffix=safe_suffix) as temp:
        temp.write(base64.b64decode(audio_base64))
        temp_path = temp.name

    try:
        return _transcribe_path(
            audio_path=temp_path,
            model_dir=model_dir,
            device=device,
            language=language,
            task=task,
            return_timestamps=return_timestamps,
            initial_prompt=initial_prompt,
            hotwords=hotwords,
        )
    finally:
        Path(temp_path).unlink(missing_ok=True)


@mcp.tool()
def list_openvino_devices() -> dict[str, Any]:
    """List OpenVINO runtime devices visible to this Python environment."""

    core = ov.Core()
    return {"devices": list(core.available_devices)}


@mcp.tool()
def clear_model_cache() -> dict[str, Any]:
    """Unload cached Whisper pipelines so the next request reloads the model."""

    with _pipeline_lock:
        count = len(_pipelines)
        _pipelines.clear()
    return {"cleared": count}


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
