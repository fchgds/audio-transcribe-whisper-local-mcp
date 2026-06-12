#!/usr/bin/env python3
"""Benchmark GPU vs NPU para un archivo de audio.

Uso:
    python benchmark.py <ruta_audio> [model_dir]

Si no pasas argumentos usa la variable de entorno BENCHMARK_AUDIO y el modelo
por defecto models/whisper-large-v3-turbo.
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from audio_transcribe_mcp.server import _transcribe_path

AUDIO_FILE = sys.argv[1] if len(sys.argv) > 1 else os.getenv("BENCHMARK_AUDIO")
MODEL_DIR = sys.argv[2] if len(sys.argv) > 2 else "models/whisper-large-v3-turbo"

if not AUDIO_FILE:
    sys.exit("Falta la ruta del audio. Uso: python benchmark.py <ruta_audio> [model_dir]")

def benchmark_device(device_name: str, num_runs: int = 3):
    times = []
    print(f"\n{'='*60}")
    print(f"Benchmarking {device_name}")
    print(f"{'='*60}")
    print(f"Audio file: {AUDIO_FILE}")
    print(f"Model: {MODEL_DIR}")
    print(f"Runs: {num_runs}\n")

    for run in range(1, num_runs + 1):
        print(f"Run {run}/{num_runs}...", end=" ", flush=True)
        start = time.time()
        try:
            result = _transcribe_path(
                audio_path=AUDIO_FILE,
                model_dir=MODEL_DIR,
                device=device_name,
                language=None,
                task="transcribe",
                return_timestamps=False,
                initial_prompt=None,
                hotwords=None,
            )
            elapsed = time.time() - start
            times.append(elapsed)
            print(f"[OK] {elapsed:.2f}s")
            print(f"  Transcription: {result['text'][:80]}...")
        except Exception as e:
            print(f"[ERROR] {e}")
            return None

    avg_time = sum(times) / len(times)
    min_time = min(times)
    max_time = max(times)

    print(f"\nResults for {device_name}:")
    print(f"  Average: {avg_time:.2f}s")
    print(f"  Min:     {min_time:.2f}s")
    print(f"  Max:     {max_time:.2f}s")

    return {
        "device": device_name,
        "times": times,
        "avg": avg_time,
        "min": min_time,
        "max": max_time,
    }

if __name__ == "__main__":
    print(f"\nAudio Transcription Benchmark: GPU vs NPU")
    print(f"{'='*60}")

    gpu_results = benchmark_device("GPU", num_runs=3)
    npu_results = benchmark_device("NPU", num_runs=3)

    if gpu_results and npu_results:
        print(f"\n{'='*60}")
        print("COMPARISON SUMMARY")
        print(f"{'='*60}")
        print(f"GPU average: {gpu_results['avg']:.2f}s")
        print(f"NPU average: {npu_results['avg']:.2f}s")

        ratio = npu_results['avg'] / gpu_results['avg']
        if ratio < 1:
            faster = "NPU"
            percentage = (1 - ratio) * 100
        else:
            faster = "GPU"
            percentage = (ratio - 1) * 100

        print(f"\n{faster} is {percentage:.1f}% faster")
        print(f"Speed ratio (NPU/GPU): {ratio:.2f}x")
