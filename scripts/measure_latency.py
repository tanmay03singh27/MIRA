"""Measure end-to-end API latency on this machine. Start the server first.

.venv\\Scripts\\python scripts\\measure_latency.py
"""

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import httpx

FIXTURES = Path(__file__).resolve().parents[1] / "backend/tests/fixtures"
SCORES = {"Depression_Score": 10, "Anxiety_Score": 8, "Stress_Score": 12}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--runs", type=int, default=40)
    args = parser.parse_args()

    photo = (FIXTURES / "astronaut.png").read_bytes()
    clip = (FIXTURES / "03-01-08-02-02-02-24.wav").read_bytes()
    api = f"{args.url}/api/v1"
    with httpx.Client(timeout=30) as client:
        calls = {
            "face": lambda: client.post(f"{api}/predict/face", files={"image": photo}),
            "voice": lambda: client.post(f"{api}/predict/voice", files={"audio": clip}),
            "stress": lambda: client.post(f"{api}/predict/stress", json=SCORES),
            "combined": lambda: client.post(f"{api}/predict/combined", files={"image": photo, "audio": clip}, data={"stress": json.dumps(SCORES)}),
            "explain_face": lambda: client.post(f"{api}/explain/face", files={"image": photo}),
        }
        print(f"{platform.processor()} | Python {platform.python_version()} | {args.runs} runs, one at a time")
        print(f"{'endpoint':14}{'first':>9}{'p50':>9}{'p95':>9}   (ms, including HTTP)")
        for name, call in calls.items():
            times = []
            for _ in range(args.runs):
                started = time.perf_counter()
                call().raise_for_status()
                times.append((time.perf_counter() - started) * 1000)
            p95 = statistics.quantiles(times, n=20, method="inclusive")[-1]
            print(f"{name:14}{times[0]:9.1f}{statistics.median(times):9.1f}{p95:9.1f}")


if __name__ == "__main__":
    main()
