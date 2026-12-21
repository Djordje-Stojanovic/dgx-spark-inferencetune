"""Run the Spark Arena v2 schedule without posting anything."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from llama_benchy.results import BenchmarkMetadata, BenchmarkReport, BenchmarkResults

# sparkrun official spark-arena-v2.yaml, SHA256 60af92c366df5f92b8e5f591fa7efde27a49bab7de26470d9cfd6deca7371e2a
SCHEDULE = [
    (8192, 5), (4096, 5), (8192, 10), (8192, 2), (4096, 2),
    (100000, 5), (100000, 2), (65535, 10), (65535, 1), (0, 1),
    (65535, 5), (32768, 2), (4096, 10), (16384, 1), (8192, 1),
    (32768, 5), (0, 10), (16384, 10), (32768, 1), (0, 5),
    (16384, 5), (100000, 1), (32768, 10), (16384, 2), (0, 2),
    (65535, 2), (4096, 1), (100000, 10),
]
MODEL = os.environ.get("MODEL", "mistralai/NemoChonk-Nano-95B-A7B-Preview")


def run(out, mode, port):
    cases = SCHEDULE if mode == "full" else [(0, c) for c in (1, 2, 5, 10)]
    report = BenchmarkResults()
    report.model_name = MODEL
    started = time.monotonic()
    with (out / "timing.csv").open("x") as timing:
        print("depth,clients,phase,case_ms,api_latency_ms,ttft_ms,pp_tps,tg_tps", file=timing)
        for i, (depth, clients) in enumerate(cases, 1):
            result = out / f"{i:02d}-d{depth}-c{clients}.json"
            cmd = [
                sys.executable, "-m", "llama_benchy", "--base-url", f"http://127.0.0.1:{port}/v1",
                "--model", MODEL, "--served-model-name", "nano", "--tokenizer", str(out / "tokenizer.json"),
                "--depth", str(depth), "--pp", "2048", "--tg", "128", "--enable-prefix-caching",
                "--concurrency", str(clients), "--runs", "3", "--format", "json",
                "--save-result", str(result), "--exit-on-first-fail",
            ]
            if i > 1:
                cmd.extend(["--no-warmup", "--skip-coherence"])
            start = time.monotonic()
            subprocess.run(cmd, check=True)
            elapsed = round(1000 * (time.monotonic() - start))
            task = BenchmarkReport.model_validate_json(result.read_text())
            if i == 1:
                report.metadata = BenchmarkMetadata.model_validate({**task.model_dump(), "max_concurrency": 10})
            for row in task.benchmarks:
                phase = "history" if row.is_context_prefill_phase else "prompt"
                print(depth, clients, phase, elapsed, task.latency_ms, row.e2e_ttft.mean,
                      row.pp_throughput.mean, row.tg_throughput.mean, file=timing, sep=",", flush=True)
            report.runs.extend(task.benchmarks)
            report.save_report(str(out / "results.csv"), "csv", 10)
    (out / "suite.json").write_text(json.dumps({"seconds": time.monotonic() - started, "cases": len(cases)}))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
