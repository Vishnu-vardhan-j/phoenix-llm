"""Measure real local CPU inference throughput. No numbers are claimed until run."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime

from inference.engine import LlamaCppEngine, TransformersEngine
from inference.prompts import build_messages


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark a local model on CPU.")
    parser.add_argument(
        "--engine", choices=("llama_cpp", "transformers"), default="llama_cpp"
    )
    parser.add_argument("--model", required=True, help="GGUF file or HF model path/id")
    parser.add_argument("--prompt", default="Explain what hemoglobin is in one sentence.")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--context", type=int, default=4096)
    args = parser.parse_args()

    if args.engine == "llama_cpp":
        engine = LlamaCppEngine(args.model, n_ctx=args.context, n_threads=args.threads)
    else:
        engine = TransformersEngine(args.model)
    messages = build_messages("medical_qa", args.prompt)
    prompt_tokens = engine.token_count("\n".join(message["content"] for message in messages))

    started = time.perf_counter()
    output = engine.generate(messages, max_tokens=args.max_tokens, temperature=0.2)
    elapsed = time.perf_counter() - started
    output_tokens = engine.token_count(output)

    report = {
        "measured_at": datetime.now(UTC).isoformat(),
        "model_path": args.model,
        "engine": args.engine,
        "device": "cpu",
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "elapsed_seconds": round(elapsed, 3),
        "output_tokens_per_second": round(output_tokens / elapsed, 2) if elapsed else None,
        "note": "Single-run local measurement; not a clinical or comparative benchmark.",
        "output_preview": output[:300],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
