from __future__ import annotations

import argparse
import json
from pathlib import Path

from baseline import evaluate as evaluate_rule
from llm_baseline import evaluate as evaluate_llm


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare rule baseline and LLM baseline")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--provider", type=str, default="openai", choices=["openai", "gemini"])
    parser.add_argument("--llm-model", type=str, default="gpt-4o-mini")
    parser.add_argument("--output", type=str, default="artifacts/agent_comparison.json")
    args = parser.parse_args()

    rule_report = evaluate_rule(seed=args.seed)
    llm_report = evaluate_llm(seed=args.seed, model=args.llm_model, provider=args.provider)

    merged = {
        "seed": args.seed,
        "rule": {
            "mean_score": rule_report["mean_score"],
            "episodes": rule_report["episodes"],
        },
        "llm": {
            "provider": llm_report["provider"],
            "model": llm_report["model"],
            "mean_score": llm_report["mean_score"],
            "openai_enabled": llm_report["openai_enabled"],
            "gemini_enabled": llm_report["gemini_enabled"],
            "episodes": llm_report["episodes"],
        },
        "delta": round(llm_report["mean_score"] - rule_report["mean_score"], 4),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")

    print(json.dumps(merged, indent=2))
    print(f"Saved comparison report to: {output_path}")


if __name__ == "__main__":
    main()
