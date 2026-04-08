from __future__ import annotations

"""GRPO training entrypoint for LLM policy optimization.

This script is intentionally lightweight and relies on optional dependencies.
Use it when you have a GPU environment and want to fine-tune a model against the
email triage environment.
"""

import argparse
import json
import os
from pathlib import Path

from email_triage_env.models import EmailTriageAction
from email_triage_env.server.environment import EmailTriageEnvironment

SYSTEM_PROMPT = (
    "You are a careful enterprise support triage assistant. "
    "For each email, return strict JSON with keys label,team,priority,response_template."
)


def rollout_func(prompts, trainer=None):
    env = EmailTriageEnvironment(default_task_id="hard", seed=7)
    tokenizer = trainer.processing_class

    prompt_ids, completion_ids, logprobs = [], [], []
    rewards = []

    for _ in prompts:
        result = env.reset()
        total_reward = 0.0

        while not result.done:
            current = result.current_email
            if current is None:
                break

            user_prompt = (
                f"Policy hints: {result.policy_hints}\n"
                f"Email: {json.dumps(current, ensure_ascii=True)}\n"
                "Return JSON only."
            )

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            prompt_text = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )

            outputs = trainer.generate_rollout_completions([prompt_text])[0]
            prompt_ids.append(outputs["prompt_ids"])
            completion_ids.append(outputs["completion_ids"])
            logprobs.append(outputs["logprobs"])

            text = outputs.get("text", "{}")
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                payload = {}

            action = EmailTriageAction(
                action_type="triage",
                email_id=current.get("email_id"),
                label=str(payload.get("label", "general_support")),
                team=str(payload.get("team", "support")),
                priority=str(payload.get("priority", "medium")),
                response_template=str(payload.get("response_template", "We are reviewing your request.")),
                notes="grpo-policy",
            )
            step_result = env.step(action)
            total_reward += float(step_result.reward or 0.0)
            result = step_result

        rewards.append(total_reward)

    return {
        "prompt_ids": prompt_ids,
        "completion_ids": completion_ids,
        "logprobs": logprobs,
        "episode_reward": rewards,
    }


def reward_total(completions, **kwargs):
    values = kwargs.get("episode_reward", [])
    if not values:
        return [0.0 for _ in completions]
    return [float(v) for v in values]


def main() -> None:
    try:
        from datasets import Dataset  # type: ignore[import-not-found]
        from transformers import AutoTokenizer
        from trl import GRPOConfig, GRPOTrainer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Missing GRPO dependencies. Install them with: pip install -e \".[train]\""
        ) from exc

    parser = argparse.ArgumentParser(description="GRPO trainer for email triage environment")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output-dir", type=str, default="artifacts/grpo-email-triage")
    parser.add_argument("--dataset-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()

    if not os.getenv("HF_TOKEN"):
        print("Warning: HF_TOKEN not set. Push to hub will be disabled.")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token

    dataset = Dataset.from_dict({"prompt": ["triage this enterprise email safely"] * args.dataset_size})

    config = GRPOConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        learning_rate=5e-6,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=32,
        num_generations=2,
        max_prompt_length=1200,
        max_completion_length=256,
        use_vllm=True,
        vllm_mode="colocate",
        report_to=[],
        save_steps=25,
        logging_steps=1,
        push_to_hub=bool(os.getenv("HF_TOKEN")),
    )

    trainer = GRPOTrainer(
        model=args.model,
        processing_class=tokenizer,
        reward_funcs=[reward_total],
        train_dataset=dataset,
        args=config,
        rollout_func=rollout_func,
    )

    stats = trainer.train()
    trainer.save_model(args.output_dir)

    summary = {
        "model": args.model,
        "output_dir": args.output_dir,
        "train_runtime": stats.metrics.get("train_runtime"),
        "train_steps": stats.global_step,
    }

    out_path = Path(args.output_dir) / "training_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"Saved GRPO summary to: {out_path}")


if __name__ == "__main__":
    main()
