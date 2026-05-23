#!/usr/bin/env python3
"""Run BFCL with repo-local model registrations for vllm-mlx endpoints."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

from dotenv import load_dotenv

from bfcl_eval._llm_response_generation import main as generation_main
from bfcl_eval.constants.eval_config import DOTENV_PATH
from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
from bfcl_eval.eval_checker.eval_runner import main as evaluation_main
from bfcl_eval.model_handler.local_inference.qwen import QwenHandler
from bfcl_eval.model_handler.local_inference.qwen_fc import QwenFCHandler


def split_csv(value: str | None, default: list[str] | None = None) -> list[str]:
    if value is None:
        return default or []
    return [item.strip() for item in value.split(",") if item.strip()]


def register_model(args: argparse.Namespace) -> None:
    handler = QwenHandler if args.prompt_mode else QwenFCHandler
    MODEL_CONFIG_MAPPING[args.model_id] = ModelConfig(
        model_name=args.served_model_name,
        display_name=f"{args.served_model_name} ({'Prompt' if args.prompt_mode else 'FC'})",
        url=f"https://huggingface.co/{args.model_repo}",
        org="mlx-community",
        license="unknown",
        model_handler=handler,
        input_price=None,
        output_price=None,
        is_fc_model=not args.prompt_mode,
        underscore_to_dot=False,
    )


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-repo", required=True)
    parser.add_argument("--served-model-name", required=True)
    parser.add_argument(
        "--prompt-mode",
        action="store_true",
        help="Use BFCL prompt-mode Qwen handler instead of Qwen function-call handler.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run BFCL after registering a vllm-mlx served Qwen model."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate")
    add_common_args(generate)
    generate.add_argument("--test-category", default="single_turn")
    generate.add_argument("--temperature", type=float, default=0.001)
    generate.add_argument("--num-threads", type=int, default=1)
    generate.add_argument("--backend", default="vllm", choices=["vllm", "sglang"])
    generate.add_argument("--result-dir", default="result")
    generate.add_argument("--allow-overwrite", action="store_true")
    generate.add_argument("--run-ids", action="store_true")
    generate.add_argument("--include-input-log", action="store_true")
    generate.add_argument("--exclude-state-log", action="store_true")

    evaluate = subparsers.add_parser("evaluate")
    add_common_args(evaluate)
    evaluate.add_argument("--test-category", default="single_turn")
    evaluate.add_argument("--result-dir", default="result")
    evaluate.add_argument("--score-dir", default="score")
    evaluate.add_argument("--partial-eval", action="store_true")

    return parser


def main() -> None:
    args = build_parser().parse_args()
    load_dotenv(dotenv_path=DOTENV_PATH, verbose=True, override=True)
    register_model(args)

    test_categories = split_csv(args.test_category, ["single_turn"])

    if args.command == "generate":
        generation_main(
            SimpleNamespace(
                model=[args.model_id],
                test_category=test_categories,
                temperature=args.temperature,
                include_input_log=args.include_input_log,
                exclude_state_log=args.exclude_state_log,
                num_gpus=1,
                num_threads=args.num_threads,
                gpu_memory_utilization=0.9,
                backend=args.backend,
                skip_server_setup=True,
                local_model_path=None,
                result_dir=args.result_dir,
                allow_overwrite=args.allow_overwrite,
                run_ids=args.run_ids,
                enable_lora=False,
                max_lora_rank=None,
                lora_modules=None,
            )
        )
    elif args.command == "evaluate":
        evaluation_main(
            [args.model_id],
            test_categories,
            args.result_dir,
            args.score_dir,
            args.partial_eval,
        )


if __name__ == "__main__":
    main()
