#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   __main__.py                                          :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mozay <mozay@student.42kocaeli.com.tr>       +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/12/13 00:48:30 by mozay               #+#    #+#            #
#   Updated: 2026/12/13 16:29:14 by mozay              ###   ########.fr      #
#                                                                             #
# ########################################################################### #

"""Entry point: uv run python -m src [--functions_definition ...]."""

import argparse
import sys
import time
from pathlib import Path

from .caller import make_call
from .decoder import make_decoder
from .files import load_functions, load_prompts, save_calls
from .models import FunctionCall
from .vocab import load_token_texts


def parse_args() -> argparse.Namespace:
    """Read the command line options."""
    parser = argparse.ArgumentParser(description="Function calling with "
                                     "constrained decoding.")
    parser.add_argument("--functions_definition", type=Path,
                        default=Path("data/input/functions_definition.json"))
    parser.add_argument("--input", type=Path,
                        default=Path("data/input/function_calling_tests.json"))
    parser.add_argument("--output", type=Path,
                        default=Path("data/output/function_calls.json"))
    return parser.parse_args()


def format_call(call: FunctionCall) -> str:
    """Show a call like a normal function call: fn_name(a=1.0, b=2.0)."""
    args = ", ".join(f"{k}={v!r}" for k, v in call.parameters.items())
    return f"{call.name}({args})"


def format_duration(seconds: float) -> str:
    """Show a duration as '1 min 40 s' (or '45 s' if under a minute)."""
    minutes, secs = divmod(int(round(seconds)), 60)
    if minutes == 0:
        return f"{secs} s"
    return f"{minutes} min {secs} s"


def main() -> int:
    """Run the whole pipeline; return the exit code."""
    args = parse_args()
    try:
        functions = load_functions(args.functions_definition)
        prompts = load_prompts(args.input)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        from llm_sdk import Small_LLM_Model  # slow import: do it late
        model = Small_LLM_Model()
        texts = load_token_texts(model.get_path_to_vocab_file())
    except Exception as exc:
        print(f"Error: cannot load the model: {exc}", file=sys.stderr)
        return 1
    decoder = make_decoder(model, texts)

    calls: list[FunctionCall] = []
    total = len(prompts)
    start = time.perf_counter()
    for number, item in enumerate(prompts, 1):
        step_start = time.perf_counter()
        try:
            call = make_call(decoder, item.prompt, functions)
        except Exception as exc:
            print(f"[{number}/{total}] FAILED: {item.prompt!r}: {exc}",
                  file=sys.stderr)
            continue
        calls.append(call)
        step = time.perf_counter() - step_start
        print(f"[{number}/{total}] {step:5.1f}s  {item.prompt}")
        print(f"            -> {format_call(call)}")

    try:
        save_calls(calls, args.output)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    elapsed = time.perf_counter() - start
    print(f"\nDone: {len(calls)}/{total} prompts in "
          f"{format_duration(elapsed)} "
          f"(avg {elapsed / max(total, 1):.1f} s per prompt)")
    print(f"Output written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
