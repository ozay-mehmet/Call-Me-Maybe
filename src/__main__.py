#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   __main__.py                                          :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mozay <mozay@student.42kocaeli.com.tr>       +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/12/05 14:55:22 by mozay               #+#    #+#            #
#   Updated: 2026/12/13 00:33:33 by mozay              ###   ########.fr      #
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
    start = time.time()
    for item in prompts:
        try:
            call = make_call(decoder, item.prompt, functions)
        except Exception as exc:
            print(f"Warning: skipped {item.prompt!r}: {exc}", file=sys.stderr)
            continue
        calls.append(call)
        print(f"{item.prompt!r} -> {call.name} {call.parameters}")

    try:
        save_calls(calls, args.output)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Done: {len(calls)}/{len(prompts)} prompts in "
          f"{time.time() - start:.1f}s -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
