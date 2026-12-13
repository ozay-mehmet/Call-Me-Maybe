#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   caller.py                                            :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mozay <mozay@student.42kocaeli.com.tr>       +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/12/13 00:04:45 by mozay               #+#    #+#            #
#   Updated: 2026/12/13 16:29:32 by mozay              ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import json

from .decoder import Decoder
from .models import FunctionCall, FunctionDef

INSTRUCTIONS = (
    "You are a function-calling assistant. Pick the function that best "
    "matches the user's request and fill in its arguments.\n"
    "Rules:\n"
    "- Copy text values exactly as written in the request.\n"
    "- A regex must match exactly what the user wants replaced, nothing "
    "more: no extra spaces or characters around it.\n"
    "- A replacement must be exactly the text the user asked for.\n"
    "- Answer only with JSON.\n\nAvailable functions:\n"
)


def describe(func: FunctionDef) -> str:
    """One line per function: name(params): description."""
    params = ", ".join(f"{n}: {p.type}" for n, p in func.parameters.items())
    return f"- {func.name}({params}): {func.description}"


def build_context(prompt: str, functions: list[FunctionDef]) -> str:
    """Chat-formatted text the model reads before it starts answering."""
    system = INSTRUCTIONS + "\n".join(describe(f) for f in functions)
    return (f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def make_call(decoder: Decoder, prompt: str,
              functions: list[FunctionDef]) -> FunctionCall:
    """Choose the function with the LLM, then generate each argument."""
    decoder.ids = []
    decoder.add_text(build_context(prompt, functions))

    # 1) the function name: only the real names are allowed
    decoder.add_text('{"name": "')
    chosen = decoder.choose([f.name + '"' for f in functions])
    func = next(f for f in functions if f.name + '"' == chosen)
    decoder.add_text(', "parameters": {')

    # 2) the arguments, one by one, in the order of the definition
    params = {}
    for i, (pname, spec) in enumerate(func.parameters.items()):
        separator = ", " if i > 0 else ""
        decoder.add_text(f"{separator}{json.dumps(pname)}: ")
        params[pname] = decoder.generate_value(spec.type)
    return FunctionCall(prompt=prompt, name=func.name, parameters=params)
