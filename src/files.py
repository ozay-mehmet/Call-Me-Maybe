#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   files.py                                             :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mozay <mozay@student.42kocaeli.com.tr>       +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/12/12 23:41:33 by mozay               #+#    #+#            #
#   Updated: 2026/12/12 23:41:44 by mozay              ###   ########.fr      #
#                                                                             #
# ########################################################################### #

"""Reading the input files and writing the output file."""

import json
from pathlib import Path
from typing import Any
from .models import FunctionCall, FunctionDef, PromptItem


def read_json(path: Path) -> Any:
    """Read a JSON file; raise ValueError with a clear message on failure."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError as exc:
        raise ValueError(f"File not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc


def load_functions(path: Path) -> list[FunctionDef]:
    """Load and validate the function definitions."""
    data = read_json(path)
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path} must contain a non-empty JSON array")
    return [FunctionDef(**item) for item in data]


def load_prompts(path: Path) -> list[PromptItem]:
    """Load and validate the prompts."""
    data = read_json(path)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON array")
    return [PromptItem(**item) for item in data]


def save_calls(calls: list[FunctionCall], path: Path) -> None:
    """Write the results as a JSON array."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump([c.model_dump() for c in calls], f, indent=2)
    except OSError as exc:
        raise ValueError(f"Cannot write {path}: {exc}") from exc
