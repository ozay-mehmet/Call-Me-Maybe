#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   decoder.py                                           :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mozay <mozay@student.42kocaeli.com.tr>       +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/12/12 23:44:49 by mozay               #+#    #+#            #
#   Updated: 2026/12/13 12:36:49 by mozay              ###   ########.fr      #
#                                                                             #
# ########################################################################### #

"""Constrained decoding: the LLM may only pick tokens that are allowed."""

import json
import re
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

MAX_NUMBER_CHARS = 15
MAX_STRING_TOKENS = 100


def is_number_prefix(text: str, integer: bool) -> bool:
    """Can `text` still become a valid number if we keep adding chars?"""
    pattern = r"-?\d*" if integer else r"-?(\d+\.?\d*)?"
    return re.fullmatch(pattern, text) is not None


def is_number_complete(text: str, integer: bool) -> bool:
    """Is `text` a finished, valid number?"""
    pattern = r"-?\d+" if integer else r"-?\d+(\.\d+)?"
    return re.fullmatch(pattern, text) is not None


def unescape(raw: str) -> str:
    """Read the generated text as the inside of a JSON string.

    The model writes JSON, so a backslash may be doubled. If the
    text is not a valid JSON string we simply keep it as it is.
    """
    try:
        value = json.loads('"' + raw + '"')
    except ValueError:
        return raw
    return str(value)


class Decoder(BaseModel):
    """Holds the model, the vocabulary and the tokens generated so far."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: Any
    texts: list[str]
    text_to_ids: dict[str, list[int]]
    number_ids: list[int]
    number_stop_ids: list[int]
    string_ids: Any
    string_stop_ids: Any
    ids: list[int] = Field(default_factory=list)

    # ---- basic building blocks -------------------------------------

    def add_text(self, text: str) -> None:
        """Append fixed text (not chosen by the LLM) to the context."""
        self.ids += self.model.encode(text)[0].tolist()

    def pick(self, allowed: Any) -> int:
        """Ask the LLM for logits, forbid everything else, take the best."""
        logits = np.array(self.model.get_logits_from_input_ids(self.ids))
        masked = np.full_like(logits, -np.inf)
        masked[allowed] = logits[allowed]
        return int(np.argmax(masked))

    # ---- one generator per kind of value ---------------------------

    def choose(self, options: list[str]) -> str:
        """Generate exactly one of `options`, token by token."""
        options = list(dict.fromkeys(options))
        done = ""
        while True:
            rest = [o[len(done):] for o in options if o.startswith(done)]
            if len(rest) == 1:
                self.add_text(rest[0])
                return done + rest[0]
            allowed: set[int] = set()
            for r in rest:
                for k in range(1, len(r) + 1):
                    allowed.update(self.text_to_ids.get(r[:k], []))
            if not allowed:
                self.add_text(rest[0])
                return done + rest[0]
            token = self.pick(np.array(sorted(allowed)))
            done += self.texts[token]
            self.ids.append(token)

    def generate_number(self, integer: bool) -> float | int:
        """Generate a number: only digit tokens, '.' and '-' are allowed."""
        text = ""
        for _ in range(MAX_NUMBER_CHARS):
            allowed = [i for i in self.number_ids
                       if is_number_prefix(text + self.texts[i], integer)]
            if is_number_complete(text, integer):
                allowed += self.number_stop_ids
            token = self.pick(np.array(allowed))
            if self.texts[token][0] in ",}":
                break
            text += self.texts[token]
            self.ids.append(token)
        text = text.rstrip(".")
        if text in ("", "-"):
            text = "0"
        return int(text) if integer else float(text)

    def generate_string(self) -> str:
        """Generate a string: any token without a quote; a quote ends it."""
        self.add_text('"')
        allowed = np.concatenate([self.string_ids, self.string_stop_ids])
        text = ""
        for _ in range(MAX_STRING_TOKENS):
            token = self.pick(allowed)
            if self.texts[token].startswith('"'):
                break
            text += self.texts[token]
            self.ids.append(token)
        self.add_text('"')
        return unescape(text)

    def generate_value(self, kind: str) -> Any:
        """Generate one parameter value according to its JSON type."""
        if kind == "number":
            return self.generate_number(integer=False)
        if kind == "integer":
            return self.generate_number(integer=True)
        if kind == "boolean":
            return self.choose(["true", "false"]) == "true"
        if kind == "string":
            return self.generate_string()
        raise ValueError(f"Unsupported parameter type: {kind}")


def make_decoder(model: Any, texts: list[str]) -> Decoder:
    """Pre-compute the token tables once, then build the Decoder."""
    text_to_ids: dict[str, list[int]] = {}
    for token_id, text in enumerate(texts):
        if text:
            text_to_ids.setdefault(text, []).append(token_id)
    number_ids = [i for i, t in enumerate(texts)
                  if t and all(c in "0123456789.-" for c in t)]
    number_stop_ids = [i for i, t in enumerate(texts) if t and t[0] in ",}"]
    string_ids = np.array(
        [i for i, t in enumerate(texts)
         if t and '"' not in t and all(c >= " " for c in t)])
    string_stop_ids = np.array(
        [i for i, t in enumerate(texts) if t.startswith('"')])
    return Decoder(model=model, texts=texts, text_to_ids=text_to_ids,
                   number_ids=number_ids, number_stop_ids=number_stop_ids,
                   string_ids=string_ids, string_stop_ids=string_stop_ids)
