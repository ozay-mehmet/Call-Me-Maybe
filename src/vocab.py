#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   vocab.py                                             :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mozay <mozay@student.42kocaeli.com.tr>       +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/12/12 23:42:01 by mozay               #+#    #+#            #
#   Updated: 2026/12/12 23:42:04 by mozay              ###   ########.fr      #
#                                                                             #
# ########################################################################### #

"""Turn vocab.json into a list: token id -> real text."""

import json


def byte_decoder() -> dict[str, int]:
    """Inverse of the GPT-2 byte->unicode table used by BPE vocabularies.

    In vocab.json a space is written 'Ġ' and other odd bytes are written
    as strange unicode characters. This table maps them back to bytes.
    """
    kept = (list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1)))
    chars = kept[:]
    extra = 0
    for byte in range(256):
        if byte not in kept:
            kept.append(byte)
            chars.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(kept, chars)}


def load_token_texts(vocab_path: str) -> list[str]:
    """Return texts where texts[token_id] is the string of that token.

    Tokens that are not valid text on their own (half of a UTF-8
    character) get an empty string and are never used.
    """
    with open(vocab_path, encoding="utf-8") as f:
        vocab: dict[str, int] = json.load(f)
    decoder = byte_decoder()
    texts = [""] * (max(vocab.values()) + 1)
    for token, token_id in vocab.items():
        try:
            raw = bytes(decoder[ch] for ch in token)
            texts[token_id] = raw.decode("utf-8")
        except (KeyError, UnicodeDecodeError):
            texts[token_id] = ""
    return texts
