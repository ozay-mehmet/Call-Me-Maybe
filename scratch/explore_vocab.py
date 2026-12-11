#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   explore_vocab.py                                     :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mozay <mozay@student.42kocaeli.com.tr>       +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/12/09 00:58:03 by mozay               #+#    #+#            #
#   Updated: 2026/12/09 01:29:23 by mozay              ###   ########.fr      #
#                                                                             #
# ########################################################################### #

"""Scratch: explore vocab.json (not part of the submission)."""
import json
import sys


def main(path: str) -> None:
    """Print basic facts about the vocabulary file."""
    with open(path, encoding="utf-8") as f:
        vocab: list[dict[str, str]] = json.load(f)

    print("entries:", ((vocab[0].values())))
    print("max id :", max(vocab[0].values()))

    id_to_tok = {i: t for t, i in vocab[0].items()}
    for tid in (0, 1, 2, 100, 1000, 10000):
        print(tid, repr(id_to_tok.get(tid)))

    with_g = [t for t in vocab[0] if t.startswith("\u0120")][:5]
    print("tokens starting with Ġ:", with_g)
    for sym in ('"', "{", "}", ":", ","):
        print(repr(sym), "->", vocab[0].get(sym))


if __name__ == "__main__":
    main(sys.argv[1])
