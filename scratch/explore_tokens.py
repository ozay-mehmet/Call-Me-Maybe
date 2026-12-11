#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   explore_tokens.py                                    :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mozay <mozay@student.42kocaeli.com.tr>       +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/12/10 14:08:54 by mozay               #+#    #+#            #
#   Updated: 2026/12/10 14:28:26 by mozay              ###   ########.fr      #
#                                                                             #
# ########################################################################### #

"""Scratch: see how texts are split into tokens."""
from llm_sdk import Small_LLM_Model


def main() -> None:
    """Print the token split of a few sample texts."""
    model = Small_LLM_Model()
    for text in (" hello", "hello", "fn_add_numbers"):
        ids: list[int] = model.encode(text)[0].tolist()
        pieces = [model.decode([i]) for i in ids]
        print(repr(text), "->", ids, pieces)


if __name__ == "__main__":
    main()
