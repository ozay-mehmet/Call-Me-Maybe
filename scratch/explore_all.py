#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   explore_all.py                                       :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mozay <mozay@student.42kocaeli.com.tr>       +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/12/10 14:35:09 by mozay               #+#    #+#            #
#   Updated: 2026/12/10 14:35:13 by mozay              ###   ########.fr      #
#                                                                             #
# ########################################################################### #

"""Scratch: time decoding every token id."""
import time

from llm_sdk import Small_LLM_Model


def main() -> None:
    """Measure how long decoding the whole vocabulary takes."""
    model = Small_LLM_Model()
    t = time.time()
    texts = [model.decode([i]) for i in range(151643)]
    print(f"decoded {len(texts)} tokens in {time.time() - t:.1f}s")
    print(repr(texts[10000]), repr(texts[0]))


if __name__ == "__main__":
    main()
