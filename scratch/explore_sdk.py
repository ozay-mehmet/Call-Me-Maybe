#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   explore_sdk.py                                       :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mozay <mozay@student.42kocaeli.com.tr>       +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/12/10 14:09:01 by mozay               #+#    #+#            #
#   Updated: 2026/12/10 14:09:02 by mozay              ###   ########.fr      #
#                                                                             #
# ########################################################################### #


"""Scratch experiment: explore the llm_sdk (not part of the submission)."""
import time

import numpy as np
from llm_sdk import Small_LLM_Model


def main() -> None:
    """Load the model and run a tiny greedy generation."""
    t0 = time.time()
    model = Small_LLM_Model()
    print(f"Model loaded in {time.time() - t0:.1f}s")

    prompt = "The capital of France is"
    ids: list[int] = model.encode(prompt)[0].tolist()
    print("input ids :", ids)
    print("num tokens:", len(ids))

    logits = np.array(model.get_logits_from_input_ids(ids))
    print("logits shape:", logits.shape)

    top5 = np.argsort(logits)[::-1][:5]
    for tid in top5:
        print(f"  id={int(tid):>6}  logit={logits[tid]:8.2f}  "
              f"text={model.decode([int(tid)])!r}")

    for step in range(8):
        t = time.time()
        logits = np.array(model.get_logits_from_input_ids(ids))
        next_id = int(np.argmax(logits))
        ids.append(next_id)
        print(f"step {step}: id={next_id} "
              f"{model.decode([next_id])!r}  ({time.time() - t:.2f}s)")

    print("full text:", model.decode(ids))


if __name__ == "__main__":
    main()
