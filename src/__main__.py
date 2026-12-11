#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   __main__.py                                          :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mozay <mozay@student.42kocaeli.com.tr>       +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/12/05 14:55:22 by mozay               #+#    #+#            #
#   Updated: 2026/12/05 14:55:39 by mozay              ###   ########.fr      #
#                                                                             #
# ########################################################################### #

"""Entry point for the call me maybe project."""

from llm_sdk import Small_LLM_Model


def main() -> None:
    model = Small_LLM_Model()

    prompt = "The capital of France is"
    ids: list[int] = model.encode(prompt)[0].tolist()
    print(ids)


if __name__ == "__main__":
    main()
