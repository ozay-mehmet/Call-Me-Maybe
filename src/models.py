#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   models.py                                            :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: mozay <mozay@student.42kocaeli.com.tr>       +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/12/12 23:25:33 by mozay               #+#    #+#            #
#   Updated: 2026/12/12 23:27:40 by mozay              ###   ########.fr      #
#                                                                             #
# ########################################################################### #

"""Pydantic models used by the project."""

from typing import Any
from pydantic import BaseModel


class ParamSpec(BaseModel):
    """Type of one parameter (or of a return value)."""
    type: str


class FunctionDef(BaseModel):
    """One entry of functions_definition.json."""
    name: str
    description: str
    parameters: dict[str, ParamSpec]
    returns: ParamSpec | None = None


class PromptItem(BaseModel):
    """One entry of function_calling_tests.json."""
    prompt: str


class FunctionCall(BaseModel):
    """One entry of the output file."""
    prompt: str
    name: str
    parameters: dict[str, Any]
