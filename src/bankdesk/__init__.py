"""bankdesk: the workshop task.

A phone support line for a fictional bank. A scripted caller with speech-recognition noise talks
to an agent (a model reached through ``workshop.chat``); tools change a simulated account database;
code scores the call in dollars against the hidden truth. Recipes turn logged calls into training
sets.

Modules: ``scenarios`` (cards and test sets), ``sim`` (run calls), ``score`` (dollars, accuracy,
failures), ``recipes`` (training sets), ``data`` (load logs), ``policy`` (rules, prompts, tools),
``mock_policy`` (scripted agents for dev mode), ``nb`` (notebook helpers).
"""

from .policy import RULE_CHANGE, STANDARD, Policy

__all__ = ["RULE_CHANGE", "STANDARD", "Policy"]
