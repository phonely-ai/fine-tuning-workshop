"""Training recipe defaults and caps (SPEC.md, "Recipe defaults and caps").

A recipe may also name ``init_adapter``: an adapter id (``shared/live``, ``07-maria/fix-impostor``) to
continue training from instead of starting a new adapter. Its format is checked here; whether it exists
and whether the person may use it is checked by the job service, which also puts the starting
adapter's own LoRA rank and alpha into the recipe (training keeps them).
"""

from __future__ import annotations

import math
from typing import Any

from .errors import APIError
from .identity import adapter_owner

# name: (default, minimum, maximum, type)
_INT_FIELDS: dict[str, tuple[int, int, int]] = {
    "lora_rank": (16, 4, 64),
    "epochs": (1, 1, 3),
    "max_steps": (0, 0, 400),
    "max_seq_len": (2048, 64, 4096),
    "batch_size": (8, 1, 32),
    "seed": (0, 0, 2**31 - 1),
}
_LR_DEFAULT, _LR_MIN, _LR_MAX = 2e-4, 1e-6, 1e-3
_ALPHA_MIN, _ALPHA_MAX = 1, 256

RECIPE_FIELDS = (
    "lora_rank",
    "lora_alpha",
    "learning_rate",
    "epochs",
    "max_steps",
    "max_seq_len",
    "batch_size",
    "seed",
)
INIT_ADAPTER = "init_adapter"  # optional: continue training this adapter (kept out of the recipe when unset)


def _bad(message: str) -> APIError:
    return APIError(400, "invalid_recipe", message)


def _as_int(field: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not float(value).is_integer():
        raise _bad(f"Recipe field '{field}' must be a whole number, got {value!r}.")
    return int(value)


def normalize_recipe(recipe: dict[str, Any] | None) -> dict[str, Any]:
    """Fill in defaults and check every field is within its allowed range.

    Returns a complete recipe with every field in RECIPE_FIELDS, plus ``init_adapter`` only when it is
    given (so a recipe without it normalizes, and hashes, exactly as before). Raises a 400 APIError with
    a plain-English message naming the field and the allowed range otherwise.
    """
    recipe = dict(recipe or {})
    unknown = sorted(set(recipe) - set(RECIPE_FIELDS) - {INIT_ADAPTER})
    if unknown:
        allowed = ", ".join((*RECIPE_FIELDS, INIT_ADAPTER))
        raise _bad(f"Unknown recipe field(s): {', '.join(unknown)}. Allowed: {allowed}.")

    out: dict[str, Any] = {}
    for field, (default, lo, hi) in _INT_FIELDS.items():
        value = recipe.get(field)
        value = default if value is None else _as_int(field, value)
        if not lo <= value <= hi:
            raise _bad(f"Recipe field '{field}' must be between {lo} and {hi}, got {value}.")
        out[field] = value

    alpha = recipe.get("lora_alpha")
    alpha = 2 * out["lora_rank"] if alpha is None else _as_int("lora_alpha", alpha)
    if not _ALPHA_MIN <= alpha <= _ALPHA_MAX:
        raise _bad(f"Recipe field 'lora_alpha' must be between {_ALPHA_MIN} and {_ALPHA_MAX}, got {alpha}.")
    out["lora_alpha"] = alpha

    lr = recipe.get("learning_rate")
    if lr is None:
        lr = _LR_DEFAULT
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr):
        raise _bad(f"Recipe field 'learning_rate' must be a number, got {lr!r}.")
    if not _LR_MIN <= float(lr) <= _LR_MAX:
        raise _bad(f"Recipe field 'learning_rate' must be between {_LR_MIN:g} and {_LR_MAX:g}, got {lr:g}.")
    out["learning_rate"] = float(lr)
    normalized = {k: out[k] for k in RECIPE_FIELDS}
    init = recipe.get(INIT_ADAPTER)
    if init is not None and init != "":
        if not isinstance(init, str) or adapter_owner(init) is None:
            raise _bad(f"Recipe field '{INIT_ADAPTER}' must be an adapter id such as 'shared/live' or "
                       f"'07-maria/fix-impostor', got {init!r}.")
        normalized[INIT_ADAPTER] = init
    return normalized
