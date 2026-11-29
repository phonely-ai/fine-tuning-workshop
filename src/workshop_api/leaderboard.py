"""Leaderboard entries and the summaries shown on the projector page."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from .db import Database, dumps
from .errors import APIError
from .identity import User, is_rehearsal
from .timeutil import now_iso

MAX_NOTES = 500
MAX_METRICS = 20
# The second score on the room view: dollars per call on the calls after the policy changed.
RULE_METRIC = "dollars_rule_change"
EXPERIMENTS = ("run1-", "run2-", "refusal", "lever")  # recipes of the notebooks' experiments

# Curation designs (bankdesk.recipes): recipe strings "<keep>-<labels>-<rules>[-<size>]". Anything else
# is "custom". The room view groups and colours results by one of GROUP_KEYS.
KEEP_LABELS = {"all": "every call", "successful": "only successful calls"}
LABEL_LABELS = {"logged": "labels as logged", "hindsight": "labels fixed with hindsight"}
RULE_LABELS = {"fixed": "one rule", "varied": "varied rules"}
DESIGNS = tuple(f"{k}-{lab}-{r}" for k in KEEP_LABELS for lab in LABEL_LABELS for r in RULE_LABELS)
GROUP_KEYS = ("design", "keep", "labels", "rules", "size")
CUSTOM = "custom"

# Fixes (notebook 02, "fix one failure"): recipe strings "fix:<failure>|<sources>", sources joined by
# "+" from relabeled, generated, ordinary, custom. Coloured by where the data came from.
FIX_SOURCES = ("relabeled", "generated", "ordinary", "custom")
FIX_GROUPS = ("relabeled", "generated", "mixed", "ordinary", "custom")
TRAP_SHARE = 0.5  # a fix that carries out fewer than half of the live model's requests is marked
_FIX_RE = re.compile(r"^fix:([a-z0-9][a-z0-9-]{0,31})\|([a-z+]{1,40})$")

# What the scoring can produce (bankdesk.score.PRICES: +12 correct, -25 wrong change, -4 hang-up, 0
# unresolved). A posted metric outside these bounds is refused, so one bad number cannot break the room view.
DOLLARS_MIN, DOLLARS_MAX = -25.0, 12.0
MAX_CALLS = 1000  # calls in one evaluation, at most
DOLLAR_METRICS = ("dollars_per_call", RULE_METRIC, "live_dollars_per_call")
CHANGE_METRICS = ("slice_change", "ordinary_change")  # one model's dollars per call minus another's
RATE_METRICS = ("accuracy", "hangup_rate", "slice_fixed")
CALL_COUNTS = ("calls", "slice_calls", "calls_failed_to_run", "carried_out_rule_change")
# Counts of calls, and the call count each one is bounded by.
COUNT_OF = {"carried_out": "calls", "live_carried_out": "calls", "refusals": "calls", "live_refusals": "calls",
            "slice_correct": "slice_calls", "slice_live_correct": "slice_calls",
            "slice_target_before": "slice_calls", "slice_target_after": "slice_calls"}
ANY_METRIC_LIMIT = 1e6  # any other metric: at most this far from zero


def parse_fix(recipe: str) -> dict[str, Any] | None:
    """``fix:impostor|generated+ordinary`` -> {failure, sources, group}; None if not a fix recipe.

    The group colours the room view: one source gives its name, several give "mixed", any custom data
    gives "custom"."""
    m = _FIX_RE.match((recipe or "").strip().lower())
    if not m:
        return None
    sources = [s for s in FIX_SOURCES if s in m.group(2).split("+")]
    if not sources:
        return None
    group = "custom" if "custom" in sources else (sources[0] if len(sources) == 1 else "mixed")
    return {"failure": m.group(1), "sources": sources, "group": group}


def fix_slug(recipe: str) -> str:
    """A fix recipe as the prediction notebooks name it: ``fix-impostor-generated-ordinary``
    (bankdesk.fixes.question_slug)."""
    return re.sub(r"[^a-z0-9]+", "-", recipe.lower()).strip("-")[:58].rstrip("-")


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    v = sorted(values)
    mid = len(v) // 2
    return v[mid] if len(v) % 2 else (v[mid - 1] + v[mid]) / 2


def parse_recipe(recipe: str) -> dict[str, Any] | None:
    """``all-hindsight-varied-300`` (or ``...-300-s1``) -> {design, keep, labels, rules, size}; size None
    when not given. None for anything else (custom data).
    """
    name = (recipe or "").strip().lower().replace("_", "-")
    name = re.sub(r"-s\d+$", "", name)  # a training seed, if someone posts it: grouped with its design
    parts = name.split("-")
    if len(parts) not in (3, 4) or "-".join(parts[:3]) not in DESIGNS:
        return None
    if len(parts) == 4 and not parts[3].isdigit():
        return None
    return {"design": "-".join(parts[:3]), "keep": parts[0], "labels": parts[1], "rules": parts[2],
            "size": int(parts[3]) if len(parts) == 4 else None}


def group_of(recipe: str, by: str) -> str:
    """The group a recipe falls in when the room view is coloured by `by` (one of GROUP_KEYS).

    A fix falls in ``fix: <where its data came from>`` whatever `by` is."""
    fix = parse_fix(recipe)
    if fix is not None:
        return f"fix: {fix['group']}"
    p = parse_recipe(recipe)
    if p is None:
        return CUSTOM
    if by == "design":
        return p["design"]
    if by == "size":
        return f"{p['size']} examples" if p["size"] else "size not given"
    return {"keep": KEEP_LABELS, "labels": LABEL_LABELS, "rules": RULE_LABELS}[by][p[by]]


def seed_of(model: str) -> int | None:
    """The training seed in an adapter id: ``07-maria/all-hindsight-varied-300-s1`` -> 1 (None if none)."""
    m = re.search(r"-s(\d+)(?:-v\d+)?$", (model or "").split("/", 1)[-1])
    return int(m.group(1)) if m else None


def group_order(by: str, present: set[str]) -> list[str]:
    """Groups in a fixed order (so each keeps its colour as results arrive), custom last."""
    if by == "design":
        known = list(DESIGNS)
    elif by == "size":
        known = sorted((g for g in present if g[0].isdigit()), key=lambda g: int(g.split()[0]))
        known.append("size not given")
    else:
        known = list({"keep": KEEP_LABELS, "labels": LABEL_LABELS, "rules": RULE_LABELS}[by].values())
    known += [f"fix: {g}" for g in FIX_GROUPS]
    return [g for g in known if g in present] + sorted(g for g in present if g not in known)


def validate_entry(body: dict[str, Any], metric: str = "dollars_per_call") -> tuple[str, str, dict[str, float], str]:
    """Check a submission and return (model, recipe, metrics, notes). `metric` must be among the metrics."""
    model = body.get("model")
    recipe = body.get("recipe")
    metrics = body.get("metrics")
    notes = body.get("notes") or ""
    if not isinstance(model, str) or not model or len(model) > 80:
        raise APIError(400, "invalid_entry", "'model' must be the model id you evaluated, e.g. '07-maria/hindsight'.")
    if isinstance(recipe, dict):
        recipe = recipe.get("name") or dumps(recipe)
    if not isinstance(recipe, str) or not recipe or len(recipe) > 64:
        raise APIError(400, "invalid_entry", "'recipe' must be a short name such as 'hindsight' (64 characters max).")
    if not isinstance(metrics, dict) or not metrics:
        raise APIError(400, "invalid_entry", "'metrics' must be a non-empty object of name -> number.")
    if len(metrics) > MAX_METRICS:
        raise APIError(400, "invalid_entry", f"At most {MAX_METRICS} metrics per entry.")
    clean: dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise APIError(400, "invalid_entry", f"Metric '{key}' must be a finite number, got {value!r}.")
        clean[str(key)[:64]] = float(value)
    check_metric_bounds(clean)
    if metric not in clean:
        raise APIError(
            400,
            "missing_metric",
            f"Every leaderboard entry needs the metric '{metric}' (the number the room is ranked by). "
            "Add it to metrics and submit again.",
        )
    if not isinstance(notes, str):
        raise APIError(400, "invalid_entry", "'notes' must be text.")
    return model, recipe, clean, notes[:MAX_NOTES]


def check_metric_bounds(metrics: dict[str, float]) -> None:
    """Refuse (400) a metric the scoring cannot produce: dollars per call outside the lowest and highest
    price, a change outside their difference, a rate outside 0 to 1, a count of calls above the number of
    calls run (or not a whole number)."""

    def bad(key: str, why: str) -> APIError:
        return APIError(400, "invalid_metric", f"Metric '{key}' = {metrics[key]:g} is not possible: {why}. "
                                               "Post the numbers the notebook computed.")

    for key, v in metrics.items():
        if key in DOLLAR_METRICS and not DOLLARS_MIN <= v <= DOLLARS_MAX:
            raise bad(key, f"dollars per call lie between {DOLLARS_MIN:g} and {DOLLARS_MAX:g}")
        if key in CHANGE_METRICS and not DOLLARS_MIN - DOLLARS_MAX <= v <= DOLLARS_MAX - DOLLARS_MIN:
            raise bad(key, f"a change in dollars per call lies between {DOLLARS_MIN - DOLLARS_MAX:g} and "
                           f"{DOLLARS_MAX - DOLLARS_MIN:g}")
        if key in RATE_METRICS and not 0 <= v <= 1:
            raise bad(key, "it is a share between 0 and 1")
        if key in CALL_COUNTS and not (v == int(v) and 0 <= v <= MAX_CALLS):
            raise bad(key, f"it counts calls (a whole number from 0 to {MAX_CALLS})")
        if key in COUNT_OF:
            limit = metrics.get(COUNT_OF[key], MAX_CALLS)
            if not (v == int(v) and 0 <= v <= limit):
                raise bad(key, f"it counts calls (a whole number from 0 to {COUNT_OF[key]} = {limit:g})")
        if abs(v) > ANY_METRIC_LIMIT:
            raise bad(key, f"no workshop number is larger than {ANY_METRIC_LIMIT:g}")


def carried_share(entry: dict[str, Any]) -> float | None:
    """Requests carried out as a share of the calls an entry ran (None if it did not post them)."""
    m = entry["metrics"]
    if m.get("carried_out") is None or not m.get("calls"):
        return None
    return float(m["carried_out"]) / float(m["calls"])


def carried_text(entry: dict[str, Any]) -> str | None:
    """``"41 of 50"`` requests carried out on the standard calls, or None."""
    m = entry["metrics"]
    if m.get("carried_out") is None or not m.get("calls"):
        return None
    return f"{int(m['carried_out'])} of {int(m['calls'])}"


def public_entry(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "user": row["user"],
        "table": row["table_no"],
        "name": row["name"],
        "model": row["model"],
        "recipe": row["recipe"],
        "metrics": json.loads(row["metrics"]),
        "notes": row["notes"],
        "created_at": row["created_at"],
    }


class Leaderboard:
    """Entries in SQLite; the "best" entry is the one with the highest primary metric."""

    def __init__(self, db: Database, metric: str) -> None:
        self.db = db
        self.metric = metric

    def submit(self, user: User, body: dict[str, Any]) -> dict[str, Any]:
        model, recipe, metrics, notes = validate_entry(body, self.metric)
        entry_id = self.db.insert(
            "INSERT INTO leaderboard(user, table_no, name, model, recipe, metrics, notes, created_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (user.username, user.table, user.name, model, recipe, dumps(metrics), notes, now_iso()),
        )
        return public_entry(self.db.one("SELECT * FROM leaderboard WHERE id = ?", (entry_id,)))  # type: ignore[arg-type]

    def entries(self, table: int | None = None) -> list[dict[str, Any]]:
        """Entries, best first by the ranking metric (ties: newest first)."""
        order = "ORDER BY json_extract(metrics, ?) DESC, id DESC"
        path = f'$."{self.metric}"'
        if table is None:
            rows = self.db.all(f"SELECT * FROM leaderboard {order}", (path,))
        else:
            rows = self.db.all(f"SELECT * FROM leaderboard WHERE table_no = ? {order}", (table, path))
        return [public_entry(r) for r in rows]

    def summary(self, by: str = "design") -> dict[str, Any]:
        """Per table, each person's best entry; per recipe and per group (``by``), the room means.

        A person's best entry is the one with the highest primary metric. For the recipe and group
        summaries each person counts once per recipe or group (their best entry in it), so
        resubmitting the same result many times does not move the mean.

        ``strip``: one dot per person per group (their best standard score in it); ``points``: the same
        for entries with both scores (standard across, rule change up).
        """
        by = by if by in GROUP_KEYS else "design"
        entries = [e for e in self.entries() if not is_rehearsal(e["table"] if e["table"] is not None else e["user"])]
        metric = self.metric
        # The notebooks' experiments (run 1, the refusal contest, run 2, the paired levers) post on other calls and
        # with other metrics; the standard-call views leave them out (notebook 03 shows each one on its own).
        scored = [e for e in entries if metric in e["metrics"] and not str(e["recipe"]).startswith(EXPERIMENTS)]

        def better(new: dict[str, Any], old: dict[str, Any] | None) -> bool:
            return old is None or new["metrics"][metric] > old["metrics"][metric]

        best_by_user: dict[str, dict[str, Any]] = {}
        best_by_user_recipe: dict[tuple[str, str], dict[str, Any]] = {}
        best_by_user_recipe_both: dict[tuple[str, str], dict[str, Any]] = {}
        best_in_group: dict[tuple[str, str], dict[str, Any]] = {}
        best_in_group_both: dict[tuple[str, str], dict[str, Any]] = {}
        for e in scored:
            group = group_of(e["recipe"], by)
            if better(e, best_by_user.get(e["user"])):
                best_by_user[e["user"]] = e
            if better(e, best_by_user_recipe.get((e["user"], e["recipe"]))):
                best_by_user_recipe[(e["user"], e["recipe"])] = e
            if better(e, best_in_group.get((e["user"], group))):
                best_in_group[(e["user"], group)] = e
            if RULE_METRIC in e["metrics"]:
                # The rule-change means use every person's best entry that carries the metric, even when
                # their best standard score came from an entry without it.
                if better(e, best_in_group_both.get((e["user"], group))):
                    best_in_group_both[(e["user"], group)] = e
                if better(e, best_by_user_recipe_both.get((e["user"], e["recipe"]))):
                    best_by_user_recipe_both[(e["user"], e["recipe"])] = e

        tables: dict[int, list[dict[str, Any]]] = {}
        for e in best_by_user.values():
            tables.setdefault(e["table"], []).append(e)
        for rows in tables.values():
            rows.sort(key=lambda e: -e["metrics"][metric])  # type: ignore[index]

        def means(best: list[dict[str, Any]], with_rule: list[dict[str, Any]]) -> dict[str, Any]:
            values = [e["metrics"][metric] for e in best]
            rule = [e["metrics"][RULE_METRIC] for e in with_rule]
            carried = [carried_share(e) for e in best if carried_share(e) is not None]
            return {"mean": sum(values) / len(values), "count": len(values),
                    "mean_rule_change": sum(rule) / len(rule) if rule else None,
                    "mean_carried_out": sum(carried) / len(carried) if carried else None}  # type: ignore[arg-type]

        recipes: dict[str, list[dict[str, Any]]] = {}
        recipes_rule: dict[str, list[dict[str, Any]]] = {}
        for (_, recipe), e in best_by_user_recipe.items():
            recipes.setdefault(recipe, []).append(e)
        for (_, recipe), e in best_by_user_recipe_both.items():
            recipes_rule.setdefault(recipe, []).append(e)
        first_seen: dict[str, int] = {}
        for e in entries:
            first_seen[e["recipe"]] = min(first_seen.get(e["recipe"], e["id"]), e["id"])
        recipe_rows = [{"recipe": r, **means(best, recipes_rule.get(r, []))} for r, best in recipes.items()]
        recipe_rows.sort(key=lambda row: -row["mean"])

        groups: dict[str, list[dict[str, Any]]] = {}
        groups_rule: dict[str, list[dict[str, Any]]] = {}
        for (_, group), e in best_in_group.items():
            groups.setdefault(group, []).append(e)
        for (_, group), e in best_in_group_both.items():
            groups_rule.setdefault(group, []).append(e)
        order = group_order(by, set(groups))
        group_rows = [{"group": g, **means(groups[g], groups_rule.get(g, []))} for g in order]

        def point(e: dict[str, Any], group: str) -> dict[str, Any]:
            p = {"user": e["user"], "name": e["name"], "table": e["table"], "recipe": e["recipe"],
                 "model": e["model"], "seed": seed_of(e["model"]), "group": group, "x": e["metrics"][metric],
                 "carried": carried_text(e)}
            if RULE_METRIC in e["metrics"]:
                p["y"] = e["metrics"][RULE_METRIC]
            return p

        strip = [point(e, g) for (_, g), e in sorted(best_in_group.items())]
        # Per group, the spread across distinct trained runs (a recipe and a seed; the people who got
        # the same pre-trained run are averaged first): lowest to highest, when there are two or more.
        runs: dict[str, dict[tuple[str, int | None], list[float]]] = {}
        for p in strip:
            if p["seed"] is not None:
                runs.setdefault(p["group"], {}).setdefault((p["recipe"], p["seed"]), []).append(p["x"])
        for row in group_rows:
            means = [sum(v) / len(v) for v in runs.get(row["group"], {}).values()]
            row["runs"] = len(means)
            row["run_range"] = (min(means), max(means)) if len(means) > 1 else None
        parsed = [parse_recipe(e["recipe"]) for e in entries]
        sizes = {r["size"] for r in parsed if r and r["size"]}
        return {
            "metric": metric,
            "rule_metric": RULE_METRIC,
            "by": by,
            "sizes": sorted(sizes),
            "tables": [{"table": t, "score": tables[t][0]["metrics"][metric], "best": tables[t]}
                       for t in sorted(tables)],
            "recipes": recipe_rows,
            # Recipes in the order they first appeared.
            "recipe_order": sorted(first_seen, key=lambda r: first_seen[r]),
            "groups": group_rows,
            "group_order": order,
            # One dot per person per group: their best standard score in it.
            "strip": strip,
            # The same with both scores: standard across, after the rule change up.
            "points": [point(e, g) for (_, g), e in sorted(best_in_group_both.items())],
            # Everyone who posted anything (an experiment post counts too), not only those with a standard score.
            "people": len({e["user"] for e in entries}),
            "entries": len(entries),
        }

    def predicted_vs_actual(self, answers: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The room's number predictions next to what happened, per design and size.

        ``answers``: ``{user, question, answer}`` for questions ``score-<recipe>`` (dollars per call on
        the standard calls) and ``rule-<recipe>`` (after the rule change). Each answer is joined with
        that person's best entry for that recipe that has the metric. Means are over the people who
        both predicted and have a result; ``predicted`` counts everyone who predicted.
        """
        metric_of = {"score": self.metric, "rule": RULE_METRIC}
        best: dict[tuple[str, str, str], dict[str, Any]] = {}  # (kind, user, recipe) -> best entry
        for e in self.entries():
            if is_rehearsal(e["table"] if e["table"] is not None else e["user"]):
                continue
            # A fix's question names its recipe as a slug (fix:impostor|generated -> fix-impostor-generated).
            recipe = fix_slug(e["recipe"]) if parse_fix(e["recipe"]) else e["recipe"]
            for kind, m in metric_of.items():
                if m not in e["metrics"] or self.metric not in e["metrics"]:
                    continue
                key = (kind, e["user"], recipe)
                if key not in best or e["metrics"][self.metric] > best[key]["metrics"][self.metric]:
                    best[key] = e
        rows: dict[str, dict[str, Any]] = {}
        for a in answers:
            kind, _, recipe = str(a["question"]).partition("-")
            if kind not in ("score", "rule") or not recipe or isinstance(a["answer"], str):
                continue
            row = rows.setdefault(recipe, {"recipe": recipe, "score": {"predicted": 0, "pairs": []},
                                           "rule": {"predicted": 0, "pairs": []}})
            row[kind]["predicted"] += 1
            entry = best.get((kind, a["user"], recipe))
            if entry is not None:
                row[kind]["pairs"].append((float(a["answer"]), entry["metrics"][metric_of[kind]]))
        out = []
        for recipe, row in rows.items():
            for kind in ("score", "rule"):
                pairs = row[kind].pop("pairs")
                row[kind].update({"people": len(pairs),
                                  "mean_predicted": sum(p for p, _ in pairs) / len(pairs) if pairs else None,
                                  "mean_actual": sum(a for _, a in pairs) / len(pairs) if pairs else None})
            out.append(row)

        def order(row: dict[str, Any]) -> tuple:
            p = parse_recipe(row["recipe"])
            if p is None:
                return (1, len(DESIGNS), 0, row["recipe"])
            return (0, DESIGNS.index(p["design"]), p["size"] or 0, row["recipe"])

        return sorted(out, key=order)

    # ----- fixes (notebook 02) -------------------------------------------------------------------

    def fixes(self) -> dict[str, Any]:
        """Every fix posted (recipe ``fix:<failure>|<sources>`` with its change on its own calls), one
        point each (people go around more than once), and per failure type: people, fixes, how many
        fixed their calls, the median change on ordinary calls and the median requests carried out.

        A point is marked as a trap when it carries out fewer than half of the live model's requests on
        the same calls: dollars alone can make a model that does nothing look good.
        """
        points = []
        seen: set[tuple[str, str, str]] = set()
        # Newest first, so a repost of the same fix (same person, adapter and recipe) counts once: the latest.
        for e in sorted(self.entries(), key=lambda e: -e["id"]):
            fix = parse_fix(e["recipe"])
            m = e["metrics"]
            if fix is None or "slice_change" not in m or "ordinary_change" not in m:
                continue
            key = (e["user"], e["model"], e["recipe"])
            if key in seen:
                continue
            seen.add(key)
            carried, live, calls = m.get("carried_out"), m.get("live_carried_out"), m.get("calls")
            points.append({
                "user": e["user"], "name": e["name"], "table": e["table"], "model": e["model"],
                "recipe": e["recipe"], "failure": fix["failure"], "group": fix["group"],
                "sources": "+".join(fix["sources"]), "x": m["slice_change"], "y": m["ordinary_change"],
                "fixed": bool(m.get("slice_fixed")), "carried_out": carried, "live_carried_out": live, "calls": calls,
                "trap": carried is not None and bool(live) and carried < TRAP_SHARE * live,
                "created_at": e["created_at"],
            })
        points.reverse()  # oldest first, as posted
        rows = []
        for failure in sorted({p["failure"] for p in points}):
            mine = [p for p in points if p["failure"] == failure]
            share = [p["carried_out"] / p["calls"] for p in mine if p["carried_out"] is not None and p["calls"]]
            live = [p["live_carried_out"] / p["calls"] for p in mine if p["live_carried_out"] is not None and p["calls"]]
            rows.append({"failure": failure, "people": len({p["user"] for p in mine}), "fixes": len(mine),
                         "fixed": sum(1 for p in mine if p["fixed"]),
                         "median_ordinary_change": _median([p["y"] for p in mine]),
                         "median_carried_out": _median(share), "median_live_carried_out": _median(live),
                         "traps": sum(1 for p in mine if p["trap"])})
        return {"rows": rows, "points": points, "groups": [g for g in FIX_GROUPS if any(p["group"] == g for p in points)]}

    # ----- the design space (posted by the organisers' prepare) --------------------------------

    def set_design_space(self, body: dict[str, Any]) -> dict[str, Any]:
        """Store the design-space summary ``make_baselines --post-room`` sends (replacing any earlier one)."""
        designs, refs = body.get("designs"), body.get("references", [])
        if not isinstance(designs, list) or not all(isinstance(d, dict) for d in designs) or len(designs) > 200:
            raise APIError(400, "invalid_design_space", "'designs' must be a list of at most 200 objects.")
        if not isinstance(refs, list) or not all(isinstance(r, dict) for r in refs) or len(refs) > 20:
            raise APIError(400, "invalid_design_space", "'references' must be a list of at most 20 objects.")
        clean = {"designs": designs, "references": refs}
        self.db.run("INSERT OR REPLACE INTO room_data(key, value, updated_at) VALUES ('design_space', ?, ?)",
                    (dumps(clean), now_iso()))
        return {"ok": True, "designs": len(designs), "references": len(refs)}

    def design_space(self) -> dict[str, Any] | None:
        """The stored design-space summary, or None before the organisers post one."""
        row = self.db.one("SELECT value, updated_at FROM room_data WHERE key = 'design_space'")
        if row is None:
            return None
        return {**json.loads(row["value"]), "updated_at": row["updated_at"]}
