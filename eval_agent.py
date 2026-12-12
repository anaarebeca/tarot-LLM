"""Agent-decisions check: compares the logged tool calls with the reference trajectory in golden.jsonl.

  python eval_agent.py --run qwen3-4b-agent
  python eval_agent.py --run qwen3-4b-baseline        # baseline: only the card usage check applies

Per example: required tools called, unnecessary tools called, dependency order respected, steps used, recovery after
tool errors, repeated identical calls. Plus a cheap code check that the reading mentions every card with the right
orientation and position (no LLM judge needed). Writes results/agent_eval_<run>.csv (per example)
and results/agent_summary_<run>.csv (per type).
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

ERROR_MARKERS = ("Tool error", "Reading was not validated", "Reading is NOT valid", "Unknown ", "Invalid ",
                 "No saved reading", "Nothing to store", "No chunk found", "No combination text")


def looks_error(result):
    return any(result.startswith(m) or m in result[:80] for m in ERROR_MARKERS)


def trajectory(ex, log):
    exp = ex["expected"]
    tools = [c["tool"] for c in log["trace"]]
    called = set(tools)
    required, unnecessary = exp["required_tools"], set(exp["unnecessary_tools"])
    if exp["required_tools"] == ["list_spreads"]:  # no spread named: looking at the spread afterwards is fine
        unnecessary.discard("get_spread")
    deps_violated = []
    for a, b in exp["dependencies"]:
        if b in called and not (a in tools and tools.index(a) < tools.index(b)):
            deps_violated.append(f"{a} before {b}")
    keys = [(c["tool"], json.dumps(c["arguments"], sort_keys=True)) for c in log["trace"]]
    errors = [c for c in log["trace"] if looks_error(c["result"])]
    failing = [(c["tool"], json.dumps(c["arguments"], sort_keys=True)) for c in errors]
    repeated_failure = len(failing) != len(set(failing))
    return {
        "required_frac": len(called & set(required)) / len(required) if required else 1.0,
        "unnecessary": sorted(called & unnecessary),
        "deps_ok": not deps_violated,
        "deps_violated": "; ".join(deps_violated),
        "steps": log["steps"],
        "hit_max_steps": log["stopped"] == "max_steps",
        "repeated_calls": len(keys) != len(set(keys)),
        "had_error": bool(errors),
        "recovered": bool(errors) and log["stopped"] == "answer" and not repeated_failure,
        "asked_user": "?" in log.get("final", ""),
    }


def position_label(spread_id, pos):
    """Old golden files used position numbers; map them to the position name of the spread."""
    if pos.isdigit() and spread_id and Path(f"data/spreads/{spread_id}.json").exists():
        spread = json.load(open(f"data/spreads/{spread_id}.json", encoding="utf-8"))
        for p in spread["positions"]:
            if str(p["position"]) == pos:
                return str(p.get("name", pos)).lower()
    return pos.lower()


def card_usage(ex, final):
    """Share of the example's cards mentioned with the right orientation and position (None if not applicable)."""
    keys = list(ex["card_points"])
    if not keys:
        return None
    text = (final or "").lower()
    ok = 0
    for key in keys:
        card, orient, pos = key.split("|")
        name = card.lower()
        spots = [m.span() for m in re.finditer(re.escape(name), text)]
        if not spots:
            continue
        windows = [text[max(0, s - 40): e + 60] for s, e in spots]
        if orient == "reversed":
            orient_ok = any("reversed" in w for w in windows)
        else:
            orient_ok = any("upright" in w for w in windows) or not any("reversed" in w for w in windows)
        label = position_label(ex["expected"].get("spread"), pos)
        pos_ok = label in text or (pos.isdigit() and f"position {pos}" in text)
        ok += orient_ok and pos_ok
    return ok / len(keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--golden", default="golden/golden.jsonl")
    a = ap.parse_args()

    golden = {}
    for line in open(a.golden, encoding="utf-8"):
        if line.strip():
            e = json.loads(line)
            golden[e["id"]] = e
    logs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((Path("results/agent_runs") / a.run).glob("*.json"))]
    if not logs:
        raise SystemExit(f"No logs in results/agent_runs/{a.run}")
    baseline = logs[0].get("mode") == "baseline"

    rows = []
    for log in logs:
        ex = golden[log["id"]]
        row = {"id": log["id"], "type": ex["type"], "stopped": log["stopped"],
               "card_usage": card_usage(ex, log["final"]),
               "tools_called": " ".join(c["tool"] for c in log["trace"])}
        if not baseline:
            row.update(trajectory(ex, log))
        rows.append(row)

    Path("results").mkdir(exist_ok=True)
    fields = list(rows[0].keys()) if baseline else \
        ["id", "type", "stopped", "required_frac", "unnecessary", "deps_ok", "deps_violated", "steps", "hit_max_steps",
         "repeated_calls", "had_error", "recovered", "asked_user", "card_usage", "tools_called"]
    with open(f"results/agent_eval_{a.run}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    def pct(xs):
        return round(100 * sum(xs) / len(xs)) if xs else "-"

    def avg(xs):
        xs = [x for x in xs if x is not None]
        return round(sum(xs) / len(xs), 2) if xs else "-"

    groups = defaultdict(list)
    for r in rows:
        groups[r["type"]].append(r)
        groups["ALL"].append(r)
    summary = []
    for t, rs in groups.items():
        s = {"type": t, "n": len(rs), "card_usage": avg([r["card_usage"] for r in rs])}
        if not baseline:
            errs = [r for r in rs if r["had_error"]]
            s.update({
                "all_required_%": pct([r["required_frac"] == 1 for r in rs]),
                "avg_required": avg([r["required_frac"] for r in rs]),
                "avg_unnecessary": avg([len(r["unnecessary"]) for r in rs]),
                "deps_ok_%": pct([r["deps_ok"] for r in rs]),
                "perfect_%": pct([r["required_frac"] == 1 and not r["unnecessary"] and r["deps_ok"] for r in rs]),
                "avg_steps": avg([r["steps"] for r in rs]),
                "max_steps_hit": sum(r["hit_max_steps"] for r in rs),
                "repeated_calls": sum(r["repeated_calls"] for r in rs),
                "recovered": f"{sum(r['recovered'] for r in errs)}/{len(errs)}",
            })
        summary.append(s)
    order = {t: i for i, t in enumerate(["single", "reversed", "position", "multi", "personalized", "followup", "missing", "ALL"])}
    summary.sort(key=lambda s: order.get(s["type"], 99))
    cols = list(summary[0].keys())
    print("  ".join(f"{c:>14}" for c in cols))
    for s in summary:
        print("  ".join(f"{str(s[c]):>14}" for c in cols))
    with open(f"results/agent_summary_{a.run}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(summary)

    if not baseline:
        bad = [r for r in rows if r["required_frac"] < 1 or r["unnecessary"] or not r["deps_ok"]]
        print(f"\n{len(bad)} of {len(rows)} examples deviate from the reference trajectory. First few:")
        for r in bad[:8]:
            print(f"  {r['id']}: required {r['required_frac']:.2f}, unnecessary {r['unnecessary']}, "
                  f"deps {r['deps_violated'] or 'ok'}, called: {r['tools_called']}")
    print(f"\nSaved results/agent_eval_{a.run}.csv and results/agent_summary_{a.run}.csv")


if __name__ == "__main__":
    main()