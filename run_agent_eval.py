"""Runs golden examples through the agent (or the no-tools baseline) and logs every tool call.

  python run_agent_eval.py --limit 5                      # quick test on 5 dev examples
  python run_agent_eval.py                                # all dev examples, agent with tools
  python run_agent_eval.py --mode baseline                # same SLM, plain prompt, no tools or RAG
  python run_agent_eval.py --types missing followup       # only some types
  python run_agent_eval.py --ids single_001 multi_004

Logs go to results/agent_runs/<run>/<id>.json. The run is resumable: finished examples are skipped
(use --overwrite to redo them). Then:  python eval_agent.py --run <run>
Don't use --split test before week 13.
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

import agent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:4b")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--mode", choices=["agent", "baseline"], default="agent")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--golden", default="golden/golden.jsonl")
    ap.add_argument("--types", nargs="*")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-steps", type=int, default=25)
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--think", choices=["off", "on", "default"], default="off")
    ap.add_argument("--run", help="run name, default <model>-<mode>")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if a.split == "test":
        print("WARNING: the test split is for the final run (week 13). Don't tune on it.")

    golden = [json.loads(l) for l in open(a.golden, encoding="utf-8") if l.strip()]
    golden = [e for e in golden if e["split"] == a.split]
    if a.types:
        golden = [e for e in golden if e["type"] in a.types]
    if a.ids:
        golden = [e for e in golden if e["id"] in a.ids]
    if a.limit:
        golden = golden[:a.limit]

    llm = agent.OllamaLLM(a.model, a.host, a.num_ctx, think=a.think)
    llm.check()
    run = a.run or f"{a.model.replace(':', '-').replace('/', '-')}-{a.mode}"
    out = Path("results/agent_runs") / run
    out.mkdir(parents=True, exist_ok=True)

    async def run_agent(ex):
        async with agent.server_session() as client:
            prev = ex["input"].get("previous_reading")
            if ex["type"] == "followup" and prev:
                await agent.seed_reading(client, prev)
            return await agent.agent_loop(client, llm, ex["input"]["user_message"], a.max_steps)

    for i, ex in enumerate(golden, 1):
        path = out / f"{ex['id']}.json"
        if path.exists() and not a.overwrite:
            print(f"[{i}/{len(golden)}] {ex['id']}: already done, skipping")
            continue
        t0 = time.time()
        try:
            if a.mode == "baseline":
                res = agent.baseline_answer(llm, ex["input"]["user_message"], ex["input"].get("previous_reading"))
            else:
                res = asyncio.run(run_agent(ex))
        except Exception as e:  # keep going, the log records what happened
            res = {"final": "", "trace": [], "steps": 0, "stopped": f"error: {e}"}
        res.update({"id": ex["id"], "type": ex["type"], "split": ex["split"], "model": a.model, "mode": a.mode,
                    "user_message": ex["input"]["user_message"], "seconds": round(time.time() - t0, 1)})
        path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        tools = [c["tool"] for c in res["trace"]]
        print(f"[{i}/{len(golden)}] {ex['id']}: {res['stopped']}, {res['steps']} steps, {res['seconds']}s  {tools}")
    print(f"\nLogs in {out}. Next: python eval_agent.py --run {run}")


if __name__ == "__main__":
    main()