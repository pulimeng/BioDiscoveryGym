"""Run one judge over one item set. Generic over jobs and backends.

Per item: render -> backend.complete -> parse JSON -> validate against the job schema -> job.check
(e.g. verbatim quotes). On failure ONE corrective retry with the errors named; a second failure is
INVALID and never counted as an answer. API errors are retried with backoff, then INVALID.

Writes <out_dir>/results.jsonl, trace.jsonl (one line per API call) and manifest.json. Resume-safe:
items already answered OK are skipped; invalid ones are retried.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import jsonschema

from biodiscoverygym.judging.backends import JudgeConfig, make_backend
from biodiscoverygym.judging.items import Job, read_itemset


def _sha(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:12]


UNSTABLE = "unstable"


def judge_item(job: Job, backend, system: str, item, trace_cb) -> dict:
    """Judge every variant of an item. All valid and equal -> that label; valid but different ->
    'unstable' (never averaged); any invalid -> invalid."""
    from dataclasses import replace
    variants = job.variants(item.payload)
    recs = [judge_one(job, backend, system, replace(item, payload=v), trace_cb, variant=k)
            for k, v in enumerate(variants)]
    base = {"item_id": item.item_id, "content_hash": item.content_hash, "n_variants": len(variants),
            "variants": recs}
    bad = [r for r in recs if r["status"] != "ok"]
    if bad:
        return {**base, "status": "invalid", "error": bad[0]["error"]}
    labels = [r["label"] for r in recs]
    label = labels[0] if len(set(labels)) == 1 else UNSTABLE
    return {**base, "status": "ok", "label": label, "answer": recs[0]["answer"],
            "retried": any(r.get("retried") for r in recs)}


def judge_one(job: Job, backend, system: str, item, trace_cb, variant: int = 0) -> dict:
    schema = job.schema()
    user = job.render(item.payload)
    rec = {"item_id": item.item_id, "content_hash": item.content_hash, "variant": variant}
    messages_extra = ""
    for attempt in range(2):
        prompt_user = user + messages_extra
        text, meta, err = None, {}, None
        for api_try in range(3):
            try:
                text, meta = backend.complete(system, prompt_user, schema, job.name)
                break
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
                trace_cb({"item_id": item.item_id, "variant": variant, "attempt": attempt, "api_try": api_try,
                          "error": err[:500]})
                time.sleep(3 * 2 ** api_try)
        if text is None:
            return {**rec, "status": "invalid", "error": f"api: {err}"}
        trace_cb({"item_id": item.item_id, "variant": variant, "attempt": attempt, "user_sha": _sha(prompt_user),
                  "raw": text[:4000], **meta})
        errors = []
        try:
            answer = json.loads(text)
            jsonschema.validate(answer, schema)
            errors = job.check(item.payload, answer)
        except json.JSONDecodeError as e:
            answer, errors = None, [f"not valid JSON: {e}"]
        except jsonschema.ValidationError as e:
            answer, errors = None, [f"schema: {e.message}"]
        if not errors:
            return {**rec, "status": "ok", "answer": answer, "label": job.label(answer),
                    "retried": attempt == 1}
        messages_extra = ("\n\nYOUR PREVIOUS ANSWER WAS INVALID: " + "; ".join(errors)
                          + "\nAnswer again, following the format exactly.")
    return {**rec, "status": "invalid", "error": "; ".join(errors)}


def run(items_path: str, judge_path: str, out_root: str, task, job: Job,
        evaluated_families: tuple[str, ...] = (), workers: int = 4, limit: int = 0) -> Path:
    cfg = JudgeConfig.load(judge_path)
    hit = [f for f in evaluated_families if f and f.lower() in cfg.model.lower()]
    if hit:
        raise SystemExit(f"refusing judge {cfg.model}: belongs to an evaluated family {hit} "
                         "(self-preference). Pass --evaluated-families '' to override deliberately.")
    items, meta = read_itemset(items_path)
    if meta.get("job") and meta["job"] != job.name:
        raise SystemExit(f"item set is for job {meta['job']!r}, not {job.name!r}")
    system = job.system(task)
    # One folder per (judge, job version): a changed rubric must never resume into an older run.
    out = Path(out_root) / Path(items_path).name.replace(".items.jsonl", "") / f"{cfg.name}__{job.version}"
    out.mkdir(parents=True, exist_ok=True)
    res_path, trace_path = out / "results.jsonl", out / "trace.jsonl"
    done = {}
    old_manifest = out / "manifest.json"
    if old_manifest.exists():
        prev = json.loads(old_manifest.read_text())
        if (prev.get("job_version"), prev.get("itemset_hash")) != (job.version, meta.get("itemset_hash")):
            raise SystemExit(f"{out} holds a run of job {prev.get('job_version')} on item set "
                             f"{prev.get('itemset_hash')}; refusing to resume into it")
    if res_path.exists():
        for l in res_path.read_text().splitlines():
            r = json.loads(l)
            done[r["item_id"]] = r
    (out / "manifest.json").write_text(json.dumps({
        "judge": cfg.public(), "job": job.name, "job_version": job.version, "task": task.name,
        "items": str(items_path), "itemset_hash": meta.get("itemset_hash"),
        "system_sha": _sha(system), "schema_sha": _sha(json.dumps(job.schema(), sort_keys=True)),
        "evaluated_families": list(evaluated_families),
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=2))
    todo = [i for i in items if done.get(i.item_id, {}).get("status") != "ok"]
    if limit:
        todo = todo[:limit]
    backend = make_backend(cfg)
    lock = threading.Lock()

    def trace_cb(rec):
        with lock, open(trace_path, "a") as f:
            f.write(json.dumps({"t": round(time.time(), 2), **rec}) + "\n")

    def one(item):
        r = judge_item(job, backend, system, item, trace_cb)
        with lock:
            done[item.item_id] = r
            res_path.write_text("".join(json.dumps(x) + "\n" for x in done.values()))
            print(f"  {r['status']:7} {r.get('label', '-'):17} {item.item_id}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, todo))
    return out
