"""Item sets and the job interface.

An item set is two files:
    <name>.items.jsonl   one item per line: {item_id, job, payload, hidden, content_hash}
    <name>.meta.json     job, job version, build arguments, counts per control type, item-set hash

`payload` is everything the judge may see (rendered by the job). `hidden` is everything it must not:
control type, expected answers, source episode, agent model, arm. Controls are shuffled in with the
real items, so a judge cannot tell them apart.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


def _h(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


@dataclass
class Item:
    item_id: str
    job: str
    payload: dict
    hidden: dict = field(default_factory=dict)
    content_hash: str = ""

    def __post_init__(self):
        self.content_hash = self.content_hash or _h(self.payload)[:16]


def write_itemset(items: list[Item], path_stem: str | Path, meta: dict) -> tuple[Path, Path]:
    stem = Path(path_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    ip, mp = Path(f"{stem}.items.jsonl"), Path(f"{stem}.meta.json")
    ip.write_text("".join(json.dumps(asdict(i), default=str) + "\n" for i in items))
    meta = {**meta, "n_items": len(items), "itemset_hash": _h([i.content_hash for i in items])[:16]}
    mp.write_text(json.dumps(meta, indent=2, default=str))
    return ip, mp


def read_itemset(items_path: str | Path) -> tuple[list[Item], dict]:
    ip = Path(items_path)
    items = [Item(**json.loads(l)) for l in ip.read_text().splitlines() if l.strip()]
    mp = Path(str(ip).replace(".items.jsonl", ".meta.json"))
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    return items, meta


class Job:
    """What is being judged. Subclass per job (jobs/<name>.py) and register in jobs/__init__.py."""
    name = "base"
    version = "0"

    def build(self, run_dirs: list[str], seed: int, task) -> list[Item]:
        """Real items + controls, shuffled."""
        raise NotImplementedError

    def system(self, task) -> str:
        raise NotImplementedError

    def render(self, payload: dict) -> str:
        raise NotImplementedError

    def schema(self) -> dict:
        """JSON schema of the judge's answer (strict: every property required, no extras)."""
        raise NotImplementedError

    def variants(self, payload: dict) -> list[dict]:
        """Presentations of the same item that must get the same answer (e.g. evidence order). The
        runner judges each; disagreement makes the item UNSTABLE instead of picking one."""
        return [payload]

    def check(self, payload: dict, answer: dict) -> list[str]:
        """Semantic checks a schema cannot express (e.g. quotes must be verbatim). [] = ok."""
        return []

    # ---- evaluation hooks ------------------------------------------------------------------
    def label(self, answer: dict) -> str:
        """The categorical outcome of an answer (for agreement and control scoring)."""
        raise NotImplementedError
