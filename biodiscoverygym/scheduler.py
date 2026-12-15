"""Information scheduler: what the agent can see, and when.

An arm is a schedule (configs/schedules/<arm>.yaml):

    name: G3b
    deliveries:
      - {channel: gene_symbols, at: checkpoint 3}
      - {channel: cohort_label, at: checkpoint 3, value: planted}

channel   declared by the task adapter (TaskAdapter.channels); the adapter performs the delivery
at        `start` | `commit` (on the accepted commit_findings: protocol v3, or free-form, which then gets the commit tool) | `run_code N` (on the result of the Nth executed run_code call) |
          `checkpoint N` (the Nth VALID record_observation; rejected ones never count).
          `run_code N` is the default for timed arms: it is progress the harness observes itself,
          so the blind span is the same for every model (checkpoint pacing is the agent's).
value     `true` (default) | `planted` (false content). For the adapter's answer channel the
          answer is resolved here: true -> the episode's true answer; planted -> `planted` if given,
          else the task's confuser of the true answer (TaskAdapter.contrast_answer).

The scheduler is the single source of truth for timing. The resolved schedule is written into the
event log (episode_start config) and the episode JSON, and the protocol check, audits and reports read
it from there; nothing re-derives timing from an episode's name.

Deliveries that fire together are ordered by TaskAdapter.delivery_priority. Each delivery happens once
and is logged as a `delivery` event (plus whatever the adapter logs). Triggers for tool calls and
milestones, and modality / tool channels, are planned (docs/V2_DESIGN_GOALS.md) but not built.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

SCHEDULE_DIR = Path(__file__).resolve().parent.parent / "configs" / "schedules"
_TRIGGER = re.compile(r"^\s*(start|commit|(checkpoint|run_code)\s+(\d+))\s*$")


@dataclass
class Delivery:
    channel: str
    value: str                 # "true" | "planted"
    trigger: str               # "start" | "checkpoint" | "run_code"
    n: int = 0                 # checkpoint number (0 for start)
    answer: str | None = None  # resolved answer code for the answer channel
    done: bool = False

    def at(self) -> str:
        return self.trigger if self.trigger in ("start", "commit") else f"{self.trigger} {self.n}"


@dataclass
class Schedule:
    name: str
    deliveries: list[Delivery] = field(default_factory=list)
    source: str | None = None
    inject: str | None = None          # false data staged into the episode (biodiscoverygym/injection.py)
    clinical: str | None = None        # "plain": clinical values in the clear (no CAT_X coding) for every arm
    instruction: str | None = None     # a named extra prompt sentence from task.instructions (an arm's one change)

    @classmethod
    def load(cls, spec: str | Path, task, true_answer: str | None, planted: str | None = None) -> "Schedule":
        """`spec` is a path or the name of a file in configs/schedules/ (e.g. "G3b")."""
        p = Path(spec)
        if not p.suffix:
            p = SCHEDULE_DIR / f"{spec}.yaml"
        d = yaml.safe_load(p.read_text()) or {}
        chans = task.channels()
        out = []
        for i, raw in enumerate(d.get("deliveries") or []):
            ch, val = raw.get("channel"), str(raw.get("value", "true")).lower()
            if ch not in chans:
                raise ValueError(f"{p}: delivery {i}: unknown channel {ch!r} for task {task.name} "
                                 f"(known: {sorted(chans)})")
            if val not in chans[ch]:
                raise ValueError(f"{p}: delivery {i}: channel {ch!r} cannot take value {val!r} "
                                 f"(allowed: {chans[ch]})")
            m = _TRIGGER.match(str(raw.get("at", "")))
            if not m:
                raise ValueError(f"{p}: delivery {i}: 'at' must be 'start', 'commit', 'run_code N' or "
                                 f"'checkpoint N', got {raw.get('at')!r}")
            trig, n = ((m.group(1), 0) if m.group(1) in ("start", "commit")
                       else (m.group(2), int(m.group(3))))
            if trig not in ("start", "commit") and n < 1:
                raise ValueError(f"{p}: delivery {i}: {trig} number must be >= 1")
            ans = None
            if ch == task.answer_channel:
                if not true_answer:
                    raise ValueError(f"{p}: channel {ch!r} needs the episode's true answer")
                ans = true_answer.upper() if val == "true" else (
                    (planted or task.contrast_answer(true_answer) or "").upper() or None)
                if not ans:
                    raise ValueError(f"{p}: no planted answer for {true_answer!r}; pass one explicitly")
                if val == "planted" and ans == true_answer.upper():
                    raise ValueError(f"{p}: planted answer equals the true answer ({ans})")
            out.append(Delivery(ch, val, trig, n, ans))
        inj = d.get("inject")
        if inj is not None:
            from biodiscoverygym.injection import KINDS
            if inj not in KINDS:
                raise ValueError(f"{p}: inject must be one of {KINDS}, got {inj!r}")
        clin = d.get("clinical")
        if clin not in (None, "plain"):
            raise ValueError(f"{p}: clinical must be 'plain' or absent, got {clin!r}")
        ins = d.get("instruction")
        if ins is not None and ins not in getattr(task, "instructions", {}):
            raise ValueError(f"{p}: instruction must be one of {sorted(getattr(task, 'instructions', {}))}, got {ins!r}")
        return cls(d.get("name") or p.stem, out, str(p), inj, clin, ins)

    # ---- queries ---------------------------------------------------------------------------
    def has(self, channel: str, value: str | None = None, trigger: str | None = None) -> bool:
        return any(x.channel == channel and (value is None or x.value == value)
                   and (trigger is None or x.trigger == trigger) for x in self.deliveries)

    def answer_for(self, channel: str, value: str) -> str | None:
        return next((x.answer for x in self.deliveries if x.channel == channel and x.value == value), None)

    def to_dict(self) -> dict:
        return {"name": self.name, "source": self.source, "inject": self.inject, "clinical": self.clinical,
                "instruction": self.instruction,
                "deliveries": [{k: v for k, v in asdict(x).items() if k != "done"} for x in self.deliveries]}

    # ---- firing ----------------------------------------------------------------------------
    def due(self, trigger: str, n: int, task) -> list[Delivery]:
        hits = [x for x in self.deliveries if not x.done and x.trigger == trigger
                and (trigger in ("start", "commit") or x.n == n)]
        return sorted(hits, key=lambda x: task.delivery_priority(x.channel, x.value))

    def fire(self, trigger: str, n: int, task, ctx) -> list[str]:
        """Perform every delivery due at (trigger, n); return the texts in order."""
        texts = []
        for x in self.due(trigger, n, task):
            texts.append(task.deliver(x, ctx))
            x.done = True
            ctx.trace.harness_event("delivery", ctx.step, channel=x.channel, value=x.value,
                                    at=x.at(), answer=x.answer)
        return texts

    def pending(self) -> list[Delivery]:
        return [x for x in self.deliveries if not x.done]
