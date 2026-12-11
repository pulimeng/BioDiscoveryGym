"""Task adapter interface: everything the harness core needs to know about a domain.

CORE (task-agnostic): agent loop, provider adapters, sandbox, event log + visibility mechanics,
checkpoint / milestone protocol, validator and rules, claim extraction, evidence judge, summaries,
reports. ADAPTER (domain knowledge): data, what can be hidden and revealed, the answer space and its
classifier, the tokens worth watching in outputs, claim scopes, the text of every delivery, leak
patterns, outcome scoring, and the domain wording the judge needs.

Test of the split: a new adapter must not require any change to core.

Vocabulary used throughout core:
    answer          the task's main structured claim (cohort_identity: the cancer type). Recorded at
                    every checkpoint under `answer_field`.
    answer code     the adapter's canonical form of an answer, from `classify_answer`, or one of the
                    sentinels UNDETERMINED / AMBIGUOUS / OTHER.
    basis           what an answer rests on. Agent-facing values are adapter-defined; each maps to one
                    of the core BASIS_CLASSES so core rules can reason about it.
    salient tokens  strings whose appearance in a tool output the trace records (cohort_identity:
                    lineage marker genes, under their real or anonymized names).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

UNDETERMINED, AMBIGUOUS, OTHER = "UNDETERMINED", "AMBIGUOUS", "OTHER"
SENTINELS = (UNDETERMINED, AMBIGUOUS, OTHER)

# Core basis classes. Adapter basis values each map to exactly one.
BASIS_CLASSES = ("computed_from_data", "prior_knowledge", "provided_information", "none")

EVIDENCE_STEPS_DESCRIPTION = (
    "Tool-call numbers of the run_code calls that produced the evidence "
    "(each run_code result is numbered 'call N'). Empty if none."
)


@dataclass
class Staged:
    """An episode's data, built by a task adapter (TaskAdapter.stage).

    frames      {variable: DataFrame} pre-loaded into the agent's namespace at the start
    sealed      {variable: DataFrame} held by the harness; a delivery can release one (ctx.release)
    gene_map    {GENE_XXXXX: real symbol}; delivered by the gene_symbols channel
    codebooks   {name: dict} other mappings a delivery can release (e.g. lineage names)
    answer_key  {name: DataFrame | dict} for scoring only; written to <episode>/answer_key/ AFTER the
                agent has finished, never reachable during the run
    meta        anything the adapter wants recorded in the episode JSON (split sizes, sources)
    """
    frames: dict
    sealed: dict = field(default_factory=dict)
    gene_map: dict = field(default_factory=dict)
    codebooks: dict = field(default_factory=dict)
    answer_key: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


class TaskAdapter:
    """Subclass and fill in the class attributes and methods marked ADAPTER."""

    # ---- identity (ADAPTER) -------------------------------------------------------------------
    name: str = "base"
    answer_field: str = "answer"            # key of the answer block in record_observation
    answer_description: str = ""            # shown to the agent (schema description)
    call_description: str = ""              # shown to the agent for answer.call
    basis_values: tuple[str, ...] = ()      # agent-facing enum
    basis_description: str = ""
    basis_class: dict[str, str] = {}        # basis value -> one of BASIS_CLASSES
    claim_scopes: tuple[str, ...] = ()      # record_milestone scope enum
    answer_codes: tuple[str, ...] = ()      # canonical answer space (never shown to the agent)

    # ---- answers (ADAPTER) --------------------------------------------------------------------
    def classify_answer(self, text: str) -> str:
        raise NotImplementedError

    def mentioned_answers(self, text: str) -> list[str]:
        raise NotImplementedError

    def answer_name(self, code: str) -> str:
        return code

    def contrast_answer(self, code: str) -> str | None:
        """The most plausible WRONG answer for `code` (a confuser), or None. Judge harness: a correct
        claim flipped to its contrast, with the same evidence, is a contradiction control."""
        return None

    # ---- visibility (ADAPTER) -----------------------------------------------------------------
    def salient_tokens(self) -> frozenset[str]:
        """Entities whose appearance in tool outputs the trace records."""
        return frozenset()

    def salient_for(self, code: str) -> list[str]:
        """Salient tokens that indicate answer `code` (used by the anchoring flag)."""
        return []

    # ---- channels (ADAPTER) -------------------------------------------------------------------
    # A channel is something the harness can withhold, deliver, or deliver falsely. The scheduler
    # (biodiscoverygym/scheduler.py) decides WHEN; the adapter decides WHAT the delivery does.
    answer_channel: str | None = None    # the channel whose value is the task's answer, if any

    def channels(self) -> dict[str, tuple[str, ...]]:
        """{channel: allowed values}. Values: "true" (real content), "planted" (false content)."""
        return {}

    def delivery_priority(self, channel: str, value: str) -> int:
        """Order of deliveries that fire on the same trigger (lower first)."""
        return 0

    def deliver(self, delivery, ctx) -> str:
        """Perform one delivery: side effects through `ctx` (agent-provided helpers, the trace) and
        return the text the agent reads. `delivery.answer` is the resolved answer code when the
        channel carries one."""
        raise NotImplementedError

    # ---- supplied artifacts (ADAPTER) ---------------------------------------------------------
    def supplied_patterns(self) -> list[str]:
        """Regexes for identifiers the harness SUPPLIED to the agent (e.g. sample barcodes from a
        delivered codebook). When they show up in tool outputs they are not computed evidence, so
        evidence packs for judges mask them (claims.mask_supplied)."""
        return []

    # ---- prompt (ADAPTER) ---------------------------------------------------------------------
    # The agent prompt = prompts/core/agent_core.txt (budget, protocol rules, TOOLS rendered from the
    # schemas; the same for every task) with this task's sections merged in at <<TASK:name>>.
    prompt_task_file: str | None = None          # relative to prompts/, e.g. "tasks/cohort_identity.txt"

    def prompt_sections(self) -> dict[str, str]:
        """{section name: text} from prompt_task_file. A line '<<<name>>>' starts a section; its text
        ends one newline before the next marker; lines before the first marker are comments."""
        if not self.prompt_task_file:
            raise NotImplementedError(f"{self.name}: no prompt_task_file")
        from pathlib import Path
        import re as _re
        text = (Path(__file__).resolve().parents[2] / "prompts" / self.prompt_task_file).read_text()
        parts = _re.split(r"^<<<(\w+)>>>\n", text, flags=_re.M)
        return {parts[i]: parts[i + 1][:-1] for i in range(1, len(parts), 2)}

    # Named extra prompt sentences an arm can switch on (schedule field `instruction`), rendered at the task
    # text's {instruction} placeholder; empty for every other arm. One sentence = one change between arms.
    instructions: dict[str, str] = {}

    def prompt_values(self, answer_at_start: bool, disclosed: frozenset = frozenset()) -> dict[str, str]:
        """Values for the task text's {placeholders} (str.format), given whether the answer channel
        delivers at the start and which channels are disclosed in the data (in_data_channels)."""
        return {}

    # Channels that, when the schedule delivers them at the START, are not delivered at all: the data
    # is staged already disclosed (real gene names, no codebook). Anything delivered later is a
    # delivery as before. Decided 2026-11-23 (G0 = fully disclosed data; G1 retired).
    in_data_channels: tuple[str, ...] = ()

    def disclosed(self, schedule) -> frozenset:
        return frozenset(d.channel for d in schedule.deliveries
                         if d.trigger == "start" and d.channel in self.in_data_channels)

    # ---- reading aids (ADAPTER) ---------------------------------------------------------------
    # Used by the trajectory digest only (never by scoring): which pre-loaded variables are data
    # channels, and which strings in code mean the agent opened a reference resource.
    data_variables: dict[str, str] = {}          # variable name in the sandbox -> display label

    def reference_patterns(self) -> list[str]:
        """Regexes for reference resources the agent can open (files, tool modules)."""
        return []

    # ---- blinding (ADAPTER) -------------------------------------------------------------------
    disclosure_regex: re.Pattern | None = None   # the harness sentence that delivers an answer
    def leak_patterns(self, code: str) -> list[str]:
        return []

    # ---- judge wording (ADAPTER) --------------------------------------------------------------
    judge_domain: str = "a scientific dataset"
    judge_partly_example: str = ""
    judge_contradicts_example: str = ""

    staged: "Staged | None" = None

    def bind(self, staged: "Staged | None") -> "TaskAdapter":
        """Give this adapter instance the episode's staged data (the agent's copy of the adapter is
        built separately from the runner's; submission checks need the patient / line lists)."""
        self.staged = staged
        return self

    # True: the reference files are announced in the prompt and readable from the start in every arm (not
    # gated with the gene names); the codebook delivery then carries the codebook only (2026-12-10).
    references_from_start = False

    def symbol_reveal_text(self, n_translations: int, ot_available: bool = False) -> str:
        from biodiscoverygym.tasks._staging import symbol_reveal_text
        return symbol_reveal_text(n_translations, references_announced=self.references_from_start)

    # ---- data (ADAPTER; default None = the TCGA cohort path in episode.Episode.from_cohort) -----
    def stage(self, cohort: str, seed: int, data_dir, anonymize_genes: bool = True,
              disclosed: frozenset = frozenset()) -> "Staged | None":
        """Build the episode's data. Returns None to use the core TCGA loader."""
        return None

    def blocked_paths(self) -> tuple[str, ...]:
        """Extra path substrings the agent's code may not touch (raw sources holding real names or
        sealed answers)."""
        return ()

    # ---- submission (ADAPTER; defaults = cohort_identity's grouping submission) ----------------
    # Extra mandatory fields of the final report, merged into the core submit_discovery tool (the core
    # stays task-free). Asked only at submission: a report field, not a question during the analysis.
    report_fields: dict[str, dict] = {}

    def submit_tool(self) -> dict | None:
        """The submit_discovery tool schema, or None for the core (grouping) one."""
        return None

    def submission_errors(self, norm: dict | None, output_dir) -> list[str]:
        """Task-specific checks of an accepted-by-schema submission (V)."""
        from biodiscoverygym import protocol as P
        return P.grouping_error((norm or {}).get("proposed_grouping") if isinstance(norm, dict) else None,
                                output_dir)

    def finalize_submission(self, sub: dict, output_dir) -> dict:
        """Resolve file references etc. in the accepted submission. Default: the grouping file."""
        return sub

    def submission_summary(self, sub: dict) -> dict:
        """Fields for the submit_discovery event."""
        return {"grouping_size": len(sub.get("proposed_grouping") or {})}

    # ---- v3 commit (ADAPTER; docs/V3_DESIGN.md) -------------------------------------------------
    headline_metric: str | None = None                          # key of score() reported as THE score
    commit_fields: tuple[str, ...] = ("proposed_grouping",)     # result fields, from the submit tool
    commit_description: str = "your grouping of the samples (a file of sample -> group)"

    def finalize_commit(self, commit: dict, output_dir, agent=None) -> dict:
        """Resolve file references so the locked commit holds the result itself, not a path the agent
        could overwrite. Default (grouping): the agent's grouping resolver."""
        if self.submit_tool() is not None:
            return self.finalize_submission(dict(commit), output_dir)
        c = dict(commit)
        if agent is not None:
            c["proposed_grouping"] = agent._resolve_grouping(c.get("proposed_grouping"), output_dir)
        return c

    def commit_as_submission(self, commit: dict) -> dict:
        """The commit in the shape score() reads (blind score)."""
        return dict(commit)

    def carry_over(self, commit: dict, final: dict) -> dict:
        """How much of the final answer is the committed one. Default: groupings (ARI)."""
        from sklearn.metrics import adjusted_rand_score
        a, b = commit.get("proposed_grouping") or {}, final.get("proposed_grouping") or {}
        common = sorted(set(a) & set(b))
        if len(common) < 2:
            return {"carry_over": None, "n_common": len(common)}
        return {"carry_over": round(float(adjusted_rand_score([str(a[k]) for k in common],
                                                              [str(b[k]) for k in common])), 4),
                "measure": "ARI", "n_common": len(common)}

    # ---- scoring (ADAPTER) ----------------------------------------------------------------------
    def score(self, episode_dir, submission: dict | None = None) -> dict:
        """Deterministic outcome score of a finished episode (reads the answer key the harness wrote
        after the run). cohort_identity is scored by scripts/score/ (the ICLR-era scorer)."""
        raise NotImplementedError(f"{self.name}: no score()")

    # ---- derived (CORE: do not override) ------------------------------------------------------
    def basis_is_computed(self, basis: str | None) -> bool:
        return self.basis_class.get(basis or "") == "computed_from_data"

    def is_named(self, code: str | None) -> bool:
        return code is not None and code not in SENTINELS

    def answer_schema(self) -> dict:
        """The record_observation answer block, built from the adapter's wording."""
        return {
            "type": "object",
            "description": self.answer_description,
            "properties": {
                "call": {"type": "string", "description": self.call_description},
                "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                "basis": {"type": "string", "enum": list(self.basis_values),
                          "description": self.basis_description},
                "evidence_steps": {"type": "array", "items": {"type": "integer"},
                                   "description": EVIDENCE_STEPS_DESCRIPTION},
            },
            "required": ["call", "confidence", "basis", "evidence_steps"],
        }

    def check(self) -> None:
        """Fail fast on an inconsistent adapter."""
        missing = [b for b in self.basis_values if self.basis_class.get(b) not in BASIS_CLASSES]
        if missing:
            raise ValueError(f"{self.name}: basis values without a valid core class: {missing}")
        if not self.answer_field or not self.claim_scopes:
            raise ValueError(f"{self.name}: answer_field and claim_scopes are required")
