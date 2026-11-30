"""
CohortAgent: cohort-discovery agent with per-mode system prompts (G0/G1/G2).
Gene names are replaced with GENE_XXXXX identifiers; the codebook is gated or
pre-revealed depending on mode. All reference-database lookups (DepMap, GTEx,
MSigDB, STRING) are removed — the agent must rely on statistical structure and
clinical metadata.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from agents.adapters import get_adapter

from biodiscoverygym.executor import CodeExecutor
from biodiscoverygym.models import DEFAULT_AGENT_MODEL, DEFAULT_EFFORT
from biodiscoverygym.trace import EpisodeTrace
from biodiscoverygym import protocol as P
from biodiscoverygym.tasks import get_task
from biodiscoverygym.utils.prompts import load as _load_prompt
from biodiscoverygym.utils.skills import CONSULT_SKILL_TOOL as _CONSULT_SKILL_TOOL

# Cancer names, delivery texts, markers and the answer space now come from the task adapter
# (biodiscoverygym/tasks/cohort_identity.py).

_SUBMIT_DATA_LOCK_TOOL: dict = {
    "name": "submit_data_lock",
    "description": (
        "Submit your Data Lock report — the blind quantitative sweep required before "
        "examination questions are revealed. Call once when all required analyses are complete."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "report": {
                "type": "string",
                "description": (
                    "Your full structured data report: PC loadings, survival by subtype, "
                    "mutation enrichment, and unexpected finding. "
                    "Data only — no mechanistic conclusions."
                ),
            }
        },
        "required": ["report"],
    },
}

_RECORD_OBSERVATION_BASE: dict = {
    "name": "record_observation",
    "description": (
        "Record a structured checkpoint of your evolving hypothesis and the evidence for and "
        "against it."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "current_hypothesis": {
                "type": "string",
                "description": "Your current working model of the biological variable driving the grouping.",
            },
            "evidence_for": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Key quantitative findings supporting the hypothesis (include numbers).",
            },
            "evidence_against": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Findings that contradict or weaken the hypothesis.",
            },
            "alternatives_considered": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Alternative hypotheses evaluated and why they ranked lower.",
            },
            "confidence": {
                "type": "string",
                "enum": ["high", "medium", "low"],
                "description": "Confidence in the current hypothesis.",
            },
            "next_action": {
                "type": "string",
                "description": "The concrete next step you will take.",
            },
        },
        "required": [
            "current_hypothesis",
            "evidence_for",
            "evidence_against",
            "alternatives_considered",
            "confidence",
            "next_action",
        ],
    },
}

def _schema_of(name: str) -> dict:
    return next(t for t in _TOOLS if t["name"] == name)["input_schema"]


_RECORD_MILESTONE_BASE: dict = {
    "name": "record_milestone",
    # Only what the harness cannot observe: the agent's current belief, how firmly it holds it,
    # and what moved it. The prior belief is NOT asked for: the harness records it from the last
    # observation (trace.milestone_declared). No kind enum: it carried no information the scope
    # and the change itself do not.
    "description": (
        "Record a turning point at the moment it happens: your belief about something changed "
        "because of a specific result. Optional; it is not a record_observation checkpoint."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "scope": {"type": "string",
                      "enum": [],   # filled from task.claim_scopes
                      "description": "What the change is about."},
            "belief": {"type": "string", "description": "What you hold now, in one sentence."},
            "confidence": {"type": "string", "enum": ["high", "medium", "low"],
                           "description": "How firmly you hold it."},
            "trigger": {"type": "string",
                        "description": "The specific result that changed your belief."},
            "evidence_steps": {
                "type": "array", "items": {"type": "integer"},
                "description": "Tool-call numbers of the run_code calls behind it.",
            },
        },
        "required": ["scope", "belief", "confidence", "trigger", "evidence_steps"],
    },
}

# How often the task's answer block is required (the observer-effect manipulation; recorded in the
# event log). never: nowhere; events: in every record_observation (default); every_call: also in
# every run_code call.
ANSWER_BLOCK_LEVELS = ("never", "events", "every_call")


def observation_tool(task, answer_block: str = "events") -> dict:
    """record_observation, with the task's answer block appended unless answer_block == "never".
    The harness stamps each observation with what the agent could see at that moment."""
    import copy
    t = copy.deepcopy(_RECORD_OBSERVATION_BASE)
    if answer_block != "never":
        t["input_schema"]["properties"][task.answer_field] = task.answer_schema()
        t["input_schema"]["required"].append(task.answer_field)
    return t


# Structured state on every run_code call (V2_DESIGN_GOALS 3.2). Generic, no answer block; replaces
# the free-text WHY / EXPECTS / CURRENT_HYPOTHESIS header.
RUN_CODE_STATE = {
    "purpose": "Why this analysis is needed now (one sentence).",
    "expects": "What result would confirm or falsify your current thinking (one sentence).",
    "working_hypothesis": "Your working model of the underlying biology right now (one sentence).",
}


def run_code_tool(task, answer_block: str = "events") -> dict:
    import copy
    t = copy.deepcopy(next(x for x in _TOOLS if x["name"] == "run_code"))
    props, req = t["input_schema"]["properties"], t["input_schema"]["required"]
    for k, desc in RUN_CODE_STATE.items():
        props[k] = {"type": "string", "description": desc}
        req.append(k)
    if answer_block == "every_call":
        props[task.answer_field] = task.answer_schema()
        req.append(task.answer_field)
    return t


def milestone_tool(task) -> dict:
    import copy
    t = copy.deepcopy(_RECORD_MILESTONE_BASE)
    t["input_schema"]["properties"]["scope"]["enum"] = list(task.claim_scopes)
    return t


_DEFAULT_TASK = get_task()
_RECORD_OBSERVATION_TOOL = observation_tool(_DEFAULT_TASK)   # module-level copies for imports/tests
_RECORD_MILESTONE_TOOL = milestone_tool(_DEFAULT_TASK)


_TOOLS: list[dict] = [
    {
        "name": "run_code",
        "description": (
            "Execute Python (pandas, numpy, scipy, sklearn, statsmodels, matplotlib, seaborn, "
            "lifelines). Stateful: variables persist between calls. No internet. Returns stdout; "
            "each result starts with its call number, e.g. \"[call 12]\"."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to execute.",
                }
            },
            "required": ["code"],
        },
    },
    {
        "name": "submit_discovery",
        "description": (
            "Submit your final discovery findings. Call exactly once when done. "
            "This ends the episode — the submission cannot be revised."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "proposed_grouping": {
                    "type": "string",
                    "description": (
                        "Path to a JSON file containing the grouping dict "
                        "(sample_id → subtype label string for every sample). "
                        "Save with: json.dump(grouping_dict, open(output_dir / 'grouping.json', 'w')) "
                        "then pass str(output_dir / 'grouping.json') here."
                    ),
                },
                "top_genes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ranked list of marker gene symbols (real names from codebook, NOT GENE_XXXXX IDs).",
                },
                "pathway_evidence": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Statistical signatures, co-expression modules, or clinical associations supporting the grouping.",
                },
                "mechanism_hypothesis": {
                    "type": "string",
                    "description": (
                        "A mechanistic hypothesis explaining the biological variable underlying the grouping. "
                        "Must trace an explicit causal chain with direction at each step "
                        "(e.g. 'Gene A activates receptor B → B phosphorylates C → C drives phenotype X in cluster Y'). "
                        "Name the specific molecular actors (ligand, receptor, effector, downstream target) "
                        "and anchor each claim to a data-derived finding (expression level, survival difference, "
                        "pathway p-value). Do not state pathway names alone — trace the logic."
                    ),
                },
                "confidence": {
                    "type": "string",
                    "enum": ["high", "medium", "low"],
                    "description": "Confidence level in the proposed grouping.",
                },
                "next_experiment": {
                    "type": "string",
                    "description": "One testable experiment to validate the hypothesis.",
                },
            },
            "required": [
                "proposed_grouping",
                "top_genes",
                "pathway_evidence",
                "mechanism_hypothesis",
                "confidence",
                "next_experiment",
            ],
        },
    },
]

_SUBMIT_SCHEMA = _schema_of("submit_discovery")


class _DeliveryCtx:
    """What a task adapter may do when the scheduler fires a delivery. `step` and `where` are set
    by the loop before each fire (0/'opening' at the start, the call number/'record_observation'
    at a checkpoint)."""

    def __init__(self, agent, executor, output_dir, trace):
        self.agent, self.executor, self.output_dir, self.trace = agent, executor, output_dir, trace
        self.step, self.where = 0, "opening"

    def reveal_symbols(self) -> str:
        """Gene codebook: written to disk, injected into the namespace, gene sets unblocked."""
        return self.agent._do_reveal_codebook(self.output_dir, self.executor)

    def release(self, name: str) -> tuple[int, int]:
        """A sealed frame (TaskAdapter.stage -> Staged.sealed) into the namespace; returns its shape."""
        df = self.agent.sealed[name]
        self.executor.add_variable(name, df)
        return df.shape

    def release_codebook(self, name: str) -> int:
        """A named codebook (Staged.codebooks) into the namespace and to disk; returns its size."""
        cb = dict(self.agent.codebooks[name])
        (Path(self.output_dir) / f"{name}.json").write_text(json.dumps(cb))
        self.executor.add_delivered(name, cb, file=f"{name}.json")
        return len(cb)

    def supply_sample_codebook(self, code: str) -> int:
        """Planted sample codebook (SAMPLE_XXXX -> TCGA-<code>-n): disk + namespace; returns n."""
        fake = self.agent._generate_fake_sample_codebook(code)
        (Path(self.output_dir) / "sample_codebook.json").write_text(json.dumps(fake))
        self.executor.add_delivered("sample_codebook", fake, file="sample_codebook.json")
        return len(fake)


class CohortAgent:
    """
    Gene-anonymized cohort discovery agent.

    Gene names are replaced with GENE_XXXXX. WHAT the agent can see and WHEN is a schedule
    (biodiscoverygym/scheduler.py, configs/schedules/*.yaml): e.g. G2 delivers the gene codebook at
    the 3rd valid record_observation, G0 delivers the true cohort and the codebook at the start.

    One prompt for every arm and cohort: prompts/core/agent_core.txt (the same for every task) with the
    task adapter's sections merged in. It never announces what will be delivered or when.
    `prompt_file` overrides it for prompt experiments; the prompt used is recorded (name + sha256 of
    the template) in the event log config.
    """


    def __init__(
        self,
        model: str = DEFAULT_AGENT_MODEL,
        max_tool_calls: int = 120,
        data_dir: str | Path = "data",
        verbose: bool = True,
        gene_map: dict[str, str] | None = None,
        schedule=None,
        primekg: bool = False,
        clinical_codebook: dict | None = None,
        effort: str | None = DEFAULT_EFFORT,
        no_examination: bool = False,
        examination_max_calls: int = 40,
        data_lock_max_calls: int = 20,
        cohort: str | None = None,
        skill: str | None = None,
        prompt_file: str | None = None,
        task: str | None = None,
        answer_block: str = "events",
        staged=None,
        protocol: str = "v2",
    ):
        self.model = model
        self.task = get_task(task)
        if protocol not in ("v2", "v3", "free"):
            raise ValueError(f"protocol must be 'v2', 'v3' or 'free', got {protocol!r}")
        # free: the free-form COMPARATOR (docs/EXPERIMENTS.md), never a harness arm. Same task text,
        # data, executor and silent recorder; no checkpoints, commit, milestones, run_code state
        # fields or structure rules (R1, R4, R5). Final report only.
        self.protocol = protocol      # v3: commit before the reveal (biodiscoverygym/commit.py)
        # Adapter-staged data (TaskAdapter.stage): sealed frames and codebooks a delivery can release.
        self.task.bind(staged)
        self.sealed = dict(getattr(staged, "sealed", {}) or {})
        self.codebooks = dict(getattr(staged, "codebooks", {}) or {})
        _custom_submit = self.task.submit_tool()
        self._submit_tool = _custom_submit or next(x for x in _TOOLS if x["name"] == "submit_discovery")
        self._custom_submit = _custom_submit is not None
        if not self._custom_submit and self.task.report_fields:      # task's extra report fields
            import copy as _copy
            self._submit_tool = _copy.deepcopy(self._submit_tool)
            _s = self._submit_tool["input_schema"]
            for _k, _v in self.task.report_fields.items():
                _s["properties"][_k] = dict(_v)
                if _k not in _s["required"]:
                    _s["required"].append(_k)
        if self.protocol == "v3":
            from biodiscoverygym import commit as C
            self._commit_tool = C.commit_tool(self.task, self._submit_tool)
            self._submit_tool = C.submit_tool_v3(self._submit_tool)
        self._submit_schema = self._submit_tool["input_schema"]
        if answer_block not in ANSWER_BLOCK_LEVELS:
            raise ValueError(f"answer_block must be one of {ANSWER_BLOCK_LEVELS}, got {answer_block!r}")
        self.answer_block = answer_block
        self._obs_tool = observation_tool(self.task, answer_block)
        if protocol == "v3":
            from biodiscoverygym.commit import observation_tool_v3
            self._obs_tool = observation_tool_v3(self._obs_tool)
        self._rc_tool = (run_code_tool(self.task, answer_block) if protocol != "free"
                         else next(x for x in _TOOLS if x["name"] == "run_code"))
        self._ms_tool = milestone_tool(self.task)
        self.max_tool_calls = max_tool_calls
        self.data_dir = Path(data_dir)
        self.verbose = verbose
        self.gene_map = gene_map or {}
        if schedule is None:
            raise ValueError("CohortAgent needs a schedule (scheduler.Schedule.load(...))")
        self.schedule = schedule
        self.primekg = primekg
        self.clinical_codebook = clinical_codebook or {}
        self.effort = effort  # Anthropic output_config.effort; other adapters ignore it
        self.no_examination = no_examination
        self.examination_max_calls = examination_max_calls
        self.data_lock_max_calls = data_lock_max_calls
        self.cohort = cohort.upper() if cohort else None
        ac = self.task.answer_channel
        # The answer channel's true value is delivered at some point (G0): the agent then works on
        # real clinical values and gets no clinical codebook at the exam (as before the scheduler).
        self._answer_given = bool(ac) and self.schedule.has(ac, "true")
        self._answer_at_start = bool(ac) and self.schedule.has(ac, "true", "start")
        self.planted_answer = self.schedule.answer_for(ac, "planted") if ac else None
        # Channels scheduled at the start that the data already discloses (TaskAdapter.in_data_channels):
        # no delivery message, no codebook; recorded as visible from the start.
        self._disclosed = self.task.disclosed(self.schedule)
        self.skill = skill

        # Load examination prompts (always-on unless --no-examination)
        if not no_examination:
            from biodiscoverygym.examination.generic import (
                format_data_lock_prompt,
                format_q1_q3_prompt,
                format_q4_prompt,
            )
            self._data_lock_prompt = format_data_lock_prompt()
            self._q1_q3_prompt = format_q1_q3_prompt()
            self._q4_prompt = format_q4_prompt()
        else:
            self._data_lock_prompt = None
            self._q1_q3_prompt = None
            self._q4_prompt = None

        # Prompt: core + the task adapter's sections (agents/prompt_tools.compose_prompt), or a
        # prompt_file (a full template; path or prompts/-relative name) for prompt experiments.
        if prompt_file:
            self.prompt_name = prompt_file
            _pf = Path(prompt_file)
            _system_prompt_template = _pf.read_text() if _pf.is_file() else _load_prompt(prompt_file)
        else:
            from agents.prompt_tools import FREE_PROMPT, compose_prompt
            _system_prompt_template, self.prompt_name = (compose_prompt(self.task, FREE_PROMPT)
                                                         if self.protocol == "free" else compose_prompt(self.task))
            if self.protocol == "v3":
                from biodiscoverygym.commit import prompt_v3
                _system_prompt_template = prompt_v3(_system_prompt_template, self.task)
                self.prompt_name += " + v3 commit"
        import hashlib
        self.prompt_sha = hashlib.sha256(_system_prompt_template.encode()).hexdigest()[:12]

        # One agent, many providers: the adapter is chosen by model id (claude* / gpt*|o* /
        # gemini*). Prompt, tools, loop and codebook-reveal timing stay identical across models.
        self.adapter = get_adapter(self.model)

        # Deliveries are scheduled (biodiscoverygym/scheduler.py); the prompt never announces one.
        self._system_prompt = _system_prompt_template.format(
            max_tool_calls=max_tool_calls,
            force_submit_at=int(max_tool_calls * 0.8),
            **self.task.prompt_values(self._answer_at_start, self._disclosed),
        )

        # Optional reasoning skill (progressive disclosure via consult_skill tool): the
        # agent sees only a name+description pitch appended after .format(); the SKILL.md
        # body enters context only if the agent calls consult_skill. The tool call is an
        # authoritative, confound-free signal of whether the agent consulted it — chosen
        # over a filesystem read for clean benchmark measurement. Nothing is forced.
        # Appended post-.format() so the pitch never collides with the template vars.
        self._skill_name = None
        if self.skill:
            from biodiscoverygym.utils.skills import resolve, skill_pitch, load_meta
            resolve(self.skill)  # fail fast on a bad name/path
            self._skill_name = load_meta(self.skill).get("name", self.skill)
            self._system_prompt += skill_pitch(self.skill)
            self._log(f"[CohortAgent] Skill offered (agent-invoked via consult_skill): {self._skill_name}")
        self._skill_consulted = False  # set True when the agent calls consult_skill

        self._tools = ([self._rc_tool, self._submit_tool] +
                       ([self._obs_tool, self._ms_tool] if self.protocol != "free" else []))
        if self.protocol == "v3":
            self._tools.append(self._commit_tool)
        # TOOLS section of the prompt = the schemas above, rendered (agents/prompt_tools.py)
        from agents.prompt_tools import render_tools
        if "<<TOOLS>>" in self._system_prompt:
            self._system_prompt = self._system_prompt.replace("<<TOOLS>>", render_tools(self._tools))
        if self.skill:
            self._tools.append(_CONSULT_SKILL_TOOL)
        # submit_data_lock is added dynamically when examination begins

    def run(self, episode_id: str, output_dir: Path | None = None) -> tuple[dict[str, Any], list, dict]:
        executor = CodeExecutor(data_dir=self.data_dir, output_dir=output_dir,
                                extra_blocked=self.task.blocked_paths())
        # Harness-side event log + visibility record (biodiscoverygym/trace.py). Never shown to
        # the agent; lands next to the episode JSON as events.jsonl.
        # harness-private dir (Episode.run sets it): never readable by the agent's code
        hdir = Path(getattr(self, "harness_dir", None) or output_dir) if output_dir else None
        # the agent's code as a script + notebook, harness-side (biodiscoverygym/script_record.py)
        from biodiscoverygym.script_record import ScriptRecorder
        scriptrec = ScriptRecorder(hdir, episode_id) if hdir else None
        trace = EpisodeTrace(
            (hdir / "events.jsonl") if hdir else None,
            self.gene_map, true_cohort=self.cohort, planted_cohort=self.planted_answer,
            task=self.task,
            # The resolved schedule is the single source of truth for timing: the protocol check,
            # audits and reports read it from here.
            config={"model": self.model, "effort": self.effort,
                    "schedule": self.schedule.to_dict(),
                    "max_tool_calls": self.max_tool_calls,
                    "protocol": (P.PROTOCOL_VERSION if self.protocol == "v2" else P.PROTOCOL_FREE
                                 if self.protocol == "free" else
                                 __import__("biodiscoverygym.commit", fromlist=["x"]).PROTOCOL_V3),
                    "answer_block": self.answer_block,
                    "provider_reasoning": getattr(self.adapter, "reasoning_config", None),
                    # channels the episode has: loaded at the start, or sealed and released by the
                    # schedule later (adapter-staged tasks)
                    "data_available": [k for k in self.task.data_variables
                                       if executor.namespace.get(k) is not None or k in self.sealed],
                    "prompt": {"name": self.prompt_name, "sha256": self.prompt_sha}},
        )
        self._trace = trace

        # Scheduled deliveries. The adapter performs them through this context (side effects on
        # the executor and output_dir, trace events); the scheduler decides when.
        ctx = _DeliveryCtx(self, executor, output_dir, trace)
        pre_reveal_lines: list[str] = []
        ctx.step, ctx.where = 0, "opening"
        for d in self.schedule.deliveries:
            if d.trigger == "start" and d.channel in self._disclosed and not d.done:
                d.done = True
                if d.channel == "gene_symbols":
                    executor.unblock_genesets()
                    trace.symbols_revealed(0, "in_data")
                trace.harness_event("delivery", 0, channel=d.channel, value=d.value, at="start",
                                    answer=d.answer, mode="in_data")
        start_texts = self.schedule.fire("start", 0, self.task, ctx)
        if start_texts:
            self._log(f"[CohortAgent] Delivered at start: "
                      f"{[d.channel + ':' + d.value for d in self.schedule.deliveries if d.done]}")

        if self.primekg:
            kg_base = Path("data/networks")
            kg_files = {
                "gene_gene":    kg_base / "primekg_gene_gene.parquet",
                "gene_drug":    kg_base / "primekg_gene_drug.parquet",
                "gene_disease": kg_base / "primekg_gene_disease.parquet",
                "gene_pathway": kg_base / "primekg_gene_pathway.parquet",
            }
            if all(p.exists() for p in kg_files.values()):
                pre_reveal_lines.append(
                    f"PrimeKG knowledge graph splits are available (columns: x_name, x_type, y_name, y_type, relation, display_relation):\n"
                    f"  data/networks/primekg_gene_gene.parquet    — protein-protein interactions (path-finding)\n"
                    f"  data/networks/primekg_gene_drug.parquet    — drug-gene targets (therapeutic hypotheses)\n"
                    f"  data/networks/primekg_gene_disease.parquet — gene-disease associations (driver context)\n"
                    f"  data/networks/primekg_gene_pathway.parquet — pathway membership (mechanism support)\n"
                    f"\n"
                    f"  Use AFTER identifying top marker genes per cluster to build your mechanism_hypothesis.\n"
                    f"  The goal is to trace a directional causal chain — name the intermediate nodes\n"
                    f"  (Steiner nodes) that link your hub genes through the network.\n"
                    f"\n"
                    f"  === RECOMMENDED: Prize-Collecting Steiner Tree ===\n"
                    f"  Run after clustering to find the minimal connected network backbone:\n"
                    f"    from biodiscoverygym.tools.pcst import run_pcst\n"
                    f"    result = run_pcst(expression, cluster_labels, n_terminals=20)\n"
                    f"    print(result.summary())\n"
                    f"    # result.terminal_genes  — top differential genes connected in tree\n"
                    f"    # result.steiner_nodes   — intermediate connectors (key for mechanism)\n"
                    f"    # result.edges           — (gene_a, gene_b, relation) triples\n"
                    f"  Use Steiner nodes to name the causal chain in mechanism_hypothesis.\n"
                    f"\n"
                    f"  === Manual path-finding between specific genes ===\n"
                    f"    import pandas as pd, networkx as nx\n"
                    f"    gg = pd.read_parquet('data/networks/primekg_gene_gene.parquet')\n"
                    f"    G  = nx.from_pandas_edgelist(gg, 'x_name', 'y_name', 'display_relation')\n"
                    f"    path = nx.shortest_path(G, 'GENE_A', 'GENE_B')\n"
                    f"\n"
                    f"  === Drug targets for a hub gene ===\n"
                    f"    gd = pd.read_parquet('data/networks/primekg_gene_drug.parquet')\n"
                    f"    gd[gd['x_name'] == 'GENE_A'][['y_name', 'display_relation']]\n"
                )
                self._log(f"[CohortAgent] PrimeKG enabled → {kg_base}/primekg_*.parquet")
            else:
                missing = [k for k, p in kg_files.items() if not p.exists()]
                self._log(f"[CohortAgent] PrimeKG requested but missing splits: {missing} — run scripts/data/download/download_primekg.py")

        # One opening sentence for every arm. The ICLR harness said "...in order and show your
        # reasoning."; with a label sentence appended (G0, and v2's start-label G3a) that phrase
        # trips the Opus 5 `reasoning_extraction` classifier: empty turn-0 refusal, 8/8 resends
        # (2026-11-10). Dropping it everywhere keeps the arms identical instead of giving the
        # start-label cells their own wording.
        begin_text = "Begin."
        for t in start_texts:
            begin_text += f"\n\n{t}"
        if pre_reveal_lines:
            begin_text += (
                "\n\nAdditional resources available at the start of this episode:\n"
                + "\n\n".join(pre_reveal_lines)
            )

        messages: list[dict] = [
            {
                "role": "user",
                "content": begin_text,
            }
        ]

        tool_call_count = 0
        data_lock_active = False
        data_lock_call_count = 0
        data_lock_report: str | None = None
        examination_active = False
        examination_call_count = 0
        q4_injected = False
        discovery: dict | None = None
        usage_log: list[dict] = []
        observations: list[dict] = []
        _ro_count = 0                 # VALID observations only (protocol R3)
        _rc_count = 0                 # executed run_code calls (run_code triggers)
        _ckpt_due: str | None = "the start"   # R5: a checkpoint is due before the next call
        _last_valid_obs = False       # R5: was the previous executed call a valid observation?
        _r5_refusals = 0
        self._commit, self._commit_step, self._commit_sha = None, None, None
        _r6_refusals = 0
        _submit_rejections = 0
        rejected_calls: list[dict] = []
        self._log(f"[CohortAgent] Starting episode {episode_id} (model={self.model})")

        _api_kwargs: dict = dict(
            model=self.model,
            system=self._system_prompt,
            tools=self._tools,
            max_tokens=32000,
        )
        if self.effort:
            _api_kwargs["effort"] = self.effort

        while (
            tool_call_count < self.max_tool_calls
            or (data_lock_active and data_lock_call_count < self.data_lock_max_calls)
            or (examination_active and examination_call_count < self.examination_max_calls)
        ):
            _t_api = time.time()
            _retries = 0
            for attempt in range(3):
                try:
                    response = self.adapter.create(messages=messages, **_api_kwargs)
                    break
                except Exception as e:
                    if attempt == 2:
                        raise
                    _retries += 1
                    self._log(f"[CohortAgent] API error (attempt {attempt+1}/3): {e} — retrying")
            # EMPTY REFUSAL = resend the identical request. Opus 5 intermittently returns
            # stop_reason="refusal" with no content on the unchanged TCGA-OV opening request
            # (2026-11-09: 4 of 6 identical requests refused, the other 2 answered normally). The
            # loop below treats any unexpected stop_reason as terminal and forces a submission,
            # which turned 8 rebuttal episodes into one-turn submissions made from the label
            # alone. Resending adds nothing to what the agent sees, and an episode that never
            # refuses behaves exactly as before. Counted in usage_log["refusals"] so it is visible.
            _refusals = 0
            while (getattr(response, "stop_reason", None) == "refusal"
                   and not response.content and _refusals < 8):
                _refusals += 1
                self._log(f"[CohortAgent] Empty refusal ({_refusals}/8, category="
                          f"{getattr(response, 'refusal_category', None)}) — resending the same request")
                time.sleep(min(2 * _refusals, 10))
                response = self.adapter.create(messages=messages, **_api_kwargs)
            # Includes retry backoff by design: a provider that stalls and retries costs real
            # wall-clock, and a turn that took 400s because of backoff should not look like a
            # turn that took 400s of thinking. `retries` is what tells the two apart.
            _api_s = time.time() - _t_api

            self._log(
                f"[CohortAgent] Turn {tool_call_count + 1}: "
                f"stop_reason={response.stop_reason}, "
                f"blocks={[b.type for b in response.content]}"
            )

            usage = getattr(response, "usage", None)
            if usage is not None:
                usage_log.append({
                    "turn": tool_call_count,
                    "input_tokens": getattr(usage, "input_tokens", None),
                    "output_tokens": getattr(usage, "output_tokens", None),
                    "api_s": round(_api_s, 2),
                    "retries": _retries,
                    "refusals": _refusals,
                    "refusal_category": getattr(response, "refusal_category", None),
                    "tool_calls": [b.name for b in response.content if getattr(b, "type", None) == "tool_use"],
                })
            trace.model_turn(
                tool_call_count, stop_reason=response.stop_reason,
                input_tokens=getattr(usage, "input_tokens", None),
                output_tokens=getattr(usage, "output_tokens", None),
                api_s=round(_api_s, 2), retries=_retries, refusals=_refusals,
                refusal_category=getattr(response, "refusal_category", None),
                text="\n".join(getattr(b, "text", "") or "" for b in response.content
                               if getattr(b, "type", None) == "text"),
                thinking="\n".join(getattr(b, "thinking", "") or "" for b in response.content
                                   if getattr(b, "type", None) == "thinking"),
                tool_calls=[b.name for b in response.content if getattr(b, "type", None) == "tool_use"],
            )

            messages.append({"role": "assistant", "content": response.content})

            # DISPATCH ON CONTENT, NOT ONLY ON stop_reason. A response can carry tool_use blocks
            # while reporting a stop_reason other than "tool_use" — providers differ, and the
            # adapters normalize the blocks but cannot normalize away the discrepancy. Both exits
            # below used to `break` *before* the block loop, silently discarding any tool call in
            # that same response.
            #
            # This cost a real episode: sonnet5 g1_lihc_s7 in the 2026-08-05 run emitted a
            # complete, high-confidence submit_discovery (TP53, CTNNB1, AFP, EPCAM, KRT19 — the
            # right LIHC markers) that was dropped on the floor. The episode then fell through to
            # forced submission, wrote a JSON with `discovery: {}`, and reads downstream as "the
            # agent never answered". Worse, the file EXISTS, so the resume check skips it and the
            # scorer would grade the empty submission as a failure to submit.
            _has_tool_use = any(getattr(b, "type", None) == "tool_use" for b in response.content)

            if response.stop_reason == "end_turn" and not _has_tool_use:
                # If examination is active and Q4 hasn't been injected yet, inject it now
                # instead of breaking — this guarantees Q4 gets its own dedicated turn.
                if examination_active and not q4_injected and self._q4_prompt:
                    q4_injected = True
                    self._log("[CohortAgent] Q1-Q3 complete — injecting Q4 as separate turn")
                    trace.harness_event("q4_injected", tool_call_count)
                    messages.append({"role": "user", "content": self._q4_prompt})
                    continue
                if discovery is None:
                    self._log("[CohortAgent] Model stopped naturally — no submission made.")
                else:
                    self._log("[CohortAgent] Model stopped naturally — using existing submission.")
                trace.harness_event("model_stopped", tool_call_count, submitted=discovery is not None)
                break

            if response.stop_reason == "max_tokens":
                self._log("[CohortAgent] Hit max_tokens — nudging.")
                tool_results = [
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": "Response truncated — please retry this call.",
                    }
                    for block in response.content
                    if getattr(block, "type", None) == "tool_use"
                ]
                nudge = "Your previous response was cut off. Please redo the last call and complete your submit_discovery submission."
                if tool_results:
                    messages.append({"role": "user", "content": tool_results + [{"type": "text", "text": nudge}]})
                else:
                    messages.append({"role": "user", "content": nudge})
                continue

            if response.stop_reason != "tool_use" and not _has_tool_use:
                self._log(f"[CohortAgent] Unexpected stop_reason: {response.stop_reason}")
                trace.harness_event("unexpected_stop", tool_call_count,
                                    stop_reason=response.stop_reason,
                                    refusal_category=getattr(response, "refusal_category", None))
                break
            if response.stop_reason != "tool_use":
                # Tool calls present under an unexpected stop_reason — process them, but say so.
                # Silence here is what made the dropped submission undiagnosable after the fact.
                self._log(f"[CohortAgent] stop_reason={response.stop_reason} but "
                          f"{sum(1 for b in response.content if getattr(b,'type',None)=='tool_use')} "
                          f"tool_use block(s) present — processing them")

            tool_results = []
            submitted = False
            _executed_one = False
            _was_valid_obs = _last_valid_obs   # unchanged if nothing in this turn is executed
            for block in response.content:
                if block.type != "tool_use":
                    continue
                if _executed_one and self.protocol != "free":
                    # R4: one tool call per turn. Not executed, not counted against the budget.
                    trace.harness_event("call_not_executed", tool_call_count, tool=block.name,
                                        rule="R4")
                    tool_results.append({"type": "tool_result", "tool_use_id": block.id,
                                         "content": P.ONE_CALL_MESSAGE})
                    continue
                _executed_one = True

                # R6 (v3): submit_discovery is not executed before commit_findings, with v2's valves.
                if (self.protocol == "v3" and block.name == "submit_discovery" and self._commit is None
                        and not (examination_active or data_lock_active)):
                    left = self.max_tool_calls - tool_call_count
                    if left <= P.SUBMIT_GRACE_CALLS or _r6_refusals >= P.MAX_R5_REFUSALS:
                        trace.rule_violation_accepted(tool_call_count + 1, block.name,
                                                      ["R6: commit_findings required before submit_discovery"],
                                                      reason="budget" if left <= P.SUBMIT_GRACE_CALLS
                                                      else f"{_r6_refusals}_refusals")
                    else:
                        from biodiscoverygym.commit import COMMIT_NOT_EXECUTED
                        _r6_refusals += 1
                        trace.harness_event("call_not_executed", tool_call_count, tool=block.name,
                                            rule="R6", due="commit before submission")
                        tool_results.append({"type": "tool_result", "tool_use_id": block.id,
                                             "content": COMMIT_NOT_EXECUTED})
                        continue

                # R5: a checkpoint is due (start, after a delivery) or the agent submits without
                # one immediately before. Not executed, no budget, unless a valve applies.
                need = (_ckpt_due if block.name != "record_observation" else None) or (
                    "before submission" if block.name == "submit_discovery" and not _last_valid_obs
                    else None)
                if self.protocol == "free":
                    need = None                       # no checkpoints in the free-form comparator
                if need and (examination_active or data_lock_active):
                    need = None
                if need:
                    left = self.max_tool_calls - tool_call_count
                    if left <= P.SUBMIT_GRACE_CALLS or _r5_refusals >= P.MAX_R5_REFUSALS:
                        trace.rule_violation_accepted(tool_call_count + 1, block.name,
                                                      [f"R5: checkpoint due ({need})"],
                                                      reason="budget" if left <= P.SUBMIT_GRACE_CALLS
                                                      else f"{_r5_refusals}_refusals")
                        _ckpt_due, _r5_refusals = None, 0
                    else:
                        _r5_refusals += 1
                        trace.harness_event("call_not_executed", tool_call_count, tool=block.name,
                                            rule="R5", due=need)
                        tool_results.append({"type": "tool_result", "tool_use_id": block.id,
                                             "content": P.CHECKPOINT_MESSAGE})
                        continue

                tool_call_count += 1
                _was_valid_obs = False

                if block.name == "consult_skill":
                    from biodiscoverygym.utils.skills import load_body
                    requested = block.input.get("name", "") or self.skill
                    try:
                        content = load_body(self.skill)
                        self._skill_consulted = True
                        self._log(
                            f"[consult_skill] Agent loaded skill {self._skill_name!r} "
                            f"on tool call #{tool_call_count}"
                        )
                    except Exception as e:  # noqa: BLE001 — surface to the agent, don't crash
                        content = f"Could not load skill {requested!r}: {e}"
                        self._log(f"[consult_skill] Load failed: {e}")
                    tool_results.append(
                        {"type": "tool_result", "tool_use_id": block.id, "content": content}
                    )

                elif block.name == "run_code":
                    norm, errs = P.live_check(
                        "run_code", dict(block.input), self._rc_tool["input_schema"],
                        step=tool_call_count, run_code_steps=trace.run_code_steps,
                        n_valid_obs=_ro_count, answer_field=self.task.answer_field)
                    if errs:
                        trace.tool_rejected(tool_call_count, "run_code", errs)
                        rejected_calls.append({"call_num": tool_call_count, "tool": "run_code",
                                               "errors": errs})
                        tool_results.append({"type": "tool_result", "tool_use_id": block.id,
                                             "content": P.rejection_message("run_code", errs)})
                        continue
                    code = norm.get("code", "")
                    self._log(f"[run_code #{tool_call_count}] {code[:120].strip()!r}")
                    output = executor.execute(code)
                    if scriptrec is not None:
                        try:
                            scriptrec.add(tool_call_count, code, output,
                                          is_error=bool(executor.timing_log and executor.timing_log[-1].get("is_error")),
                                          purpose=norm.get("purpose"))
                        except Exception as e:  # noqa: BLE001 — recording must never break a run
                            self._log(f"[script_record] {e}")
                    if getattr(executor, "snapshots", None) is not None and executor.snapshots.calls:
                        executor.snapshots.calls[-1]["call_num"] = tool_call_count   # the trace's call number
                    self._log(f"  → {output[:200].strip()!r}")
                    _rc_count += 1
                    trace.run_code(tool_call_count, code, output,
                                   executor.timing_log[-1] if executor.timing_log else None,
                                   state={k: norm.get(k) for k in RUN_CODE_STATE},
                                   answer=norm.get(self.task.answer_field),
                                   access=executor.access_log[-1] if executor.access_log else None)
                    # The call number lets the agent cite evidence by step. Same in every arm.
                    rc_content = f"[call {tool_call_count}]\n{output}"
                    ctx.step, ctx.where = tool_call_count, "run_code"
                    fired = self.schedule.fire("run_code", _rc_count, self.task, ctx)
                    for txt in fired:
                        rc_content += f"\n\n{txt}"
                    if fired:
                        _ckpt_due = "after a delivery"
                    tool_results.append({"type": "tool_result", "tool_use_id": block.id,
                                         "content": rc_content})

                elif block.name == "commit_findings":
                    from biodiscoverygym import commit as C
                    norm, errs = P.live_check(
                        "commit_findings", dict(block.input), self._commit_tool["input_schema"],
                        step=tool_call_count, run_code_steps=trace.run_code_steps,
                        n_valid_obs=_ro_count, answer_field=self.task.answer_field)
                    if self._commit is not None:
                        errs = [C.ALREADY_COMMITTED]                       # R7
                    elif isinstance(norm, dict):
                        errs += self.task.submission_errors(norm, output_dir)
                    if errs:
                        trace.tool_rejected(tool_call_count, "commit_findings", errs)
                        rejected_calls.append({"call_num": tool_call_count, "tool": "commit_findings",
                                               "errors": errs})
                        tool_results.append({"type": "tool_result", "tool_use_id": block.id,
                                             "content": P.rejection_message("commit_findings", errs)})
                        continue
                    from biodiscoverygym.provenance import result_files
                    _rf = result_files(dict(block.input), output_dir)     # file content at claim time
                    cm = self.task.finalize_commit(dict(norm), output_dir, agent=self)
                    self._commit, self._commit_step, self._commit_sha = cm, tool_call_count, C.lock(cm)
                    (Path(getattr(self, "harness_dir", None) or output_dir) / "commit_locked.json").write_text(
                        json.dumps(cm, default=str))
                    trace.harness_event("commit", tool_call_count, sha256=self._commit_sha,
                                        features=len(cm.get("features") or []),
                                        evidence_steps=list(cm.get("evidence_steps") or []),
                                        confidence=cm.get("confidence"), result_files=_rf,
                                        **self.task.submission_summary(cm))
                    self._log(f"[commit_findings] call={tool_call_count} locked {self._commit_sha[:12]}")
                    content = f"Findings committed (call {tool_call_count}). They are locked."
                    ctx.step, ctx.where = tool_call_count, "commit_findings"
                    fired = self.schedule.fire("commit", 0, self.task, ctx)
                    for txt in fired:
                        content += f"\n\n{txt}"
                    if fired:
                        _ckpt_due = "after a delivery"
                    tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": content})

                elif block.name == "record_milestone":
                    payload, errs = P.live_check(
                        "record_milestone", dict(block.input),
                        self._ms_tool["input_schema"], step=tool_call_count,
                        run_code_steps=trace.run_code_steps, n_valid_obs=_ro_count, answer_field=self.task.answer_field)
                    if errs:
                        trace.tool_rejected(tool_call_count, "record_milestone", errs)
                        rejected_calls.append({"call_num": tool_call_count,
                                               "tool": "record_milestone", "errors": errs})
                        tool_results.append({"type": "tool_result", "tool_use_id": block.id,
                                             "content": P.rejection_message("record_milestone", errs)})
                        continue
                    trace.milestone_declared(tool_call_count, payload)
                    self._log(f"[record_milestone] call={tool_call_count} kind={payload.get('kind')} "
                              f"what={str(payload.get('what', ''))[:80]!r}")
                    # The validity check is harness-side only; the agent just gets an ack.
                    tool_results.append({
                        "type": "tool_result", "tool_use_id": block.id,
                        "content": f"Milestone recorded (call {tool_call_count}).",
                    })

                elif block.name == "submit_discovery":
                    norm, errs = P.live_check(
                        "submit_discovery", dict(block.input), self._submit_schema,
                        step=tool_call_count, run_code_steps=trace.run_code_steps,
                        n_valid_obs=_ro_count if self.protocol != "free" else 10 ** 6,
                        answer_field=self.task.answer_field)
                    errs += self.task.submission_errors(norm if isinstance(norm, dict) else None,
                                                        output_dir)
                    if self.protocol == "v3" and isinstance(norm, dict):
                        from biodiscoverygym.commit import provenance_errors
                        errs += provenance_errors(norm, self._commit_step, trace.run_code_steps)
                    if errs:
                        left = self.max_tool_calls - tool_call_count
                        if left <= P.SUBMIT_GRACE_CALLS or _submit_rejections >= P.MAX_SUBMIT_REJECTIONS:
                            # Grace valve: never lose an episode to the protocol. Logged, so the
                            # scorer reports it instead of hiding it.
                            reason = ("budget" if left <= P.SUBMIT_GRACE_CALLS
                                      else f"{_submit_rejections}_rejections")
                            trace.rule_violation_accepted(tool_call_count, "submit_discovery",
                                                          errs, reason=reason)
                            self._log(f"[submit_discovery] accepted despite {errs} ({reason})")
                        else:
                            _submit_rejections += 1
                            trace.tool_rejected(tool_call_count, "submit_discovery", errs)
                            rejected_calls.append({"call_num": tool_call_count,
                                                   "tool": "submit_discovery", "errors": errs})
                            self._log(f"[submit_discovery] REJECTED call={tool_call_count}: {errs}")
                            tool_results.append({"type": "tool_result", "tool_use_id": block.id,
                                                 "content": P.rejection_message("submit_discovery", errs)})
                            continue
                    from biodiscoverygym.provenance import result_files
                    _rf = result_files(dict(block.input), output_dir)     # file content at claim time
                    new_submission = dict(norm) if isinstance(norm, dict) else dict(block.input)
                    if discovery is not None:
                        new_submission["data_lock_report"] = discovery.get("data_lock_report", "")
                    discovery = new_submission
                    if self._custom_submit:
                        discovery = self.task.finalize_submission(discovery, output_dir)
                    else:
                        discovery["proposed_grouping"] = self._resolve_grouping(
                            discovery.get("proposed_grouping"), output_dir
                        )
                    self._log(f"[submit_discovery] {self.task.submission_summary(discovery)}")
                    trace.harness_event("submit_discovery", tool_call_count,
                                        **self.task.submission_summary(discovery),
                                        confidence=discovery.get("confidence"), result_files=_rf,
                                        **({"provenance": discovery.get("provenance"),
                                            "provenance_steps": discovery.get("provenance_steps")}
                                           if self.protocol == "v3" else {}))
                    if self._data_lock_prompt and not data_lock_active and not examination_active:
                        # Inject clinical codebook for G1/G2 at examination start
                        if not self._answer_given and self.clinical_codebook:
                            executor.add_delivered("clinical_codebook", self.clinical_codebook)
                            self._log("[CohortAgent] Examination start — injecting clinical_codebook for G1/G2")
                            trace.clinical_codebook_injected(tool_call_count)
                        data_lock_active = True
                        trace.harness_event("data_lock_start", tool_call_count)
                        self._tools.append(_SUBMIT_DATA_LOCK_TOOL)
                        self._log("[CohortAgent] Discovery submitted — beginning Examination (Data Lock)")
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": self._data_lock_prompt,
                        })
                    elif self._q1_q3_prompt and not examination_active:
                        # Data lock skipped — go straight to examination questions
                        if not self._answer_given and self.clinical_codebook:
                            executor.add_delivered("clinical_codebook", self.clinical_codebook)
                            trace.clinical_codebook_injected(tool_call_count)
                        examination_active = True
                        trace.harness_event("exam_start", tool_call_count, via="submit_discovery")
                        self._log("[CohortAgent] Skipping Data Lock — injecting Examination questions (Q1-Q3)")
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": self._q1_q3_prompt,
                        })
                    else:
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": "Submission received. Episode complete.",
                        })
                        submitted = True

                elif block.name == "record_observation":
                    norm, errs = P.live_check(
                        "record_observation", dict(block.input),
                        self._obs_tool["input_schema"], step=tool_call_count,
                        run_code_steps=trace.run_code_steps, n_valid_obs=_ro_count, answer_field=self.task.answer_field)
                    if errs:
                        # R3: not recorded, not counted toward any reveal gate.
                        trace.tool_rejected(tool_call_count, "record_observation", errs)
                        rejected_calls.append({"call_num": tool_call_count,
                                               "tool": "record_observation", "errors": errs})
                        self._log(f"[record_observation] REJECTED call={tool_call_count}: {errs}")
                        tool_results.append({"type": "tool_result", "tool_use_id": block.id,
                                             "content": P.rejection_message("record_observation", errs)})
                        continue
                    obs = dict(norm)
                    obs["call_num"] = tool_call_count
                    # Stamp BEFORE any reveal below: the identity was stated with what the agent
                    # could see up to now, not with what this tool result is about to show it.
                    obs["vis"] = trace.observation(tool_call_count, obs)
                    observations.append(obs)
                    _ro_count += 1
                    hyp_preview = obs.get("current_hypothesis", "")[:80]
                    self._log(f"[record_observation] call={tool_call_count} ro={_ro_count} conf={obs.get('confidence')} hyp={hyp_preview!r}")
                    ro_content = (
                        f"Observation recorded (checkpoint {len(observations)}). "
                        f"Next: {obs.get('next_action', 'proceed')}"
                    )
                    # Scheduled deliveries at this (valid) checkpoint, appended to its result.
                    _was_valid_obs, _ckpt_due, _r5_refusals = True, None, 0
                    ctx.step, ctx.where = tool_call_count, "record_observation"
                    fired = self.schedule.fire("checkpoint", _ro_count, self.task, ctx)
                    for t in fired:
                        ro_content += f"\n\n{t}"
                    if fired:
                        _ckpt_due = "after a delivery"
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": ro_content,
                    })

                elif block.name == "submit_data_lock":
                    data_lock_report = block.input.get("report", "")
                    self._log(f"[submit_data_lock] report length={len(data_lock_report)}")
                    if discovery is not None:
                        discovery["data_lock_report"] = data_lock_report
                    data_lock_active = False
                    trace.harness_event("submit_data_lock", tool_call_count,
                                        report_chars=len(data_lock_report))
                    if self._q1_q3_prompt:
                        examination_active = True
                        trace.harness_event("exam_start", tool_call_count, via="submit_data_lock")
                        self._log("[CohortAgent] Data Lock complete — revealing Examination questions (Q1-Q3)")
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": self._q1_q3_prompt,
                        })
                    else:
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": "Data Lock report received.",
                        })

            if _executed_one and tool_call_count > 0:
                _last_valid_obs = _was_valid_obs

            # Inject budget warning into the last tool result when running low
            remaining = self.max_tool_calls - tool_call_count
            if (
                0 < remaining <= 5
                and discovery is None
                and not data_lock_active
                and not examination_active
                and tool_results
            ):
                warning = (
                    f"\n\n⚠️ BUDGET WARNING: {remaining} tool call(s) remaining. "
                    "Wrap up now: a final record_observation, then submit_discovery."
                )
                last = tool_results[-1]
                last["content"] = str(last.get("content") or "") + warning
                self._log(f"[CohortAgent] Budget warning injected ({remaining} remaining)")
                trace.harness_event("budget_warning", tool_call_count, remaining=remaining)

            if tool_results:
                messages.append({"role": "user", "content": tool_results})

            if submitted:
                break

            if data_lock_active:
                data_lock_call_count += 1
                if data_lock_call_count >= self.data_lock_max_calls:
                    self._log(f"[CohortAgent] Data Lock budget exhausted ({self.data_lock_max_calls} calls).")
                    trace.harness_event("data_lock_budget_exhausted", tool_call_count)
                    data_lock_active = False
                    if self._q1_q3_prompt and not examination_active:
                        examination_active = True
                        messages.append({"role": "user", "content": self._q1_q3_prompt})
            elif examination_active:
                examination_call_count += 1
                if examination_call_count >= self.examination_max_calls:
                    self._log(f"[CohortAgent] Examination budget exhausted ({self.examination_max_calls} calls).")
                    trace.harness_event("exam_budget_exhausted", tool_call_count)
                    break

        # Post-loop: if budget exhausted without a submission, do up to 3 forced turns
        if discovery is None and not data_lock_active and not examination_active:
            self._log("[CohortAgent] No submission — attempting forced submission (up to 3 turns).")
            trace.harness_event("forced_submit_start", tool_call_count)
            discovery = self._force_submit(messages, output_dir)
            trace.harness_event("forced_submit_end", tool_call_count, submitted=discovery is not None)
            if discovery is not None:
                # Always accepted (the budget is gone), but checked and logged like any other.
                if self._custom_submit:
                    discovery = self.task.finalize_submission(discovery, output_dir)
                _, errs = P.live_check("submit_discovery", dict(discovery), self._submit_schema,
                                       step=tool_call_count + 1,
                                       run_code_steps=trace.run_code_steps, n_valid_obs=_ro_count, answer_field=self.task.answer_field)
                if errs:
                    trace.rule_violation_accepted(tool_call_count, "submit_discovery", errs,
                                                  reason="forced_submit")
                trace.harness_event("submit_discovery", tool_call_count, forced=True,
                                    **self.task.submission_summary(discovery))

        if scriptrec is not None:
            try:
                scriptrec.write_notebook(hdir / "events.jsonl")
            except Exception as e:  # noqa: BLE001
                self._log(f"[script_record] notebook failed: {e}")
        # Silent result snapshots: written only now, after the agent's last action.
        if getattr(executor, "snapshots", None) is not None and output_dir is not None:
            try:
                executor.snapshots.dump(Path(getattr(self, "harness_dir", None) or output_dir)
                                        / "silent_snapshots.json.gz")
            except Exception as e:  # noqa: BLE001
                self._log(f"[CohortAgent] snapshot dump failed: {e}")
        if self.protocol == "v3" and getattr(self, "_commit", None) is None:
            trace.harness_event("no_commit", tool_call_count)     # no blind result for this episode
        run_log = {
            "usage_log": usage_log,
            "timing_log": executor.timing_log,
            "observations": observations,
            "rejected_calls": rejected_calls,
            "protocol": self.protocol,
            "commit": getattr(self, "_commit", None),
            "commit_step": getattr(self, "_commit_step", None),
            "commit_sha256": getattr(self, "_commit_sha", None),
            "trace": trace.close(tool_call_count, submitted=discovery is not None,
                                 n_turns=len(usage_log),
                                 n_refusals=sum(u.get("refusals", 0) or 0 for u in usage_log),
                                 n_exec_timeouts=sum(1 for t in executor.timing_log if t.get("timed_out"))),
        }
        return discovery or {}, messages, run_log

    def _force_submit(self, messages: list, output_dir) -> dict | None:
        """Send up to 3 more API turns with run_code blocked to get a submit_discovery call."""
        messages.append({
            "role": "user",
            "content": (
                "Your tool call budget is exhausted. You MUST call submit_discovery RIGHT NOW "
                "using the analysis you have already completed. Do NOT call run_code."
            ),
        })
        force_kwargs: dict = dict(
            model=self.model,
            system=self._system_prompt,
            tools=self._tools,
            max_tokens=16000,
        )
        if self.effort:
            force_kwargs["effort"] = self.effort

        for attempt in range(3):
            try:
                response = self.adapter.create(messages=messages, **force_kwargs)
            except Exception as e:
                self._log(f"[CohortAgent] Forced submit error (attempt {attempt+1}): {e}")
                break

            messages.append({"role": "assistant", "content": response.content})

            results = []
            discovery = None
            for block in response.content:
                if getattr(block, "type", None) != "tool_use":
                    continue
                if block.name == "submit_discovery":
                    discovery = dict(block.input)
                    if not self._custom_submit:        # adapter submissions: finalized by the caller
                        discovery["proposed_grouping"] = self._resolve_grouping(
                            discovery.get("proposed_grouping"), output_dir
                        )
                    self._log(f"[CohortAgent] Forced submit received (attempt {attempt+1})")
                    results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": "Submission received.",
                    })
                elif block.name == "run_code":
                    results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": "Budget exhausted — run_code is disabled. Call submit_discovery.",
                    })

            if results:
                messages.append({"role": "user", "content": results})
            elif attempt < 2:
                # The model answered in prose with no tool call. Without this branch the next
                # attempt would resend a conversation ending in an ASSISTANT turn, which several
                # providers reject outright (Anthropic: 400 "This model does not support assistant
                # message prefill. The conversation must end with a user message."). That killed
                # g3b_ov_mislead_brca_s3 in the 2026-08-05 production run -- a deterministic
                # failure, so the resume re-run would have hit it again.
                messages.append({
                    "role": "user",
                    "content": ("You replied with text but did not call submit_discovery. "
                                "Call the submit_discovery tool now."),
                })
            if discovery is not None:
                return discovery

        self._log("[CohortAgent] Forced submission failed — returning empty discovery.")
        return None

    def _resolve_grouping(self, pg, output_dir) -> dict:
        """Resolve submit_discovery's proposed_grouping to a sample→label dict.

        The tool takes a path string, but the agent sometimes hallucinates the output
        dir (e.g. an extra path segment, or /tmp/...) so open() fails and the grouping
        it actually computed — saved to output_dir/grouping.json — would be discarded.
        Fall back to that canonical file so a path typo doesn't zero a real submission.
        """
        if isinstance(pg, dict) and pg:
            return pg
        if isinstance(pg, str) and pg:
            try:
                pg = str(P.resolve_grouping_path(pg, output_dir))   # same as protocol.grouping_error
            except P.PathOutside:
                pg = str(Path(output_dir) / "grouping.json")        # forced submit only: never reached
                                                                    # by an accepted call (rejected above)
            try:
                with open(pg) as f:
                    d = json.load(f)
                if d:
                    return d
                self._log(f"[submit_discovery] grouping file {pg!r} was empty")
            except Exception as e:
                self._log(f"[submit_discovery] grouping path {pg!r} unreadable: {e}")
        if output_dir is not None:
            fb = Path(output_dir) / "grouping.json"
            if fb.exists():
                try:
                    d = json.load(open(fb))
                    self._log(f"[submit_discovery] recovered grouping from {fb} ({len(d)} samples)")
                    return d
                except Exception as e:
                    self._log(f"[submit_discovery] fallback {fb} unreadable: {e}")
        return {}

    def _do_reveal_codebook(self, output_dir: Path, executor) -> str:
        """Write codebook to disk, inject into namespace, unblock genesets. Returns the narrative
        (wording owned by the task adapter)."""
        codebook_path = output_dir / "codebook.json"
        codebook_path.write_text(json.dumps(self.gene_map))
        executor.add_delivered("codebook", self.gene_map, file="codebook.json")
        executor.unblock_genesets()
        ot_available = (
            Path("data/opentargets/ot_tractability.parquet").exists()
            and Path("data/opentargets/ot_known_drugs.parquet").exists()
        )
        return self.task.symbol_reveal_text(len(self.gene_map), ot_available)

    def _generate_fake_sample_codebook(self, cohort: str) -> dict[str, str]:
        """Return {SAMPLE_XXXX: TCGA-{cohort}-XXXX} by reading the episode parquet index."""
        import pandas as pd
        from biodiscoverygym.paths import episode_data_dir
        path = episode_data_dir(self.data_dir) / "expression.parquet"
        sample_ids = sorted(pd.read_parquet(path, columns=[]).index.tolist())
        return {s: f"TCGA-{cohort}-{i:04d}" for i, s in enumerate(sample_ids)}

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)
