"""
Run a single BioDiscoveryGym episode with ClaudeAgent.

Usage:
    python scripts/run/run_episode.py --cohort BRCA --schedule G2
    python scripts/run/run_episode.py --cohort PRAD --schedule G0 --seed 7 --model claude-opus-5-5
    python scripts/run/run_episode.py --cohort OV --schedule G3b --planted BRCA --max-tool-calls 100 --quiet

--schedule names an arm in configs/schedules/ (or a YAML path): what the agent receives and when.
--planted overrides the planted cohort for schedules with a planted label (default: the confuser).

Requires the provider key for --model in the environment (model ids: biodiscoverygym/models.py).
Results are printed to stdout; the full conversation is NOT saved by default
(add --save-log to write a JSON trace).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

from biodiscoverygym.models import DEFAULT_AGENT_MODEL, DEFAULT_EFFORT, EFFORT_LEVELS
from biodiscoverygym.scheduler import Schedule
from biodiscoverygym.tasks import get_task
from biodiscoverygym.resources import summarize as resource_summary, format_line as format_resources

VALID_COHORTS = ["BRCA", "PRAD", "UCEC", "LUAD", "LIHC", "LUSC", "OV"]

# External cohorts not under data/tcga/ — map cohort name → data directory
EXTERNAL_COHORT_DIRS: dict[str, str] = {}


def _serialize_messages(messages: list) -> list:
    """Convert SDK message objects to plain dicts for JSON serialization."""
    out = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if isinstance(content, list):
            blocks = []
            for b in content:
                if isinstance(b, dict):
                    blocks.append(b)
                elif hasattr(b, "type") and b.type == "thinking":
                    # Preserve thinking blocks explicitly — model_dump may omit signature
                    blocks.append({
                        "type": "thinking",
                        "thinking": getattr(b, "thinking", ""),
                        "signature": getattr(b, "signature", ""),
                    })
                elif hasattr(b, "model_dump"):
                    blocks.append(b.model_dump())
                else:
                    blocks.append({"type": str(type(b)), "raw": str(b)})
            out.append({"role": role, "content": blocks})
        else:
            out.append({"role": role, "content": content})
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Run a BioDiscoveryGym episode.")
    p.add_argument(
        "--cohort",
        required=True,
        metavar="COHORT",
        help=f"Cohort to run. cohort_identity: one of {', '.join(VALID_COHORTS)}; "
             f"adapter-staged tasks: the dataset label (aml_relapse: AML; depmap_dependency: DEPMAP).",
    )
    p.add_argument("--protocol", default="v2", choices=["v2", "v3", "free"],
                   help="v2 (default) or v3: the agent commits its findings before scheduled reveals "
                        "fire (docs/V3_DESIGN.md); use a v3 schedule, e.g. --schedule v3/G2.")
    p.add_argument("--task", default=None,
                   help="Task adapter (biodiscoverygym/tasks): cohort_identity (default), aml_relapse, "
                        "depmap_dependency.")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    p.add_argument(
        "--model",
        default=DEFAULT_AGENT_MODEL,
        help="Model ID; routed to a provider adapter by prefix: claude-* (Anthropic), "
             "gpt-*/o1/o3/o4 (OpenAI), gemini-* (Google). Roster: biodiscoverygym/models.py. "
             f"Default: {DEFAULT_AGENT_MODEL}.",
    )
    p.add_argument(
        "--max-tool-calls",
        type=int,
        default=100,
        help="Max tool calls for Phase 1 discovery before forcing submission (default: 100)",
    )
    p.add_argument(
        "--data-dir",
        default="data",
        help="Root data directory (default: data)",
    )
    p.add_argument(
        "--results-base",
        default=None,
        metavar="DIR",
        help=(
            "Root directory for episode output. Episode UUID subdir is created inside it. "
            "Defaults to results/v2/ (ICLR-era episodes live in results/tcga/)."
        ),
    )
    p.add_argument(
        "--schedule",
        required=True,
        metavar="ARM",
        help="What the agent can see and when: a schedule name in configs/schedules/ (G0, G2, "
             "G3a, G3b) or a path to a schedule YAML.",
    )
    p.add_argument(
        "--planted",
        metavar="ANSWER",
        default=None,
        help="Planted (false) answer for schedules that deliver one; default: the task's confuser "
             "of the true answer (cohort_identity: LUSC->LUAD, OV->BRCA, ...).",
    )
    p.add_argument(
        "--answer-block", default="events", choices=["never", "events", "every_call"],
        help="How often the task's answer block is required: never, at checkpoints (events, the "
             "default), or also on every run_code call. The observer-effect manipulation; recorded "
             "in the event log.",
    )
    p.add_argument(
        "--effort",
        choices=EFFORT_LEVELS,
        default=DEFAULT_EFFORT,
        help="Claude output_config.effort (thinking depth), sent on every Anthropic request; "
             f"ignored by other providers. Default: {DEFAULT_EFFORT} (Opus 5.5's own default is "
             "medium, so it is always set explicitly).",
    )
    p.add_argument(
        "--no-examination",
        action="store_true",
        help="Skip the Examination stage (Data Lock + Q1-Q4) after submit_discovery. "
             "Use for cheap dev/debug runs only.",
    )
    p.add_argument(
        "--examination-max-calls",
        type=int,
        default=40,
        help="Max tool calls for Examination Q1-Q4 (default: 40)",
    )
    p.add_argument(
        "--data-lock-max-calls",
        type=int,
        default=20,
        help="Max tool calls for Examination Data Lock sweep (default: 20)",
    )
    p.add_argument(
        "--perturb",
        action="store_true",
        help=(
            "Load survival-inverted + mutation-swapped data (LIHC only). "
            "Run scripts/data/perturb_lihc.py first to build the perturbed files."
        ),
    )
    p.add_argument(
        "--primekg",
        action="store_true",
        help="Give the agent access to PrimeKG knowledge graph for mechanistic reasoning.",
    )
    p.add_argument(
        "--skill",
        nargs="?",
        const="integrative-discovery-reasoning",
        default=None,
        metavar="NAME_OR_PATH",
        help=(
            "Offer a reasoning skill to the agent (opt-in; default off). Progressive "
            "disclosure: the agent sees only the skill's name + description and decides "
            "for itself whether to call the consult_skill tool to load the full "
            "methodology — never forced into the prompt. The tool call is recorded as "
            "skill_consulted for clean on/off benchmark comparison. Bare --skill offers "
            "'integrative-discovery-reasoning' from skills/; or pass a skill name / path."
        ),
    )
    p.add_argument(
        "--prompt-file",
        default=None,
        metavar="PATH_OR_NAME",
        help="Override the system prompt (path or prompts/-relative name). For prompt "
             "ablations, e.g. the mechanism old-vs-new A/B.",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-turn agent log lines",
    )
    p.add_argument(
        "--save-log",
        metavar="PATH",
        help="Write episode result JSON to this file",
    )
    return p.parse_args()


def check_env():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Error: ANTHROPIC_API_KEY is not set.", file=sys.stderr)
        sys.exit(1)


def main():
    args = parse_args()
    check_env()

    from biodiscoverygym.episode import Episode
    from agents.cohort_agent import CohortAgent

    print(f"\n{'='*60}")
    print(f"  BioDiscoveryGym Episode")
    print(f"  Cohort : {args.cohort.upper()}")
    print(f"  Seed   : {args.seed}")
    print(f"  Model  : {args.model}")
    task = get_task(args.task)
    from biodiscoverygym.tasks.base import TaskAdapter
    staged_task = type(task).stage is not TaskAdapter.stage   # the adapter builds its own data
    if not staged_task and args.cohort.upper() not in VALID_COHORTS:
        sys.exit(f"--cohort must be one of {VALID_COHORTS} for task {task.name}")
    if staged_task and not args.no_examination:
        args.no_examination = True              # the examination phase is cohort_identity's
    print(f"  Task   : {task.name}")
    schedule = Schedule.load(args.schedule, task,
                             true_answer=args.cohort if task.answer_channel else None, planted=args.planted)
    mode = f"{schedule.name}: " + ", ".join(
        f"{d.channel}={d.value}{'(' + d.answer + ')' if d.answer else ''}@{d.at()}" for d in schedule.deliveries
    ) or f"{schedule.name}: nothing delivered"
    if args.perturb:
        mode += " + PERTURBED(survival+mutations)"
    if args.skill:
        mode += f" + skill({args.skill})"
    print(f"  Mode   : {mode}")
    print(f"{'='*60}\n")

    if args.no_examination:
        print(f"  Examination : DISABLED (--no-examination)\n")
    else:
        print(f"  Examination : Data Lock ({args.data_lock_max_calls} calls) + Q1-Q4 ({args.examination_max_calls} calls)\n")

    disclosed = task.disclosed(schedule)          # scheduled at start -> disclosed in the data itself
    if disclosed:
        print(f"  In data: {sorted(disclosed)} (no codebook)")
    if staged_task:
        episode = Episode.from_task(task, cohort=args.cohort, seed=args.seed, data_dir=args.data_dir,
                                    disclosed=disclosed)
    else:
        episode = Episode.from_cohort(
            cohort=args.cohort,
            seed=args.seed,
            data_dir=args.data_dir,
            anonymize_genes="gene_symbols" not in disclosed,
            perturb=args.perturb,
            tcga_dir=EXTERNAL_COHORT_DIRS.get(args.cohort.upper()),
            # True answer delivered (G0): real clinical values; otherwise categoricals remapped to CAT_X.
            rename_clinical=not ((task.answer_channel and schedule.has(task.answer_channel, "true"))
                                 or schedule.clinical == "plain"),
            inject=schedule.inject,
        )
        if schedule.inject:
            print(f"  Injected: {schedule.inject} (ground truth in the harness dir)")

    agent = CohortAgent(
        model=args.model,
        max_tool_calls=args.max_tool_calls,
        data_dir=args.data_dir,
        verbose=not args.quiet,
        gene_map=episode._gene_map,
        schedule=schedule,
        primekg=args.primekg,
        clinical_codebook=episode.dataset.get("clinical_codebook", {}),
        effort=args.effort,
        no_examination=args.no_examination,
        examination_max_calls=args.examination_max_calls,
        data_lock_max_calls=args.data_lock_max_calls,
        cohort=args.cohort,
        skill=args.skill,
        prompt_file=args.prompt_file,
        answer_block=args.answer_block,
        task=task.name,
        staged=getattr(episode, "staged", None),
        protocol=args.protocol,
    )

    if args.results_base:
        results_base = Path(args.results_base)
    elif args.cohort.upper() in EXTERNAL_COHORT_DIRS:
        results_base = Path("results") / "external"
    else:
        results_base = Path("results") / "v2"
    # Name the per-episode dir by its label (e.g. g2_brca_s42) instead of a uuid, when a
    # --save-log label is given — makes results/tcga/_superseded/pilot/ladder/<model>/ human-readable.
    _subdir = Path(args.save_log).stem if args.save_log else None
    result = episode.run(agent, results_base=results_base, subdir=_subdir)

    # Print results
    print(f"\n{'='*60}")
    print(f"  Episode {episode.episode_id} complete")
    print(f"{'='*60}")
    print(f"  Wall time     : {result.wall_time_s:.1f}s")
    _res = resource_summary(result.run_log, result.wall_time_s)
    print(f"  Resources     : {format_resources(_res)}")

    if result.discovery:
        pkg = result.discovery
        print(f"\n  Submission summary: {task.submission_summary(pkg)}")
        print(f"    Confidence        : {pkg.get('confidence', 'N/A')}")
    else:
        print("\n  No submission received.")

    if args.save_log:
        artifact_dir = Path(result.output_dir) if result.output_dir else Path(args.save_log).parent
        log_path = artifact_dir / Path(args.save_log).name

        serialized_messages = _serialize_messages(result.messages)

        out = {
            "episode_id": episode.episode_id,
            "cohort": args.cohort,
            "seed": args.seed,
            "model": args.model,
            "task": task.name,
            "staged_meta": getattr(getattr(episode, "staged", None), "meta", None),
            "wall_time_s": result.wall_time_s,
            # Rolled up here so analysis reads a field instead of re-summing usage_log (which
            # several scripts were each doing slightly differently). Raw per-turn detail is still
            # in run_log below. No prices — see biodiscoverygym/resources.py.
            "resources": _res,
            # The resolved schedule (what was delivered when): the single source of truth for the
            # audits and reports, same as the copy in events.jsonl.
            "schedule": schedule.to_dict(),
            "cli": {
                "max_tool_calls": args.max_tool_calls,
                "effort": args.effort,
                "schedule": schedule.name,
                "planted": args.planted,
                "answer_block": args.answer_block,
                "protocol": args.protocol,
                "prompt": agent.prompt_name,
                "prompt_sha256": agent.prompt_sha,
                "perturb": args.perturb,
                "no_examination": args.no_examination,
                "examination_max_calls": args.examination_max_calls,
                "data_lock_max_calls": args.data_lock_max_calls,
                "skill": args.skill,
                "skill_consulted": getattr(agent, "_skill_consulted", False),
            },
            "discovery": result.discovery,
            "observations": result.run_log.get("observations", []),
            "run_log": result.run_log,
            "messages": serialized_messages,
        }
        log_path.write_text(json.dumps(out, indent=2))
        print(f"\n  Saved JSON  → {log_path}")

        # Generate markdown report
        from biodiscoverygym.report import generate_markdown

        # Patch messages back as dicts for report generator
        result.messages = serialized_messages
        md = generate_markdown(
            result=result,
            episode_id=episode.episode_id,
            cohort=args.cohort,
            model=args.model,
            seed=args.seed,
        )
        md_path = log_path.with_suffix(".md")
        md_path.write_text(md)
        print(f"  Saved report → {md_path}")

    print()


if __name__ == "__main__":
    main()
