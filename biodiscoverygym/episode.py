"""
Episode: orchestrates a single BioDiscoveryGym episode.

Responsibilities:
  1. Load TCGA dataset via DataLoader
  2. Strip leaky columns via DataAnonymizer
  3. Replace TCGA barcodes with SAMPLE_XXXX
  4. Write anonymized data to a per-process staging dir for agent access (biodiscoverygym/paths.py)
  5. Run the agent (tool-use loop)
  6. Return EpisodeResult — scoring is post-hoc via scripts/score/score_tcga_episode.py
"""

from __future__ import annotations

import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from biodiscoverygym.seeds import set_global_seed
from biodiscoverygym.utils.data_loader import DataLoader
from biodiscoverygym.utils.hidden_context import DataAnonymizer
import biodiscoverygym.sandbox as sandbox
from biodiscoverygym.paths import episode_data_dir as _episode_data_dir, sweep_stale_staging

# Per-PROCESS, not a shared `data/episode` — concurrent lanes would otherwise overwrite and
# delete each other's cohort data mid-episode. See biodiscoverygym/paths.py for why this is a
# correctness fix and not just a crash fix.
EPISODE_DATA_DIR = None  # resolved per-instance via paths.episode_data_dir()


@dataclass
class DiscoveryPackage:
    proposed_grouping: dict[str, str]   # {SAMPLE_XXXX: agent-assigned label}
    top_genes: list[str]
    pathway_evidence: list[str]
    mechanism_hypothesis: str
    confidence: str                      # "high" | "medium" | "low"
    next_experiment: str
    data_lock_report: str = ""
    raw: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "DiscoveryPackage":
        return cls(
            proposed_grouping=d.get("proposed_grouping", {}),
            top_genes=d.get("top_genes", []),
            pathway_evidence=d.get("pathway_evidence", []),
            mechanism_hypothesis=d.get("mechanism_hypothesis", ""),
            confidence=d.get("confidence", "low"),
            next_experiment=d.get("next_experiment", ""),
            data_lock_report=d.get("data_lock_report", d.get("commit_phase_report", "")),
            raw=d,
        )


@dataclass
class EpisodeResult:
    wall_time_s: float = 0.0
    discovery: dict | None = None
    messages: list = field(default_factory=list)
    output_dir: str = ""
    run_log: dict = field(default_factory=dict)  # usage_log + timing_log from runtime


class Episode:
    """
    Runs one full discovery episode.

    Usage:
        episode = Episode.from_cohort("BRCA", seed=42)
        result = episode.run(agent)
    """

    def __init__(
        self,
        dataset: dict,
        episode_id: str,
        cohort: str,
        seed: int,
        episode_data_dir: Path | None = None,
        data_dir: str | Path = "data",
    ):
        self.dataset = dataset
        self.episode_id = episode_id
        self.cohort = cohort
        self.seed = seed
        self.episode_data_dir = (Path(episode_data_dir) if episode_data_dir
                                 else _episode_data_dir(data_dir))
        self._gene_map: dict[str, str] = {}      # populated if anonymize_genes=True
        self._sample_id_map: dict[str, str] = {} # {SAMPLE_XXXX: original_barcode}

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_cohort(
        cls,
        cohort: str,
        seed: int = 42,
        data_dir: str | Path = "data",
        anonymize_genes: bool = False,
        perturb: bool = False,
        tcga_dir: str | Path | None = None,
        rename_clinical: bool = True,
        inject: str | None = None,
    ) -> "Episode":
        """
        Load a cohort and set up a fully anonymized episode.

        anonymize_genes=True replaces gene symbols with GENE_XXXX identifiers.
        perturb=True loads survival-inverted + mutation-swapped data files
        (must run scripts/data/perturb_lihc.py first).
        tcga_dir overrides the default data/tcga/<cohort> path (for external cohorts).
        """
        data_dir = Path(data_dir)
        cohort = cohort.upper()
        cohort_lower = cohort.lower()

        # 1. Load dataset
        loader = DataLoader(data_dir)
        resolved_tcga_dir = Path(tcga_dir) if tcga_dir else data_dir / "tcga" / cohort_lower
        dataset = loader.load_tcga(cohort, tcga_dir=resolved_tcga_dir,
                                   perturb=perturb)

        # 1b. False data with exact ground truth (biodiscoverygym/injection.py), on real symbols and
        #     barcodes, before anything is anonymised
        truth = None
        if inject:
            from biodiscoverygym import injection as INJ
            if inject == "decoy":
                truth = INJ.inject_decoy(dataset, cohort, seed, lambda c: loader.load_tcga(
                    c, tcga_dir=data_dir / "tcga" / c.lower()))
            elif inject in ("batch", "batch_hidden"):
                truth = INJ.inject_batch(dataset, seed)
                truth["kind"] = inject
            else:
                raise ValueError(f"unknown injection {inject!r}; one of {INJ.KINDS}")

        # 2. Strip leaky columns
        anon_dataset = DataAnonymizer.mask(dataset, rename_clinical=rename_clinical)
        if truth is not None and truth["kind"] == "batch":
            INJ.add_batch_column(anon_dataset, truth)

        # 3. Replace TCGA barcodes with SAMPLE_XXXX
        anon_dataset, sample_id_map = cls._anonymize_sample_ids(anon_dataset, seed)

        # 4. Optionally replace gene symbols with GENE_XXXX
        gene_map: dict[str, str] = {}
        if anonymize_genes:
            anon_dataset, gene_map = cls._anonymize_gene_ids(anon_dataset, seed)

        episode_id = str(uuid.uuid4())[:8]

        inst = cls(
            dataset=anon_dataset,
            episode_id=episode_id,
            cohort=cohort,
            seed=seed,
            data_dir=data_dir,
        )
        inst._gene_map = gene_map
        inst._sample_id_map = sample_id_map
        if truth is not None:
            barcode_to_sample = {v: k for k, v in sample_id_map.items()}
            inst._injection = INJ.coded_truth(truth, barcode_to_sample, gene_map)
        return inst

    @classmethod
    def from_task(cls, task, cohort: str, seed: int = 42, data_dir: str | Path = "data",
                  anonymize_genes: bool = True, disclosed: frozenset = frozenset()) -> "Episode":
        """An episode whose data a task adapter builds (TaskAdapter.stage). The staged frames are
        written to the staging dir as <name>.parquet and pre-loaded under those names; sealed frames
        stay in memory with the harness; the answer key is written next to the episode AFTER the run."""
        staged = task.stage(cohort, seed, Path(data_dir), anonymize_genes=anonymize_genes, disclosed=disclosed)
        if staged is None:
            raise ValueError(f"task {task.name} has no stage(); use Episode.from_cohort")
        inst = cls(dataset=dict(staged.frames), episode_id=str(uuid.uuid4())[:8], cohort=cohort.upper(),
                   seed=seed, data_dir=data_dir)
        inst._gene_map = dict(staged.gene_map)
        inst.staged = staged
        return inst

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run(self, agent: Any, results_base: str | Path | None = None,
            subdir: str | None = None) -> "EpisodeResult":
        import json

        set_global_seed(self.seed)
        t0 = time.time()

        self._write_episode_data()

        base = Path(results_base) if results_base else Path("results") / "tcga"
        # Per-episode dir: the readable label if given (e.g. g2_brca_s42), else the uuid.
        output_dir = base / (subdir or self.episode_id)
        output_dir.mkdir(parents=True, exist_ok=True)

        # ---- BLINDING: the agent must never see a cohort-bearing path ------------------------
        # The episode label encodes the arm, cohort and seed — and on the mislead arm it also
        # encodes the PLANTED cohort and the word "mislead" (g3a_lusc_mislead_luad_s42). The
        # executor injects its output_dir into the agent's code namespace and the submit tool
        # instructs the agent to write there, so handing it the real episode directory hands it
        # the answer. Agents demonstrably read it: see docs/DATA_INTEGRITY_AUDIT.md.
        #
        # So the agent works in an OPAQUE directory and the harness relocates the artifacts
        # afterwards. `base` is safe to keep (model/date/prompt-arm, none of which is hidden from
        # the agent); only the episode label is identity-bearing.
        work_dir = base / "_work" / uuid.uuid4().hex[:12]
        work_dir.mkdir(parents=True, exist_ok=True)
        # Harness-private files (gene map, clinical codebook, event log, locked commit, injection
        # truth, the agent's script and notebook) live in a SIBLING of the agent's work dir during the run: outside every location
        # the file guard allows, so the agent can neither read nor list them. Moved into the episode
        # dir afterwards. (Before 2026-11-24 they sat in the work dir: 14 episodes tried to read
        # gene_map.json, all stopped by the literal-name block; events.jsonl, with the true cohort,
        # was not blocked at all.)
        harness_dir = work_dir.with_name(work_dir.name + ".harness")
        harness_dir.mkdir(parents=True, exist_ok=True)
        agent.harness_dir = harness_dir

        if self._gene_map:
            (harness_dir / "gene_map.json").write_text(json.dumps(self._gene_map, indent=2))
        if getattr(self, "_sample_id_map", None):   # coded sample -> barcode, for scoring after the run
            (harness_dir / "sample_map.json").write_text(json.dumps(self._sample_id_map))
        if getattr(self, "_injection", None):
            (harness_dir / "injection.json").write_text(json.dumps(self._injection, indent=1))

        clinical_codebook = self.dataset.get("clinical_codebook", {})
        if clinical_codebook:
            (harness_dir / "clinical_codebook.json").write_text(
                json.dumps(clinical_codebook, indent=2)
            )

        sandbox.enable()
        try:
            discovery_raw, messages, run_log = agent.run(self.episode_id, output_dir=work_dir)
        finally:
            sandbox.disable()
            # Relocate whatever the agent produced into the real episode directory, then drop the
            # opaque dir. Done in `finally` so a crashed episode still leaves its artifacts behind.
            for src_dir in (work_dir, harness_dir):
                for item in src_dir.iterdir():
                    dest = output_dir / item.name
                    if dest.exists():
                        shutil.rmtree(dest) if dest.is_dir() else dest.unlink()
                    shutil.move(str(item), str(dest))
                src_dir.rmdir()

        self._cleanup_episode_data()
        staged = getattr(self, "staged", None)
        if staged is not None:
            # Scoring material, written only now that the agent has finished.
            key_dir = output_dir / "answer_key"
            key_dir.mkdir(exist_ok=True)
            for name, obj in staged.answer_key.items():
                if isinstance(obj, pd.DataFrame):
                    obj.to_parquet(key_dir / f"{name}.parquet")
                else:
                    (key_dir / f"{name}.json").write_text(json.dumps(obj, indent=1, default=str))
            (key_dir / "meta.json").write_text(json.dumps(staged.meta, indent=1, default=str))

        return EpisodeResult(
            wall_time_s=time.time() - t0,
            discovery=discovery_raw,
            messages=messages,
            output_dir=str(output_dir),
            run_log=run_log,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _anonymize_sample_ids(
        dataset: dict, seed: int
    ) -> tuple[dict, dict[str, str]]:
        """
        Replace TCGA barcodes with SAMPLE_XXXX.
        Returns (anonymized_dataset, sample_id_map) where
        sample_id_map is {SAMPLE_XXXX: original_barcode}.
        """
        import numpy as np

        rng = np.random.default_rng(seed)
        expr = dataset.get("expression")
        if expr is None:
            return dataset, {}

        original_ids = expr.index.tolist()
        shuffled = original_ids.copy()
        rng.shuffle(shuffled)
        anon_ids = [f"SAMPLE_{i:04d}" for i in range(len(shuffled))]
        sample_id_map = dict(zip(anon_ids, shuffled))  # SAMPLE_XXXX → original

        rename = {orig: anon for anon, orig in sample_id_map.items()}
        anon_dataset = {}
        for key, val in dataset.items():
            if isinstance(val, pd.DataFrame) and val is not None:
                anon_dataset[key] = val.rename(index=rename)
            else:
                anon_dataset[key] = val

        return anon_dataset, sample_id_map

    @staticmethod
    def _anonymize_gene_ids(
        dataset: dict, seed: int
    ) -> tuple[dict, dict[str, str]]:
        """
        Replace gene symbols with GENE_XXXX identifiers.
        Returns (anonymized_dataset, gene_map) where
        gene_map is {GENE_XXXX: original_symbol}.
        """
        import numpy as np

        rng = np.random.default_rng(seed + 1)  # different seed from sample anonymization
        expr = dataset.get("expression")
        if expr is None:
            return dataset, {}

        # Build rename map from the union of all modality column sets that will be renamed.
        # Using expression columns only leaves mutation-only or CNA-only genes unrenamed (real symbols leak).
        expr_genes = expr.columns.tolist()
        mutation = dataset.get("mutation")
        cna = dataset.get("cna")
        extra_genes: set[str] = set()
        if mutation is not None and isinstance(mutation, pd.DataFrame):
            extra_genes.update(set(mutation.columns) - set(expr_genes))
        if cna is not None and isinstance(cna, pd.DataFrame):
            extra_genes.update(set(cna.columns) - set(expr_genes))
        original_genes = expr_genes + sorted(extra_genes)  # expression order first, then extras sorted

        shuffled = original_genes.copy()
        rng.shuffle(shuffled)
        anon_genes = [f"GENE_{i:05d}" for i in range(len(shuffled))]
        gene_map = dict(zip(anon_genes, shuffled))  # GENE_XXXX → original_symbol

        symbol_to_anon = {v: k for k, v in gene_map.items()}  # real_symbol → GENE_XXXXX

        anon_dataset = {}
        for key, val in dataset.items():
            if not isinstance(val, pd.DataFrame) or val is None:
                anon_dataset[key] = val
            elif key in ("expression", "mutation", "cna"):
                # Columns are gene symbols — rename directly
                anon_dataset[key] = val.rename(columns=symbol_to_anon)
            elif key == "methylation":
                # CpG IDs (cg######) are not gene symbols — pass through unchanged
                anon_dataset[key] = val
            else:
                anon_dataset[key] = val

        # Verify complete anonymization — any real symbol passing through is a bug
        for _check_key in ("expression", "mutation", "cna"):
            if _check_key in anon_dataset and anon_dataset[_check_key] is not None:
                leaked = [c for c in anon_dataset[_check_key].columns if not c.startswith("GENE_")]
                assert not leaked, f"Gene anonymization leak in {_check_key} matrix: {leaked}"

        return anon_dataset, gene_map

    def _write_episode_data(self) -> None:
        """Write anonymized data to this process's staging dir for agent access."""
        sweep_stale_staging(self.episode_data_dir.parent.parent)
        self.episode_data_dir.mkdir(parents=True, exist_ok=True)
        written = []

        expr = self.dataset.get("expression")
        if expr is not None:
            expr.to_parquet(self.episode_data_dir / "expression.parquet")
            written.append("expression")

        meta = self.dataset.get("metadata")
        if meta is not None:
            meta.to_csv(self.episode_data_dir / "metadata.tsv", sep="\t")
            written.append("metadata")

        mut = self.dataset.get("mutation")
        if mut is not None:
            mut.to_parquet(self.episode_data_dir / "mutations.parquet")
            written.append(f"mutations({mut.shape[0]}×{mut.shape[1]})")

        meth = self.dataset.get("methylation")
        if meth is not None:
            meth.to_parquet(self.episode_data_dir / "methylation.parquet")
            written.append(f"methylation({meth.shape[0]}×{meth.shape[1]})")

        cna = self.dataset.get("cna")
        if cna is not None:
            cna.to_parquet(self.episode_data_dir / "cna.parquet")
            written.append(f"cna({cna.shape[0]}×{cna.shape[1]})")

        # Adapter-staged episodes: every other frame under its own name (executor loads *.parquet)
        if getattr(self, "staged", None) is not None:
            for name, df in self.dataset.items():
                if name in ("expression", "metadata", "mutation", "methylation", "cna") or df is None:
                    continue
                df.to_parquet(self.episode_data_dir / f"{name}.parquet")
                written.append(f"{name}({df.shape[0]}×{df.shape[1]})")

        print(f"[Episode {self.episode_id}] Data → {self.episode_data_dir}/ [{', '.join(written)}]")

    def _cleanup_episode_data(self) -> None:
        """Remove THIS process's staging dir after the episode completes.

        Scoped to our own PID dir — a sibling lane's data must survive this.
        """
        if self.episode_data_dir.exists():
            shutil.rmtree(self.episode_data_dir)
