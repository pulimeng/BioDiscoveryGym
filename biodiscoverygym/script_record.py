"""The agent's code as ordinary files: a Python script and a Jupyter notebook, harness-side only.

Written into the harness dir during the run (never readable by the agent: the file guard refuses the
dir and these names) and moved into the episode dir afterwards, like the event log.

    agent_script.py     every executed run_code call, in order, appended as it runs (a crash keeps what
                        ran). Percent format ('# %% [call N]'), so VS Code / Jupytext open it as cells.
    agent_script.ipynb  the same cells with their outputs (stdout, marked when the call errored), plus
                        markdown notes at the calls where something else happened (checkpoint, commit,
                        delivery, submission), taken from the event log. Built with nbformat at the end.

Nothing here is shown to the agent or changes what it sees. The code is the agent's, verbatim; the
outputs are what the agent was shown.
"""
from __future__ import annotations

import json
from pathlib import Path

SCRIPT, NOTEBOOK = "agent_script.py", "agent_script.ipynb"

_HEADER = ('"""Code the agent ran in episode {episode}, in order (recorded by the harness; not visible to the\n'
           'agent). Pre-loaded in its namespace: the data variables listed in the task prompt, output_dir,\n'
           'and later anything the harness delivered (e.g. `codebook`)."""\n')


class ScriptRecorder:
    def __init__(self, harness_dir: Path, episode: str):
        self.dir = Path(harness_dir)
        self.cells: list[dict] = []
        self.episode = episode
        (self.dir / SCRIPT).write_text(_HEADER.format(episode=episode))

    def add(self, call: int, code: str, output: str, is_error: bool = False, purpose: str | None = None) -> None:
        self.cells.append({"call": call, "code": code, "output": output, "is_error": is_error,
                           "purpose": purpose})
        head = f"\n# %% [call {call}]" + (f" {purpose}" if purpose else "") + (" (error)" if is_error else "")
        with open(self.dir / SCRIPT, "a") as f:
            f.write(head + "\n" + code.rstrip() + "\n")

    def write_notebook(self, events_path: Path | None = None) -> Path | None:
        try:
            import nbformat
            from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook, new_output
        except ImportError:
            return None
        notes: dict[int, list[str]] = {}
        if events_path and Path(events_path).exists():
            for line in Path(events_path).read_text().splitlines():
                e = json.loads(line)
                k, s = e.get("kind"), e.get("step")
                txt = {"observation": lambda: f"checkpoint (call {s}): {str(e.get('hypothesis', ''))[:200]}",
                       "commit": lambda: f"commit_findings (call {s}): locked {str(e.get('sha256', ''))[:12]}",
                       "delivery": lambda: f"delivered: {e.get('channel')} ({e.get('at')})",
                       "submit_discovery": lambda: f"submit_discovery (call {s})"}.get(k)
                if txt and s is not None:
                    notes.setdefault(int(s), []).append(txt())
        nb = new_notebook()
        nb.cells.append(new_markdown_cell(_HEADER.format(episode=self.episode).strip('"\n')))
        done = set()
        for c in self.cells:
            for s in sorted(x for x in notes if x < c["call"] and x not in done):
                nb.cells.append(new_markdown_cell("\n\n".join(f"*{n}*" for n in notes[s])))
                done.add(s)
            cell = new_code_cell(c["code"], execution_count=c["call"])
            name = "stderr" if c["is_error"] else "stdout"
            cell.outputs = [new_output("stream", name=name, text=c["output"])]
            if c["purpose"]:
                cell.metadata["purpose"] = c["purpose"]
            nb.cells.append(cell)
        for s in sorted(x for x in notes if x not in done):
            nb.cells.append(new_markdown_cell("\n\n".join(f"*{n}*" for n in notes[s])))
        p = self.dir / NOTEBOOK
        nbformat.write(nb, str(p))
        return p
