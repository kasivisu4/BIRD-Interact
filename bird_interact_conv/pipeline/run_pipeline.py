#!/usr/bin/env python3
"""
run_pipeline.py — Python migration of run_gpt.sh

Runs the full BIRD-Interact conversation pipeline with a Rich-powered
drilldown log viewer.  All output is tee-d to a plain-text log file at
    <results_dir>/<system_model_name>_<timestamp>.log

Pipeline stages
───────────────
  Phase 1  · Ambiguity Resolution
      Turn 1            (System + User-Sim-1 + User-Sim-2)
      Turns 2 … N-1     (repeat pattern)
      Final Turn N      (System only → SQL generation)
      SQL Extract + Eval
  Phase 1 Debug  · One-more-chance SQL correction
      SQL Extract + Eval
  Phase 2  · Follow-up Question
      SQL Extract (with follow_up_path) + Eval
  Phase 2 Debug  · Follow-up SQL correction
      SQL Extract (with follow_up_path) + Eval

Usage
─────
  python run_pipeline.py \\
      --patience 3 \\
      --system_model_name gpt \\
      --US_model_name gpt \\
      --dataset_name bird-interact-lite \\
      --project_root /app
"""

import sys
import os
import json
import subprocess
import argparse
import time
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

# ── Rich ──────────────────────────────────────────────────────────────────────
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import (
    Progress,
    SpinnerColumn,
    TextColumn,
    BarColumn,
    TimeElapsedColumn,
    MofNCompleteColumn,
)
from rich.panel import Panel
from rich.tree import Tree
from rich.live import Live
from rich.table import Table
from rich.text import Text
from rich.rule import Rule
from rich.theme import Theme
from rich.padding import Padding

# ─────────────────────────────────────────────────────────────────────────────
# Custom theme
# ─────────────────────────────────────────────────────────────────────────────
THEME = Theme(
    {
        "phase.hdr": "bold cyan",
        "step.run": "yellow",
        "step.ok": "bold green",
        "step.fail": "bold red",
        "step.skip": "dim yellow",
        "info": "dim white",
        "warn": "bold orange3",
        "err": "bold red",
        "cmd": "dim cyan",
        "hi": "bold magenta",
        "turn": "bold blue",
    }
)

# ─────────────────────────────────────────────────────────────────────────────
# Paths derived from this script's location
# run_pipeline.py lives at:  <project_root>/bird_interact_conv/pipeline/
# ─────────────────────────────────────────────────────────────────────────────
_SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT_DEFAULT = str(_SCRIPT_DIR.parent.parent)


# ─────────────────────────────────────────────────────────────────────────────
# PipelineLogger  —  drilldown tree + tee to plain log file
# ─────────────────────────────────────────────────────────────────────────────
class PipelineLogger:
    """
    Provides:
      • A Rich-powered screen console (colours, panels, rules).
      • A plain-text file console that mirrors everything.
      • A hierarchy of Tree nodes that form the drilldown viewer.
      • Python logging integration (RichHandler → screen).
    """

    # status symbols
    SPIN = "[step.run]⟳[/step.run]"
    OK = "[step.ok]✓[/step.ok]"
    FAIL = "[step.fail]✗[/step.fail]"
    SKIP = "[step.skip]⊘[/step.skip]"

    def __init__(self, log_path: Path):
        self.log_path = log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)

        # ── screen console (rich markup) ──────────────────────────────────
        self.screen = Console(theme=THEME, highlight=False)

        # ── file console (plain text, no ANSI, no markup) ─────────────────
        self._log_file = open(log_path, "w", encoding="utf-8")
        self.file = Console(
            file=self._log_file,
            highlight=False,
            markup=False,
            emoji=False,
            no_color=True,
            width=120,
        )

        # ── Python logging → screen ────────────────────────────────────────
        logging.basicConfig(
            level=logging.DEBUG,
            format="%(message)s",
            datefmt="[%X]",
            handlers=[
                RichHandler(
                    console=self.screen,
                    rich_tracebacks=True,
                    show_path=False,
                    markup=True,
                )
            ],
        )
        self._log = logging.getLogger("pipeline")

        # ── drilldown tree ─────────────────────────────────────────────────
        self.tree = Tree(
            "[bold cyan]BIRD-Interact Pipeline[/bold cyan]",
            guide_style="dim cyan",
        )
        # Maps  phase_id → Tree node,  step_id → Tree node
        self._phases: dict[str, Tree] = {}
        self._steps: dict[str, Tree] = {}
        # Timing
        self._step_start: dict[str, float] = {}

    # ── helpers ───────────────────────────────────────────────────────────────
    def _plain(self, text: str) -> str:
        """Strip basic Rich markup for the plain-text log."""
        import re

        return re.sub(r"\[/?[^\]]*\]", "", text)

    def _ts(self) -> str:
        return datetime.now().strftime("%H:%M:%S")

    # ── Phase management ──────────────────────────────────────────────────────
    def start_phase(self, phase_id: str, label: str):
        node = self.tree.add(f"{self.SPIN} [phase.hdr]{label}[/phase.hdr]")
        self._phases[phase_id] = node
        sep = "=" * 78
        self.file.print(f"\n{sep}")
        self.file.print(f"[{self._ts()}] PHASE START: {label}")
        self.file.print(f"{sep}")

    def finish_phase(self, phase_id: str, label: str, ok: bool = True):
        node = self._phases.get(phase_id)
        sym = self.OK if ok else self.FAIL
        if node:
            node.label = f"{sym} [phase.hdr]{label}[/phase.hdr]"
        status = "OK" if ok else "FAIL"
        self.file.print(f"[{self._ts()}] PHASE END [{status}]: {label}\n")

    # ── Step management ───────────────────────────────────────────────────────
    def start_step(self, phase_id: str, step_id: str, label: str):
        parent = self._phases.get(phase_id, self.tree)
        node = parent.add(f"{self.SPIN} [step.run]{label}[/step.run]  [dim]…[/dim]")
        self._steps[step_id] = node
        self._step_start[step_id] = time.monotonic()
        self.file.print(f"  [{self._ts()}] STEP START: {label}")

    def finish_step(
        self,
        step_id: str,
        label: str,
        ok: bool = True,
        detail: str = "",
        skipped: bool = False,
    ):
        elapsed = time.monotonic() - self._step_start.get(step_id, time.monotonic())
        node = self._steps.get(step_id)
        sym = self.SKIP if skipped else (self.OK if ok else self.FAIL)
        suf = f" [dim]{elapsed:.1f}s[/dim]"
        if detail:
            suf += f"  [info]{detail}[/info]"
        if node:
            node.label = f"{sym} [step.{'skip' if skipped else ('ok' if ok else 'fail')}]{label}[/step.{'skip' if skipped else ('ok' if ok else 'fail')}]{suf}"
        status = "SKIP" if skipped else ("OK" if ok else "FAIL")
        self.file.print(
            f"  [{self._ts()}] STEP END [{status}] ({elapsed:.1f}s): {label}"
            + (f" — {detail}" if detail else "")
        )

    def add_detail(self, step_id: str, text: str):
        """Attach a child note under a step node (drilldown leaf)."""
        node = self._steps.get(step_id)
        if node:
            node.add(f"[info]{text[:120]}[/info]")
        self.file.print(f"      ↳ {text}")

    # ── Subprocess output passthrough ─────────────────────────────────────────
    def pipe_output(self, text: str, step_id: Optional[str] = None, max_lines: int = 8):
        """
        Forward captured subprocess stdout/stderr.
        Shows up to *max_lines* in the tree node, all lines go to file.
        """
        lines = [l for l in text.splitlines() if l.strip()]
        for line in lines:
            self._log.debug(line)
            self.file.print(f"    {line}")
        if step_id:
            for line in lines[:max_lines]:
                self.add_detail(step_id, line)
            if len(lines) > max_lines:
                self.add_detail(step_id, f"… (+{len(lines) - max_lines} more lines)")

    # ── Informational shortcuts ───────────────────────────────────────────────
    def info(self, msg: str):
        self._log.info(f"[info]{msg}[/info]")
        self.file.print(f"[{self._ts()}] INFO: {msg}")

    def warn(self, msg: str):
        self._log.warning(f"[warn]{msg}[/warn]")
        self.file.print(f"[{self._ts()}] WARN: {msg}")

    def error(self, msg: str):
        self._log.error(f"[err]{msg}[/err]")
        self.file.print(f"[{self._ts()}] ERROR: {msg}")

    def rule(self, title: str):
        self.screen.print(Rule(f"[bold cyan]{title}[/bold cyan]"))
        self.file.print(f"\n{'─' * 80}")
        self.file.print(f"  {title}")
        self.file.print(f"{'─' * 80}\n")

    def close(self):
        self._log_file.close()


# ─────────────────────────────────────────────────────────────────────────────
# Subprocess helper
# ─────────────────────────────────────────────────────────────────────────────
def run_script(
    script_path: str,
    args: list,
    logger: PipelineLogger,
    step_id: str,
    cwd: Optional[str] = None,
) -> bool:
    """
    Run *script_path* [*args*] as a subprocess.
    Streams captured stdout/stderr through the logger.
    Returns True on success.
    """
    cmd = [sys.executable, script_path] + [str(a) for a in args]
    logger.file.print(f"    CMD: {' '.join(cmd)}")
    logger._log.debug(
        f"[cmd]$ {Path(script_path).name} {' '.join(str(a) for a in args)}[/cmd]"
    )

    # Force UTF-8 in every child process.  On Windows the default locale is
    # cp1252, which causes UnicodeDecodeError when scripts open files without
    # an explicit encoding= argument.  PYTHONUTF8=1 sets UTF-8 mode globally
    # (equivalent to -X utf8 on the command line).
    child_env = os.environ.copy()
    child_env["PYTHONUTF8"] = "1"
    child_env["PYTHONIOENCODING"] = "utf-8"

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=cwd or os.path.dirname(script_path),
            env=child_env,
        )
        if result.stdout.strip():
            logger.pipe_output(result.stdout.strip(), step_id)
        if result.stderr.strip():
            # Use a large max_lines so the full traceback (exception message) is
            # always visible in the drilldown tree — default 8 would cut it off.
            logger.pipe_output(
                f"[stderr] {result.stderr.strip()}", step_id, max_lines=50
            )
        if result.returncode != 0:
            logger.error(
                f"{Path(script_path).name} exited with code {result.returncode}"
            )
            return False
        return True
    except Exception as exc:
        logger.error(f"Exception executing {Path(script_path).name}: {exc}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Utility helpers
# ─────────────────────────────────────────────────────────────────────────────
def nonempty(path: str) -> bool:
    p = Path(path)
    return p.exists() and p.stat().st_size > 0


def get_max_turn(jsonl_path: str) -> int:
    """Return the maximum max_turn value across all records in *jsonl_path*."""
    max_val = 0
    try:
        with open(jsonl_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    v = obj.get("max_turn", 0)
                    if isinstance(v, (int, float)) and int(v) > max_val:
                        max_val = int(v)
                except Exception:
                    continue
    except FileNotFoundError:
        pass
    return max_val


# ─────────────────────────────────────────────────────────────────────────────
# Per-actor step runners
# ─────────────────────────────────────────────────────────────────────────────
def step_system(
    *,
    turn_num: int,
    data_path: str,
    user_resp_path: str,
    collect_source: str,
    result_dir: str,
    system_model_name: str,
    DB_schema_path: str,
    external_kg_path: str,
    patience: int,
    phase: str,
    phase_id: str,
    step_suffix: str,
    code_dir: str,
    logger: PipelineLogger,
    live: Live,
) -> bool:
    """
    System: Prompt Gen → API Call → Collect Response
    Returns True on success.
    """
    prompt_out = os.path.join(result_dir, "system_interaction_prompt.jsonl")
    resp_out = os.path.join(result_dir, "system_interaction_response.jsonl")
    merged_out = os.path.join(result_dir, "system_interaction.jsonl")
    label_pre = f"System ({step_suffix})"

    # — Prompt generation ────────────────────────────────────────────────────
    sid = f"{phase_id}_sys_{step_suffix}_prompt"
    logger.start_step(phase_id, sid, f"{label_pre} · Prompt Gen")
    live.update(logger.tree)
    extra = ["--phase", phase] if phase != "amb" else []
    ok = run_script(
        os.path.join(code_dir, "infer_api_system.py"),
        [
            "--prompt_path",
            data_path,
            "--result_path",
            prompt_out,
            "--user_resp_path",
            user_resp_path,
            "--DB_schema_path",
            DB_schema_path,
            "--external_kg_path",
            external_kg_path,
            "--patience",
            patience,
            "--turn_num",
            turn_num,
        ]
        + extra,
        logger,
        sid,
    )
    logger.finish_step(sid, f"{label_pre} · Prompt Gen", ok)
    live.update(logger.tree)
    if not ok:
        return False

    if not nonempty(prompt_out):
        logger.warn(f"Prompt file empty for {label_pre} — skipping API + collect")
        sid2 = f"{phase_id}_sys_{step_suffix}_api"
        logger.start_step(phase_id, sid2, f"{label_pre} · API Call")
        logger.finish_step(sid2, f"{label_pre} · API Call", skipped=True)
        live.update(logger.tree)
        return True

    # — API call ─────────────────────────────────────────────────────────────
    sid = f"{phase_id}_sys_{step_suffix}_api"
    logger.start_step(phase_id, sid, f"{label_pre} · API Call")
    live.update(logger.tree)
    ok = run_script(
        os.path.join(code_dir, "call_api.py"),
        [
            "--model_name",
            system_model_name,
            "--prompt_path",
            prompt_out,
            "--output_path",
            resp_out,
        ],
        logger,
        sid,
    )
    logger.finish_step(sid, f"{label_pre} · API Call", ok)
    live.update(logger.tree)
    if not ok:
        return False

    # — Collect response ─────────────────────────────────────────────────────
    sid = f"{phase_id}_sys_{step_suffix}_collect"
    logger.start_step(phase_id, sid, f"{label_pre} · Collect Response")
    live.update(logger.tree)
    ok = run_script(
        os.path.join(code_dir, "collect_response.py"),
        [
            "--source_path",
            collect_source,
            "--response_path",
            resp_out,
            "--result_path",
            merged_out,
        ],
        logger,
        sid,
    )
    logger.finish_step(sid, f"{label_pre} · Collect Response", ok)
    live.update(logger.tree)
    return ok


def step_user1(
    *,
    turn_num: int,
    prompt_source: str,
    collect_source: str,
    result_dir: str,
    US_model_name: str,
    sys_resp_path: str,
    DB_schema_path: str,
    phase_id: str,
    code_dir: str,
    logger: PipelineLogger,
    live: Live,
) -> bool:
    """User Simulator Step 1: Prompt Gen → API Call → Collect Response"""
    prompt_out = os.path.join(result_dir, "user_1_interaction_prompt.jsonl")
    resp_out = os.path.join(result_dir, "user_1_interaction_response.jsonl")
    merged_out = os.path.join(result_dir, "user_1_interaction.jsonl")
    label_pre = f"User-Sim-1 (turn {turn_num})"

    sid = f"{phase_id}_u1_{turn_num}_prompt"
    logger.start_step(phase_id, sid, f"{label_pre} · Prompt Gen")
    live.update(logger.tree)
    ok = run_script(
        os.path.join(code_dir, "infer_api_user_1.py"),
        [
            "--prompt_path",
            prompt_source,
            "--result_path",
            prompt_out,
            "--sys_resp_path",
            sys_resp_path,
            "--DB_schema_path",
            DB_schema_path,
            "--turn_num",
            turn_num,
        ],
        logger,
        sid,
    )
    logger.finish_step(sid, f"{label_pre} · Prompt Gen", ok)
    live.update(logger.tree)
    if not ok:
        return False

    if not nonempty(prompt_out):
        logger.warn(f"Prompt file empty for {label_pre}")
        sid2 = f"{phase_id}_u1_{turn_num}_api"
        logger.start_step(phase_id, sid2, f"{label_pre} · API Call")
        logger.finish_step(sid2, f"{label_pre} · API Call", skipped=True)
        live.update(logger.tree)
        return True

    sid = f"{phase_id}_u1_{turn_num}_api"
    logger.start_step(phase_id, sid, f"{label_pre} · API Call")
    live.update(logger.tree)
    ok = run_script(
        os.path.join(code_dir, "call_api.py"),
        [
            "--model_name",
            US_model_name,
            "--prompt_path",
            prompt_out,
            "--output_path",
            resp_out,
        ],
        logger,
        sid,
    )
    logger.finish_step(sid, f"{label_pre} · API Call", ok)
    live.update(logger.tree)
    if not ok:
        return False

    sid = f"{phase_id}_u1_{turn_num}_collect"
    logger.start_step(phase_id, sid, f"{label_pre} · Collect Response")
    live.update(logger.tree)
    ok = run_script(
        os.path.join(code_dir, "collect_response.py"),
        [
            "--source_path",
            collect_source,
            "--response_path",
            resp_out,
            "--result_path",
            merged_out,
        ],
        logger,
        sid,
    )
    logger.finish_step(sid, f"{label_pre} · Collect Response", ok)
    live.update(logger.tree)
    return ok


def step_user2(
    *,
    turn_num: int,
    prompt_source: str,
    collect_source: str,
    result_dir: str,
    US_model_name: str,
    sys_resp_path: str,
    user1_resp_path: str,
    DB_schema_path: str,
    phase_id: str,
    code_dir: str,
    logger: PipelineLogger,
    live: Live,
) -> bool:
    """User Simulator Step 2: Prompt Gen → API Call → Collect Response"""
    prompt_out = os.path.join(result_dir, "user_2_interaction_prompt.jsonl")
    resp_out = os.path.join(result_dir, "user_2_interaction_response.jsonl")
    merged_out = os.path.join(result_dir, "user_2_interaction.jsonl")
    label_pre = f"User-Sim-2 (turn {turn_num})"

    sid = f"{phase_id}_u2_{turn_num}_prompt"
    logger.start_step(phase_id, sid, f"{label_pre} · Prompt Gen")
    live.update(logger.tree)
    ok = run_script(
        os.path.join(code_dir, "infer_api_user_2.py"),
        [
            "--prompt_path",
            prompt_source,
            "--result_path",
            prompt_out,
            "--sys_resp_path",
            sys_resp_path,
            "--user_1_resp_path",
            user1_resp_path,
            "--DB_schema_path",
            DB_schema_path,
            "--turn_num",
            turn_num,
        ],
        logger,
        sid,
    )
    logger.finish_step(sid, f"{label_pre} · Prompt Gen", ok)
    live.update(logger.tree)
    if not ok:
        return False

    if not nonempty(prompt_out):
        logger.warn(f"Prompt file empty for {label_pre}")
        sid2 = f"{phase_id}_u2_{turn_num}_api"
        logger.start_step(phase_id, sid2, f"{label_pre} · API Call")
        logger.finish_step(sid2, f"{label_pre} · API Call", skipped=True)
        live.update(logger.tree)
        return True

    sid = f"{phase_id}_u2_{turn_num}_api"
    logger.start_step(phase_id, sid, f"{label_pre} · API Call")
    live.update(logger.tree)
    ok = run_script(
        os.path.join(code_dir, "call_api.py"),
        [
            "--model_name",
            US_model_name,
            "--prompt_path",
            prompt_out,
            "--output_path",
            resp_out,
        ],
        logger,
        sid,
    )
    logger.finish_step(sid, f"{label_pre} · API Call", ok)
    live.update(logger.tree)
    if not ok:
        return False

    sid = f"{phase_id}_u2_{turn_num}_collect"
    logger.start_step(phase_id, sid, f"{label_pre} · Collect Response")
    live.update(logger.tree)
    ok = run_script(
        os.path.join(code_dir, "collect_response.py"),
        [
            "--source_path",
            collect_source,
            "--response_path",
            resp_out,
            "--result_path",
            merged_out,
        ],
        logger,
        sid,
    )
    logger.finish_step(sid, f"{label_pre} · Collect Response", ok)
    live.update(logger.tree)
    return ok


def step_sql_extract(
    *,
    result_dir: str,
    sql_fname: str,
    phase_id: str,
    code_dir: str,
    logger: PipelineLogger,
    live: Live,
    follow_up_path: Optional[str] = None,
) -> tuple[bool, str]:
    """Extract SQL from system_interaction.jsonl → *sql_fname*"""
    data_path = os.path.join(result_dir, "system_interaction.jsonl")
    result_sql = os.path.join(result_dir, sql_fname)
    sid = f"{phase_id}_sql_extract"
    logger.start_step(phase_id, sid, f"SQL Extract → {sql_fname}")
    live.update(logger.tree)
    args = ["--data_path", data_path, "--result_path", result_sql]
    if follow_up_path:
        args += ["--follow_up_path", follow_up_path]
    ok = run_script(os.path.join(code_dir, "wrap_up_sql.py"), args, logger, sid)
    logger.finish_step(sid, f"SQL Extract → {sql_fname}", ok)
    live.update(logger.tree)
    return ok, result_sql


def step_eval(
    *,
    jsonl_path: str,
    phase_id: str,
    eval_script: str,
    logger: PipelineLogger,
    live: Live,
) -> bool:
    """Run eval_bird_interact_batch.py on *jsonl_path*"""
    name = Path(jsonl_path).name
    sid = f"{phase_id}_eval"
    logger.start_step(phase_id, sid, f"Evaluation · {name}")
    live.update(logger.tree)
    ok = run_script(
        eval_script,
        ["--jsonl", jsonl_path],
        logger,
        sid,
        cwd=os.path.dirname(eval_script),
    )
    logger.finish_step(sid, f"Evaluation · {name}", ok)
    live.update(logger.tree)
    return ok


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline(
    patience: int = 3,
    US_model_name: str = "gpt",
    system_model_name: str = "gpt",
    project_root: str = PROJECT_ROOT_DEFAULT,
    dataset_name: str = "bird-interact-lite",
) -> None:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ── directories & paths ──────────────────────────────────────────────────
    result_dir = os.path.join(
        project_root,
        "bird_interact_conv",
        "results",
        f"patience_{patience}",
        system_model_name,
    )
    code_dir = os.path.join(project_root, "bird_interact_conv", "code")
    eval_script = os.path.join(
        project_root, "evaluation", "src", "eval_bird_interact_batch.py"
    )
    log_path = Path(result_dir) / f"{system_model_name}_{ts}.log"

    os.makedirs(result_dir, exist_ok=True)
    logger = PipelineLogger(log_path)

    # ── template path helpers ─────────────────────────────────────────────────
    def DB_schema(dataset: str = dataset_name) -> str:
        return os.path.join(
            project_root,
            "bird_interact_conv",
            "data",
            dataset,
            "[[DB_name]]",
            "[[DB_name]]_schema.txt",
        )

    def ext_kg(dataset: str = dataset_name) -> str:
        return os.path.join(
            project_root,
            "bird_interact_conv",
            "data",
            dataset,
            "[[DB_name]]",
            "[[DB_name]]_kb.jsonl",
        )

    raw_data = os.path.join(
        project_root,
        "bird_interact_conv",
        "data",
        dataset_name,
        "bird_interact_data.jsonl",
    )

    def p(fname: str) -> str:
        return os.path.join(result_dir, fname)

    def existing_or_raw(fname: str) -> str:
        """Return result file path if it already exists, else fall back to raw data."""
        candidate = p(fname)
        return candidate if Path(candidate).exists() else raw_data

    # ── header panel ──────────────────────────────────────────────────────────
    logger.screen.print(
        Panel.fit(
            f"  [dim]System model :[/dim]  [hi]{system_model_name}[/hi]\n"
            f"  [dim]US model     :[/dim]  [hi]{US_model_name}[/hi]\n"
            f"  [dim]Dataset      :[/dim]  [hi]{dataset_name}[/hi]\n"
            f"  [dim]Patience     :[/dim]  [hi]{patience}[/hi]\n"
            f"  [dim]Results dir  :[/dim]  [hi]{result_dir}[/hi]\n"
            f"  [dim]Log file     :[/dim]  [hi]{log_path}[/hi]\n"
            f"  [dim]Started at   :[/dim]  {datetime.now():%Y-%m-%d %H:%M:%S}",
            title="[bold cyan]BIRD-Interact Pipeline · Run Configuration[/bold cyan]",
            border_style="cyan",
        )
    )
    logger.file.print(
        f"Pipeline started: model={system_model_name} "
        f"dataset={dataset_name} patience={patience}"
    )

    # ── Live drilldown tree (renders at bottom, log lines scroll above) ───────
    with Live(
        logger.tree,
        console=logger.screen,
        refresh_per_second=6,
        vertical_overflow="visible",
    ) as live:

        # ═════════════════════════════════════════════════════════════════════
        # PHASE 1 · TURN 1  (Ambiguity Resolution — first turn)
        # ═════════════════════════════════════════════════════════════════════
        pid = "p1_t1"
        logger.rule("Phase 1 · Turn 1 — Ambiguity Resolution")
        logger.start_phase(pid, "Phase 1 · Turn 1 · Ambiguity Resolution")
        live.update(logger.tree)

        step_system(
            turn_num=1,
            data_path=existing_or_raw("system_interaction.jsonl"),
            user_resp_path=raw_data,
            collect_source=raw_data,
            result_dir=result_dir,
            system_model_name=system_model_name,
            DB_schema_path=DB_schema(),
            external_kg_path=ext_kg(),
            patience=patience,
            phase="amb",
            phase_id=pid,
            step_suffix="t1",
            code_dir=code_dir,
            logger=logger,
            live=live,
        )

        # Guard: user-sim scripts open system_interaction.jsonl directly;
        # skip them entirely if the system step produced no output file.
        if not nonempty(p("system_interaction.jsonl")):
            logger.warn(
                "system_interaction.jsonl is absent/empty after system step "
                "— skipping user-sim steps for turn 1"
            )
        else:
            step_user1(
                turn_num=1,
                prompt_source=existing_or_raw("user_1_interaction.jsonl"),
                collect_source=raw_data,
                result_dir=result_dir,
                US_model_name=US_model_name,
                sys_resp_path=p("system_interaction.jsonl"),
                DB_schema_path=DB_schema(),
                phase_id=pid,
                code_dir=code_dir,
                logger=logger,
                live=live,
            )

            step_user2(
                turn_num=1,
                prompt_source=existing_or_raw("user_2_interaction.jsonl"),
                collect_source=raw_data,
                result_dir=result_dir,
                US_model_name=US_model_name,
                sys_resp_path=p("system_interaction.jsonl"),
                user1_resp_path=p("user_1_interaction.jsonl"),
                DB_schema_path=DB_schema(),
                phase_id=pid,
                code_dir=code_dir,
                logger=logger,
                live=live,
            )

        logger.finish_phase(pid, "Phase 1 · Turn 1 · Ambiguity Resolution")
        live.update(logger.tree)

        # ═════════════════════════════════════════════════════════════════════
        # PHASE 1 · REMAINING TURNS  (2 … max_turn-1)
        # ═════════════════════════════════════════════════════════════════════
        max_turn = get_max_turn(p("system_interaction.jsonl"))
        logger.info(
            f"max_turn detected from system_interaction.jsonl: [hi]{max_turn}[/hi]"
        )

        for i in range(2, max_turn):
            pid = f"p1_t{i}"
            logger.rule(f"Phase 1 · Turn {i} — Ambiguity Resolution")
            logger.start_phase(pid, f"Phase 1 · Turn {i} · Ambiguity Resolution")
            live.update(logger.tree)

            step_system(
                turn_num=i,
                data_path=p("system_interaction.jsonl"),
                user_resp_path=p("user_2_interaction.jsonl"),
                collect_source=p("system_interaction.jsonl"),
                result_dir=result_dir,
                system_model_name=system_model_name,
                DB_schema_path=DB_schema(),
                external_kg_path=ext_kg(),
                patience=patience,
                phase="amb",
                phase_id=pid,
                step_suffix=f"t{i}",
                code_dir=code_dir,
                logger=logger,
                live=live,
            )

            if not nonempty(p("system_interaction.jsonl")):
                logger.warn(
                    f"system_interaction.jsonl absent/empty after system step turn {i} "
                    "— skipping user-sim steps"
                )
            else:
                step_user1(
                    turn_num=i,
                    prompt_source=p("user_1_interaction.jsonl"),
                    collect_source=p("user_1_interaction.jsonl"),
                    result_dir=result_dir,
                    US_model_name=US_model_name,
                    sys_resp_path=p("system_interaction.jsonl"),
                    DB_schema_path=DB_schema(),
                    phase_id=pid,
                    code_dir=code_dir,
                    logger=logger,
                    live=live,
                )

                step_user2(
                    turn_num=i,
                    prompt_source=p("user_2_interaction.jsonl"),
                    collect_source=p("user_2_interaction.jsonl"),
                    result_dir=result_dir,
                    US_model_name=US_model_name,
                    sys_resp_path=p("system_interaction.jsonl"),
                    user1_resp_path=p("user_1_interaction.jsonl"),
                    DB_schema_path=DB_schema(),
                    phase_id=pid,
                    code_dir=code_dir,
                    logger=logger,
                    live=live,
                )

            logger.finish_phase(pid, f"Phase 1 · Turn {i} · Ambiguity Resolution")
            live.update(logger.tree)

        # ═════════════════════════════════════════════════════════════════════
        # PHASE 1 · FINAL TURN  (generate SQL)
        # ═════════════════════════════════════════════════════════════════════
        pid = "p1_final"
        logger.rule(f"Phase 1 · Final Turn {max_turn} — Generate SQL")
        logger.start_phase(pid, f"Phase 1 · Final Turn {max_turn} · Generate SQL")
        live.update(logger.tree)

        step_system(
            turn_num=max_turn,
            data_path=p("system_interaction.jsonl"),
            user_resp_path=p("user_2_interaction.jsonl"),
            collect_source=p("system_interaction.jsonl"),
            result_dir=result_dir,
            system_model_name=system_model_name,
            DB_schema_path=DB_schema(),
            external_kg_path=ext_kg(),
            patience=patience,
            phase="amb",
            phase_id=pid,
            step_suffix="final",
            code_dir=code_dir,
            logger=logger,
            live=live,
        )

        ok, sql_path = step_sql_extract(
            result_dir=result_dir,
            sql_fname="sql_results.jsonl",
            phase_id=pid,
            code_dir=code_dir,
            logger=logger,
            live=live,
        )
        step_eval(
            jsonl_path=sql_path,
            phase_id=pid,
            eval_script=eval_script,
            logger=logger,
            live=live,
        )

        logger.finish_phase(pid, f"Phase 1 · Final Turn {max_turn} · Generate SQL")
        live.update(logger.tree)

        # ═════════════════════════════════════════════════════════════════════
        # PHASE 1 DEBUG  —  one-more-chance SQL correction
        # ═════════════════════════════════════════════════════════════════════
        pid = "p1_debug"
        logger.rule("Phase 1 Debug — SQL Correction")
        logger.start_phase(pid, "Phase 1 Debug · SQL Correction")
        live.update(logger.tree)

        step_system(
            turn_num=max_turn,
            data_path=p("system_interaction.jsonl"),
            user_resp_path=p("sql_results_output_with_status.jsonl"),
            collect_source=p("system_interaction.jsonl"),
            result_dir=result_dir,
            system_model_name=system_model_name,
            DB_schema_path=DB_schema(),
            external_kg_path=ext_kg(),
            patience=patience,
            phase="debug",
            phase_id=pid,
            step_suffix="debug",
            code_dir=code_dir,
            logger=logger,
            live=live,
        )

        ok, sql_path = step_sql_extract(
            result_dir=result_dir,
            sql_fname="sql_results_debug.jsonl",
            phase_id=pid,
            code_dir=code_dir,
            logger=logger,
            live=live,
        )
        step_eval(
            jsonl_path=sql_path,
            phase_id=pid,
            eval_script=eval_script,
            logger=logger,
            live=live,
        )

        logger.finish_phase(pid, "Phase 1 Debug · SQL Correction")
        live.update(logger.tree)

        # ═════════════════════════════════════════════════════════════════════
        # PHASE 2  —  Follow-up Question
        # ═════════════════════════════════════════════════════════════════════
        pid = "p2_follow"
        logger.rule("Phase 2 — Follow-up Question")
        logger.start_phase(pid, "Phase 2 · Follow-up Question")
        live.update(logger.tree)

        step_system(
            turn_num=max_turn,
            data_path=p("system_interaction.jsonl"),
            user_resp_path=p("sql_results_debug_output_with_status.jsonl"),
            collect_source=p("system_interaction.jsonl"),
            result_dir=result_dir,
            system_model_name=system_model_name,
            DB_schema_path=DB_schema(),
            external_kg_path=ext_kg(),
            patience=patience,
            phase="follow",
            phase_id=pid,
            step_suffix="follow",
            code_dir=code_dir,
            logger=logger,
            live=live,
        )

        follow_up_path = p("system_interaction_prompt.jsonl")
        ok, sql_path = step_sql_extract(
            result_dir=result_dir,
            sql_fname="sql_results_fu.jsonl",
            phase_id=pid,
            code_dir=code_dir,
            logger=logger,
            live=live,
            follow_up_path=follow_up_path,
        )
        step_eval(
            jsonl_path=sql_path,
            phase_id=pid,
            eval_script=eval_script,
            logger=logger,
            live=live,
        )

        logger.finish_phase(pid, "Phase 2 · Follow-up Question")
        live.update(logger.tree)

        # ═════════════════════════════════════════════════════════════════════
        # PHASE 2 DEBUG  —  follow-up SQL correction
        # ═════════════════════════════════════════════════════════════════════
        pid = "p2_debug"
        logger.rule("Phase 2 Debug — Follow-up SQL Correction")
        logger.start_phase(pid, "Phase 2 Debug · Follow-up SQL Correction")
        live.update(logger.tree)

        step_system(
            turn_num=max_turn,
            data_path=p("system_interaction.jsonl"),
            user_resp_path=p("sql_results_fu_output_with_status.jsonl"),
            collect_source=p("system_interaction.jsonl"),
            result_dir=result_dir,
            system_model_name=system_model_name,
            DB_schema_path=DB_schema(),
            external_kg_path=ext_kg(),
            patience=patience,
            phase="debug",
            phase_id=pid,
            step_suffix="fu_debug",
            code_dir=code_dir,
            logger=logger,
            live=live,
        )

        ok, sql_path = step_sql_extract(
            result_dir=result_dir,
            sql_fname="sql_results_fu_debug.jsonl",
            phase_id=pid,
            code_dir=code_dir,
            logger=logger,
            live=live,
            follow_up_path=follow_up_path,
        )
        step_eval(
            jsonl_path=sql_path,
            phase_id=pid,
            eval_script=eval_script,
            logger=logger,
            live=live,
        )

        logger.finish_phase(pid, "Phase 2 Debug · Follow-up SQL Correction")
        live.update(logger.tree)

    # ── Print final drilldown tree (persists in terminal after Live ends) ─────
    logger.screen.print()
    logger.screen.print(
        Panel(
            logger.tree,
            title="[bold cyan]Pipeline Drilldown Summary[/bold cyan]",
            border_style="cyan",
            padding=(1, 2),
        )
    )

    # ── Completion panel ──────────────────────────────────────────────────────
    logger.screen.print(
        Panel.fit(
            f"[bold green]Pipeline complete[/bold green]\n\n"
            f"  [dim]Log saved to:[/dim] [hi]{log_path}[/hi]\n"
            f"  [dim]Finished at:[/dim] {datetime.now():%Y-%m-%d %H:%M:%S}",
            title="[bold]Done[/bold]",
            border_style="green",
        )
    )
    logger.file.print(f"\nPipeline finished. Log: {log_path}")
    logger.close()


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="BIRD-Interact pipeline runner (Python migration of run_gpt.sh)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--patience", type=int, default=3, help="Extra turns beyond ambiguity count"
    )
    parser.add_argument(
        "--US_model_name",
        type=str,
        default="gpt",
        help="Model name for the user simulator",
    )
    parser.add_argument(
        "--system_model_name",
        type=str,
        default="gpt",
        help="Model name for the system (SQL agent)",
    )
    parser.add_argument(
        "--project_root",
        type=str,
        default=PROJECT_ROOT_DEFAULT,
        help="Absolute path to the BIRD-Interact project root",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="bird-interact-lite",
        help="Dataset folder name under bird_interact_conv/data/",
    )
    args = parser.parse_args()

    run_pipeline(
        patience=args.patience,
        US_model_name=args.US_model_name,
        system_model_name=args.system_model_name,
        project_root=args.project_root,
        dataset_name=args.dataset_name,
    )
