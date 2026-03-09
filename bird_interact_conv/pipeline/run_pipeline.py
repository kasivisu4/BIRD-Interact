#!/usr/bin/env python3
"""
run_pipeline.py — BIRD-Interact pipeline runner

Direct Python port of run_gpt.sh.  Calls library functions in-process
(no subprocess overhead).  Simple timestamped print() for progress.

Usage:
    python run_pipeline.py [--fresh] [--patience 3] [--system_model_name gpt] ...
"""

import sys
import os
import re
import json
import argparse
from pathlib import Path
from datetime import datetime

# -----------------------------------------------------------------------------
# Resolve paths relative to this file location
#   run_pipeline.py  ->  .../bird_interact_conv/pipeline/run_pipeline.py
# -----------------------------------------------------------------------------
_SCRIPT_DIR   = Path(__file__).resolve().parent          # .../pipeline/
_CONV_DIR     = _SCRIPT_DIR.parent                       # .../bird_interact_conv/
_PROJECT_ROOT = _CONV_DIR.parent                         # project root
_CODE_DIR     = _CONV_DIR / "code"
_EVAL_DIR     = _PROJECT_ROOT / "evaluation" / "src"

# Make code modules importable
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_CODE_DIR))
sys.path.insert(0, str(_EVAL_DIR))

# =============================================================================
#  GLOBAL PIPELINE CONFIGURATION — edit here or pass CLI flags to override
# =============================================================================
PATIENCE           = 3
DATASET_NAME       = "bird-interact-lite"
SYSTEM_MODEL_NAME  = "gpt"
US_MODEL_NAME      = "gpt"
PROJECT_ROOT       = str(_PROJECT_ROOT)

# LM Studio / local API
LM_STUDIO_BASE_URL = "http://127.0.0.1:11434/v1"   # use 127.0.0.1, not localhost (Windows IPv6)
LM_STUDIO_API_KEY  = "lm-studio"
LM_STUDIO_MODEL    = "gpt"

API_NUM_THREADS    = 8

# -----------------------------------------------------------------------------
# Patch config.py so call_api uses the constants above
# -----------------------------------------------------------------------------
def _apply_global_config() -> None:
    config_path = _CODE_DIR / "config.py"
    if not config_path.exists():
        return
    text = config_path.read_text(encoding="utf-8")
    text = re.sub(r'''"base_url"\s*:\s*"[^"]*"''', f'"base_url": "{LM_STUDIO_BASE_URL}"', text)
    text = re.sub(r'''"api_key"\s*:\s*"[^"]*"''',  f'"api_key": "{LM_STUDIO_API_KEY}"',  text)
    text = re.sub(r'''"model"\s*:\s*"[^"]*"''',     f'"model": "{LM_STUDIO_MODEL}"',       text)
    config_path.write_text(text, encoding="utf-8")


# -----------------------------------------------------------------------------
# Module-level handles — filled by _import_modules()
# -----------------------------------------------------------------------------
_sys_gen = _u1_gen = _u2_gen = None
_call_api = _load_jsonl = _collect = _wrap_sql = _batch_eval = None
system_react = user_simulator_encoder = user_simulator_decoder = None


def _import_modules() -> None:
    """Import all pipeline functions after sys.path and config are set."""
    global _sys_gen, _u1_gen, _u2_gen
    global _call_api, _load_jsonl, _collect, _wrap_sql, _batch_eval
    global system_react, user_simulator_encoder, user_simulator_decoder

    import infer_api_system
    import infer_api_user_1
    import infer_api_user_2
    import collect_response as _cr
    from call_api import collect_response_from_api, load_jsonl
    import wrap_up_sql as _ws
    from eval_bird_interact_batch import batch_eval
    from bird_interact_conv.prompts.prompts import (
        system_react         as _sr,
        user_simulator_encoder as _ue,
        user_simulator_decoder as _ud,
    )

    _sys_gen    = infer_api_system.load_from_jsonl_dataset
    _u1_gen     = infer_api_user_1.load_from_jsonl_dataset
    _u2_gen     = infer_api_user_2.load_from_jsonl_dataset
    _collect    = _cr.merge_jsonl_by_instance_id
    _call_api   = collect_response_from_api
    _load_jsonl = load_jsonl
    _wrap_sql   = _ws.wrap_up_prompt
    _batch_eval = batch_eval

    system_react             = _sr
    user_simulator_encoder   = _ue
    user_simulator_decoder   = _ud


# -----------------------------------------------------------------------------
# Utility helpers
# -----------------------------------------------------------------------------
def nonempty(path: str) -> bool:
    p = Path(path)
    return p.exists() and p.stat().st_size > 0


def get_max_turn(jsonl_path: str) -> int:
    max_val = 0
    try:
        with open(jsonl_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    v = json.loads(line).get("max_turn", 0)
                    if isinstance(v, (int, float)) and int(v) > max_val:
                        max_val = int(v)
                except Exception:
                    pass
    except FileNotFoundError:
        pass
    return max_val


def log(phase: str, step: str, msg: str = "") -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    suffix = f"  {msg}" if msg else ""
    print(f"[{ts}] [{phase}] {step}{suffix}", flush=True)


# -----------------------------------------------------------------------------
# Step runners — each mirrors one block from run_gpt.sh
# -----------------------------------------------------------------------------
def run_system(*, turn_num, data_path, user_resp_path, collect_source,
               result_dir, model_name, DB_schema_path, external_kg_path,
               patience, phase, phase_label) -> None:
    prompt_out = os.path.join(result_dir, "system_interaction_prompt.jsonl")
    resp_out   = os.path.join(result_dir, "system_interaction_response.jsonl")
    merged_out = os.path.join(result_dir, "system_interaction.jsonl")

    log(phase_label, "System . Prompt Gen")
    _sys_gen(
        prompt_path=data_path,
        user_resp_path=user_resp_path,
        result_path=prompt_out,
        DB_schema_path=DB_schema_path,
        external_kg_path=external_kg_path,
        prompt_template=system_react,
        patience=patience,
        turn_i=turn_num,
        phase=phase,
    )

    if not nonempty(prompt_out):
        log(phase_label, "System . API Call", "SKIPPED (empty prompt file)")
        return

    log(phase_label, "System . API Call")
    data_list = _load_jsonl(prompt_out)
    prompts   = [d["prompt"] for d in data_list]
    _call_api(prompts, model_name, data_list, resp_out, num_threads=API_NUM_THREADS)

    log(phase_label, "System . Collect Response")
    _collect(
        source_path=collect_source,
        response_path=resp_out,
        output_path=merged_out,
    )


def run_user1(*, turn_num, prompt_source, collect_source, result_dir,
              model_name, sys_resp_path, DB_schema_path, phase_label) -> None:
    prompt_out = os.path.join(result_dir, "user_1_interaction_prompt.jsonl")
    resp_out   = os.path.join(result_dir, "user_1_interaction_response.jsonl")
    merged_out = os.path.join(result_dir, "user_1_interaction.jsonl")

    log(phase_label, "User-Sim-1 . Prompt Gen")
    _u1_gen(
        prompt_path=prompt_source,
        sys_resp_path=sys_resp_path,
        result_path=prompt_out,
        DB_schema_path=DB_schema_path,
        prompt_template=user_simulator_encoder,
        turn_i=turn_num,
    )

    if not nonempty(prompt_out):
        log(phase_label, "User-Sim-1 . API Call", "SKIPPED (empty prompt file)")
        return

    log(phase_label, "User-Sim-1 . API Call")
    data_list = _load_jsonl(prompt_out)
    prompts   = [d["prompt"] for d in data_list]
    _call_api(prompts, model_name, data_list, resp_out, num_threads=API_NUM_THREADS)

    log(phase_label, "User-Sim-1 . Collect Response")
    _collect(
        source_path=collect_source,
        response_path=resp_out,
        output_path=merged_out,
    )


def run_user2(*, turn_num, prompt_source, collect_source, result_dir,
              model_name, sys_resp_path, user1_resp_path, DB_schema_path,
              phase_label) -> None:
    prompt_out = os.path.join(result_dir, "user_2_interaction_prompt.jsonl")
    resp_out   = os.path.join(result_dir, "user_2_interaction_response.jsonl")
    merged_out = os.path.join(result_dir, "user_2_interaction.jsonl")

    log(phase_label, "User-Sim-2 . Prompt Gen")
    _u2_gen(
        prompt_path=prompt_source,
        sys_resp_path=sys_resp_path,
        user_1_resp_path=user1_resp_path,
        result_path=prompt_out,
        DB_schema_path=DB_schema_path,
        prompt_template=user_simulator_decoder,
        turn_i=turn_num,
    )

    if not nonempty(prompt_out):
        log(phase_label, "User-Sim-2 . API Call", "SKIPPED (empty prompt file)")
        return

    log(phase_label, "User-Sim-2 . API Call")
    data_list = _load_jsonl(prompt_out)
    prompts   = [d["prompt"] for d in data_list]
    _call_api(prompts, model_name, data_list, resp_out, num_threads=API_NUM_THREADS)

    log(phase_label, "User-Sim-2 . Collect Response")
    _collect(
        source_path=collect_source,
        response_path=resp_out,
        output_path=merged_out,
    )


def run_sql_extract(*, result_dir, sql_fname, follow_up_path=None,
                    phase_label) -> str:
    data_path  = os.path.join(result_dir, "system_interaction.jsonl")
    result_sql = os.path.join(result_dir, sql_fname)
    log(phase_label, f"SQL Extract -> {sql_fname}")

    instance_list = []
    if follow_up_path and nonempty(follow_up_path):
        with open(follow_up_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    instance_list.append(json.loads(line)["instance_id"])

    with open(data_path, encoding="utf-8") as fin, \
         open(result_sql, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            data = json.loads(line)
            modified = _wrap_sql(data)
            if not instance_list or data["instance_id"] in instance_list:
                fout.write(json.dumps(modified, ensure_ascii=False) + "\n")

    return result_sql


def run_eval(*, jsonl_path, phase_label) -> None:
    log(phase_label, f"Evaluation . {Path(jsonl_path).name}")
    _batch_eval(jsonl_path)


# -----------------------------------------------------------------------------
# Main pipeline  (mirrors run_gpt.sh exactly)
# -----------------------------------------------------------------------------
def run_pipeline(
    patience: int          = PATIENCE,
    system_model_name: str = SYSTEM_MODEL_NAME,
    US_model_name: str     = US_MODEL_NAME,
    project_root: str      = PROJECT_ROOT,
    dataset_name: str      = DATASET_NAME,
    fresh: bool            = False,
) -> None:
    _apply_global_config()
    _import_modules()

    result_dir = os.path.join(
        project_root, "bird_interact_conv", "results",
        f"patience_{patience}", system_model_name,
    )
    os.makedirs(result_dir, exist_ok=True)

    DB_schema_path   = os.path.join(
        project_root, "bird_interact_conv", "data",
        dataset_name, "[[DB_name]]", "[[DB_name]]_schema.txt",
    )
    external_kg_path = os.path.join(
        project_root, "bird_interact_conv", "data",
        dataset_name, "[[DB_name]]", "[[DB_name]]_kb.jsonl",
    )
    raw_data = os.path.join(
        project_root, "bird_interact_conv", "data",
        dataset_name, "bird_interact_data.jsonl",
    )

    def r(fname: str) -> str:
        return os.path.join(result_dir, fname)

    def existing_or_raw(fname: str) -> str:
        if fresh:
            return raw_data
        c = r(fname)
        return c if Path(c).exists() else raw_data

    # Fresh run: clear old JSONL outputs
    if fresh:
        for fname in [
            "system_interaction.jsonl",
            "system_interaction_prompt.jsonl",
            "system_interaction_response.jsonl",
            "user_1_interaction.jsonl",
            "user_1_interaction_prompt.jsonl",
            "user_1_interaction_response.jsonl",
            "user_2_interaction.jsonl",
            "user_2_interaction_prompt.jsonl",
            "user_2_interaction_response.jsonl",
        ]:
            fp = Path(r(fname))
            if fp.exists():
                fp.unlink()

    print(f"\n{'='*60}")
    print(f"  BIRD-Interact Pipeline  {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"  dataset   : {dataset_name}   patience : {patience}")
    print(f"  sys model : {system_model_name}   us model : {US_model_name}")
    print(f"  threads   : {API_NUM_THREADS}   fresh    : {fresh}")
    print(f"  results   : {result_dir}")
    print(f"{'='*60}\n")

    # =========================================================================
    # Phase 1 . Turn 1
    # =========================================================================
    phase = "Phase 1 . Turn 1"
    print(f"\n--- {phase} ---")
    run_system(
        turn_num=1,
        data_path=existing_or_raw("system_interaction.jsonl"),
        user_resp_path=raw_data,
        collect_source=raw_data,
        result_dir=result_dir,
        model_name=system_model_name,
        DB_schema_path=DB_schema_path,
        external_kg_path=external_kg_path,
        patience=patience,
        phase="amb",
        phase_label=phase,
    )

    if nonempty(r("system_interaction.jsonl")):
        run_user1(
            turn_num=1,
            prompt_source=existing_or_raw("user_1_interaction.jsonl"),
            collect_source=raw_data,
            result_dir=result_dir,
            model_name=US_model_name,
            sys_resp_path=r("system_interaction.jsonl"),
            DB_schema_path=DB_schema_path,
            phase_label=phase,
        )
        run_user2(
            turn_num=1,
            prompt_source=existing_or_raw("user_2_interaction.jsonl"),
            collect_source=raw_data,
            result_dir=result_dir,
            model_name=US_model_name,
            sys_resp_path=r("system_interaction.jsonl"),
            user1_resp_path=r("user_1_interaction.jsonl"),
            DB_schema_path=DB_schema_path,
            phase_label=phase,
        )
    else:
        print("  WARNING: system_interaction.jsonl empty -- skipping user-sim turn 1")

    # =========================================================================
    # Phase 1 . Remaining turns 2 ... max_turn-1
    # =========================================================================
    max_turn = get_max_turn(r("system_interaction.jsonl"))
    print(f"\nmax_turn = {max_turn}")

    for i in range(2, max_turn):
        phase = f"Phase 1 . Turn {i}"
        print(f"\n--- {phase} ---")
        run_system(
            turn_num=i,
            data_path=r("system_interaction.jsonl"),
            user_resp_path=r("user_2_interaction.jsonl"),
            collect_source=r("system_interaction.jsonl"),
            result_dir=result_dir,
            model_name=system_model_name,
            DB_schema_path=DB_schema_path,
            external_kg_path=external_kg_path,
            patience=patience,
            phase="amb",
            phase_label=phase,
        )
        if nonempty(r("system_interaction.jsonl")):
            run_user1(
                turn_num=i,
                prompt_source=r("user_1_interaction.jsonl"),
                collect_source=r("user_1_interaction.jsonl"),
                result_dir=result_dir,
                model_name=US_model_name,
                sys_resp_path=r("system_interaction.jsonl"),
                DB_schema_path=DB_schema_path,
                phase_label=phase,
            )
            run_user2(
                turn_num=i,
                prompt_source=r("user_2_interaction.jsonl"),
                collect_source=r("user_2_interaction.jsonl"),
                result_dir=result_dir,
                model_name=US_model_name,
                sys_resp_path=r("system_interaction.jsonl"),
                user1_resp_path=r("user_1_interaction.jsonl"),
                DB_schema_path=DB_schema_path,
                phase_label=phase,
            )

    # =========================================================================
    # Phase 1 . Final turn -> generate SQL
    # =========================================================================
    phase = f"Phase 1 . Final Turn {max_turn}"
    print(f"\n--- {phase} ---")
    run_system(
        turn_num=max_turn,
        data_path=r("system_interaction.jsonl"),
        user_resp_path=r("user_2_interaction.jsonl"),
        collect_source=r("system_interaction.jsonl"),
        result_dir=result_dir,
        model_name=system_model_name,
        DB_schema_path=DB_schema_path,
        external_kg_path=external_kg_path,
        patience=patience,
        phase="amb",
        phase_label=phase,
    )
    sql_path = run_sql_extract(result_dir=result_dir, sql_fname="sql_results.jsonl",
                               phase_label=phase)
    run_eval(jsonl_path=sql_path, phase_label=phase)

    # =========================================================================
    # Phase 1 Debug -- one more chance for SQL correction
    # =========================================================================
    phase = "Phase 1 Debug"
    print(f"\n--- {phase} ---")
    run_system(
        turn_num=max_turn,
        data_path=r("system_interaction.jsonl"),
        user_resp_path=r("sql_results_output_with_status.jsonl"),
        collect_source=r("system_interaction.jsonl"),
        result_dir=result_dir,
        model_name=system_model_name,
        DB_schema_path=DB_schema_path,
        external_kg_path=external_kg_path,
        patience=patience,
        phase="debug",
        phase_label=phase,
    )
    sql_path = run_sql_extract(result_dir=result_dir, sql_fname="sql_results_debug.jsonl",
                               phase_label=phase)
    run_eval(jsonl_path=sql_path, phase_label=phase)

    # =========================================================================
    # Phase 2 -- Follow-up question
    # =========================================================================
    phase = "Phase 2 . Follow-up"
    print(f"\n--- {phase} ---")
    run_system(
        turn_num=max_turn,
        data_path=r("system_interaction.jsonl"),
        user_resp_path=r("sql_results_debug_output_with_status.jsonl"),
        collect_source=r("system_interaction.jsonl"),
        result_dir=result_dir,
        model_name=system_model_name,
        DB_schema_path=DB_schema_path,
        external_kg_path=external_kg_path,
        patience=patience,
        phase="follow",
        phase_label=phase,
    )
    follow_up_path = r("system_interaction_prompt.jsonl")
    sql_path = run_sql_extract(result_dir=result_dir, sql_fname="sql_results_fu.jsonl",
                               follow_up_path=follow_up_path, phase_label=phase)
    run_eval(jsonl_path=sql_path, phase_label=phase)

    # =========================================================================
    # Phase 2 Debug -- follow-up SQL correction
    # =========================================================================
    phase = "Phase 2 Debug"
    print(f"\n--- {phase} ---")
    run_system(
        turn_num=max_turn,
        data_path=r("system_interaction.jsonl"),
        user_resp_path=r("sql_results_fu_output_with_status.jsonl"),
        collect_source=r("system_interaction.jsonl"),
        result_dir=result_dir,
        model_name=system_model_name,
        DB_schema_path=DB_schema_path,
        external_kg_path=external_kg_path,
        patience=patience,
        phase="debug",
        phase_label=phase,
    )
    sql_path = run_sql_extract(result_dir=result_dir, sql_fname="sql_results_fu_debug.jsonl",
                               follow_up_path=follow_up_path, phase_label=phase)
    run_eval(jsonl_path=sql_path, phase_label=phase)

    print(f"\n{'='*60}")
    print(f"  Pipeline complete   {datetime.now():%Y-%m-%d %H:%M:%S}")
    print(f"  Results : {result_dir}")
    print(f"{'='*60}\n")


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="BIRD-Interact pipeline runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--patience",          type=int, default=PATIENCE)
    parser.add_argument("--system_model_name", type=str, default=SYSTEM_MODEL_NAME)
    parser.add_argument("--US_model_name",     type=str, default=US_MODEL_NAME)
    parser.add_argument("--project_root",      type=str, default=PROJECT_ROOT)
    parser.add_argument("--dataset_name",      type=str, default=DATASET_NAME)
    parser.add_argument("--lm_url",  type=str, default=None,
                        help="Override LM Studio base URL")
    parser.add_argument("--lm_model",type=str, default=None,
                        help="Override LM Studio model name")
    parser.add_argument("--threads", type=int, default=None,
                        help="Override API_NUM_THREADS")
    parser.add_argument("--fresh", action="store_true", default=False,
                        help="Clear previous JSONL results before running")
    args = parser.parse_args()

    import __main__ as _m
    if args.lm_url:   _m.LM_STUDIO_BASE_URL = args.lm_url
    if args.lm_model: _m.LM_STUDIO_MODEL    = args.lm_model
    if args.threads:  _m.API_NUM_THREADS     = args.threads

    run_pipeline(
        patience=args.patience,
        system_model_name=args.system_model_name,
        US_model_name=args.US_model_name,
        project_root=args.project_root,
        dataset_name=args.dataset_name,
        fresh=args.fresh,
    )
