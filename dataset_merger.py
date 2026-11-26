#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataset Merger for Unsloth
==========================
A single-file desktop application that imports multiple LLM fine-tuning
datasets that use different file formats and different column layouts,
normalizes and cleans them, removes duplicates and merges everything into
ONE clean dataset file that can be used as the seed dataset for training
in Unsloth Desktop / Unsloth Studio.

Supported input file formats
    .jsonl / .ndjson   JSON Lines, one record per line
    .json              JSON array, HF-style {"train": [...]} objects,
                       or a single record object
    .csv / .tsv        comma- or tab-separated tables (header row required)
    .txt               raw text corpus; paragraphs separated by blank lines
                       become individual {"text": ...} records
    .parquet           Apache Parquet (requires the 'pyarrow' package)
    .xlsx / .xlsm      Excel workbooks (requires the 'openpyxl' package)

Recognized record layouts (auto-detected, manually overridable per file)
    Alpaca / Q&A       instruction / input / output and synonyms such as
                       question/answer, prompt/completion, user/assistant
    ShareGPT           conversations: [{"from": "human", "value": "..."},
                                       {"from": "gpt", "value": "..."}]
    ChatML / OpenAI    messages: [{"role": "user", "content": "..."},
                                  {"role": "assistant", "content": "..."}]
    DPO                prompt / chosen / rejected  (the 'chosen' answer is
                       kept, 'rejected' is dropped - logged in the report)
    Raw text           a text/content/body column, or .txt paragraphs
                       (kept as {"text": ...} rows for continued pretraining)

Role names are normalized (human/prompter/user -> user, gpt/bot/ai/model ->
assistant). Consecutive turns with the same role are merged. Conversations
without any assistant turn are dropped. Stringified JSON inside CSV/Excel
cells (a "conversations" column containing JSON text) is parsed
automatically. Vision-style content lists ([{"type":"text","text":...}])
are flattened to their text parts.

Output formats
    JSONL - ShareGPT conversations   (default, recommended for Unsloth)
    JSONL - ChatML / OpenAI messages
    JSONL - Alpaca instruction/output (single-turn rows only)
    JSON  - JSON array, ShareGPT schema
    CSV   - Alpaca columns (instruction, input, output)
    Parquet - ShareGPT schema (requires 'pyarrow')

Deduplication modes
    exact            removes conversations that are byte-identical
                     (default)
    first-question   additionally removes rows where the SAME question is
                     asked again even if the answer differs (compares the
                     first user message, case/whitespace-insensitive)

Usage
    GUI (no arguments):      python dataset_merger.py
    Command line:            python dataset_merger.py --cli -o merged.jsonl \
                                --format sharegpt --dedup exact FILE [FILE...]

Dependencies (all optional except the Python standard library)
    pip install ttkbootstrap pyarrow openpyxl
    ttkbootstrap  -> modern dark UI (falls back to plain tkinter ttk)
    pyarrow       -> .parquet input and output
    openpyxl      -> .xlsx input

Building a native executable with Nuitka
    Use the accompanying build_nuitka.sh, or directly:
        python -m nuitka --onefile --enable-plugin=tk-inter \
            --include-package=ttkbootstrap \
            --include-package-data=ttkbootstrap \
            --include-package-data=pyarrow \
            --nofollow-import-to=pyarrow.tests \
            --nofollow-import-to=numpy.f2py \
            --output-filename=dataset-merger dataset_merger.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import queue
import random
import re
import sys
import threading
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

# --------------------------------------------------------------------------
# Optional dependencies
# --------------------------------------------------------------------------
try:
    import pyarrow as _pa
    import pyarrow.parquet as _pq
except Exception:  # pragma: no cover
    _pa = None
    _pq = None

try:
    import openpyxl as _oxl
except Exception:  # pragma: no cover
    _oxl = None

# tkinter / ttkbootstrap are only needed for GUI mode.
try:
    import tkinter as tk
    from tkinter import filedialog, messagebox
    import tkinter.font as tkfont
    try:
        import ttkbootstrap as ttk
        HAS_TTKB = True
    except Exception:
        from tkinter import ttk
        HAS_TTKB = False
    HAS_TK = True
except Exception:  # pragma: no cover
    HAS_TK = False
    HAS_TTKB = False
    tk = None
    ttk = None

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
APP_NAME = "Dataset Merger for Unsloth"
APP_VERSION = "1.0.0"

# Unsloth upload limit reported in their GitHub discussions (per upload).
UPLOAD_LIMIT_BYTES = 50 * 1024 * 1024

SUPPORTED_EXTS = [
    ".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".txt",
    ".parquet", ".xlsx", ".xlsm",
]

# How speaker/role names found in datasets map to canonical roles.
ROLE_ALIASES = {
    "human": "user",
    "user": "user",
    "usr": "user",
    "prompter": "user",        # OpenAssistant style
    "client": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "bot": "assistant",
    "ai": "assistant",
    "chatgpt": "assistant",
    "model": "assistant",
    "system": "system",
}

# Canonical ShareGPT role names used on export (per Unsloth documentation).
SHAREGPT_FROM = {"user": "human", "assistant": "gpt", "system": "system"}

# Column-name synonyms (compared after normalization: lowercase, alnum only).
COLUMN_ALIASES = {
    "instruction": (
        "instruction", "instructions", "prompt", "query", "task",
        "question", "q", "user", "userprompt", "usermessage", "userquery",
        "request", "ask",
    ),
    "input": (
        "input", "context", "passage", "background", "supporting",
        "supportingpassage", "given", "source",
    ),
    "output": (
        "output", "answer", "response", "completion", "a", "assistant",
        "assistantmessage", "assistantresponse", "modelresponse", "target",
        "gpt", "reply", "answer1",
    ),
    "conversations": (
        "conversations", "conversation", "chat", "dialog", "dialogue",
        "turns", "chatlog", "history",
    ),
    "messages": ("messages", "messagelist", "msglist"),
    "text": (
        "text", "content", "body", "rawtext", "document", "doc", "corpus",
        "paragraph", "sentence", "chunk",
    ),
    "chosen": (
        "chosen", "chosenresponse", "preferred", "preferredresponse",
        "better", "betterresponse", "accepted", "acceptedresponse",
        "winner",
    ),
}

SCHEMA_LABELS = {
    "qa": "Alpaca / Q&A pair",
    "conversations": "Conversations (multi-turn)",
    "dpo": "DPO pairs",
    "text": "Raw text",
    "unknown": "Unknown",
}

# (format_id, description, file extension)
FORMATS = [
    ("sharegpt", "JSONL - ShareGPT (recommended)", ".jsonl"),
    ("chatml", "JSONL - ChatML / OpenAI messages", ".jsonl"),
    ("alpaca", "JSONL - Alpaca (single-turn)", ".jsonl"),
    ("json", "JSON - ShareGPT array", ".json"),
    ("csv", "CSV - Alpaca columns", ".csv"),
    ("parquet", "Parquet - ShareGPT", ".parquet"),
]
FORMAT_IDS = [f[0] for f in FORMATS]
FORMAT_EXT = {f[0]: f[2] for f in FORMATS}

CSV_FIELDS = ["instruction", "input", "output"]


# --------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------
def norm_key(k: Any) -> str:
    """Normalize a column name for comparison: lowercase, alphanumerics."""
    return re.sub(r"[^a-z0-9]+", "", str(k).lower())


def now_stamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


def content_str(value: Any) -> str:
    """Coerce any cell/field value into a clean string.

    - strings are stripped
    - vision-style content lists ([{"type":"text","text": ...}]) are
      flattened to their text parts
    - other lists/dicts are serialized as JSON (no data invented, no data lost)
    - bytes are decoded as UTF-8 when possible
    - None becomes ""
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (bytes, bytearray)):
        try:
            return value.decode("utf-8").strip()
        except Exception:
            return ""
    if isinstance(value, list):
        if value and all(isinstance(i, dict) for i in value):
            parts = []
            for i in value:
                if not isinstance(i, dict):
                    continue
                part = i.get("text")
                if part is None:
                    part = i.get("content")
                if isinstance(part, str) and part.strip():
                    parts.append(part.strip())
            if parts:
                return "\n".join(parts)
        try:
            return json.dumps(value, ensure_ascii=False)
        except Exception:
            return str(value)
    if isinstance(value, dict):
        try:
            return json.dumps(value, ensure_ascii=False)
        except Exception:
            return str(value)
    return str(value).strip()


def _maybe_json(value: Any) -> Any:
    """Parse a string that looks like serialized JSON into an object."""
    if isinstance(value, str):
        s = value.strip()
        if s[:1] in ("[", "{"):
            try:
                return json.loads(s)
            except Exception:
                return value
    return value


def conv_chars(conv: List[Dict[str, str]]) -> int:
    return sum(len(t.get("content", "")) for t in conv)


def _bump(stats: Dict[str, int], key: str) -> None:
    """Increment a counter that may not exist yet."""
    stats[key] = stats.get(key, 0) + 1


# --------------------------------------------------------------------------
# File readers - each returns a list of raw records (dicts)
# --------------------------------------------------------------------------
def read_jsonl(path: str, stats: Dict[str, Any]) -> List[dict]:
    records: List[dict] = []
    bad = 0
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                bad += 1
                if len(stats["error_samples"]) < 3:
                    stats["error_samples"].append(f"line {lineno}: invalid JSON")
                continue
            if isinstance(obj, dict):
                records.append(obj)
            elif isinstance(obj, list):
                # A bare list of turns on one line -> wrap it.
                records.append({"conversations": obj})
            else:
                bad += 1
    stats["errors"] += bad
    return records


def read_json(path: str, stats: Dict[str, Any]) -> List[dict]:
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [r for r in data if r is not None]
    if isinstance(data, dict):
        # Prefer standard split keys, then any list-of-dicts value.
        for k in ("train", "training", "data", "rows", "examples",
                  "records", "items", "conversations"):
            v = data.get(k)
            if isinstance(v, list):
                if k not in ("train", "training", "data"):
                    stats["notes"].append(
                        f'JSON object: using key "{k}" ({len(v)} rows)')
                else:
                    stats["notes"].append(
                        f'JSON object: using "{k}" split ({len(v)} rows)')
                return [r for r in v if r is not None]
        for k, v in data.items():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                stats["notes"].append(
                    f'JSON object: using key "{k}" ({len(v)} rows)')
                return [r for r in v if r is not None]
        return [data]  # a single record
    raise ValueError("unsupported JSON structure (not an object or array)")


def read_table(path: str, stats: Dict[str, Any]) -> List[dict]:
    """CSV / TSV with a header row."""
    delim = "\t" if path.lower().endswith(".tsv") else None
    records: List[dict] = []
    with open(path, "r", newline="", encoding="utf-8-sig",
              errors="replace") as f:
        if delim is None:
            sample = f.read(65536)
            f.seek(0)
            try:
                delim = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except Exception:
                delim = ","
        reader = csv.DictReader(f, delimiter=delim)
        for row in reader:
            if row is None:
                continue
            clean: Dict[str, Any] = {}
            for k, v in row.items():
                if k is None:       # extra fields overflow
                    continue
                key = str(k).strip()
                if key:
                    clean[key] = v
            if clean:
                records.append(clean)
    if records:
        cols = ", ".join(list(records[0].keys())[:8])
        stats["notes"].append(f"columns: {cols}")
    return records


def read_text_blocks(path: str, stats: Dict[str, Any]) -> List[dict]:
    """Raw text corpus: blank-line-separated paragraphs become records."""
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        text = f.read()
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    if len(blocks) <= 1:
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if len(lines) > 1:
            blocks = lines
            stats["notes"].append("no blank lines found: one record per line")
    stats["notes"].append(f"{len(blocks)} text blocks")
    return [{"text": b} for b in blocks]


def read_parquet(path: str, stats: Dict[str, Any]) -> List[dict]:
    if _pq is None:
        raise RuntimeError(
            "the 'pyarrow' package is required for .parquet files "
            "(pip install pyarrow)")
    table = _pq.read_table(path)
    records = table.to_pylist()
    if records:
        cols = ", ".join(list(records[0].keys())[:8])
        stats["notes"].append(f"columns: {cols}")
    return records


def read_xlsx(path: str, stats: Dict[str, Any]) -> List[dict]:
    if _oxl is None:
        raise RuntimeError(
            "the 'openpyxl' package is required for .xlsx files "
            "(pip install openpyxl)")
    wb = _oxl.load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb.active
        stats["notes"].append(f"sheet: {ws.title}")
        rows = ws.iter_rows(values_only=True)
        header = next(rows, None)
        if header is None:
            raise ValueError("the Excel sheet is empty")
        cols: List[str] = []
        for i, h in enumerate(header):
            cols.append(str(h).strip() if h is not None else f"col{i + 1}")
        records: List[dict] = []
        for r in rows:
            if r is None or all(v is None for v in r):
                continue
            rec = {}
            for i in range(min(len(cols), len(r))):
                rec[cols[i]] = r[i]
            for i in range(len(r), len(cols)):  # short rows
                rec[cols[i]] = None
            records.append(rec)
        return records
    finally:
        wb.close()


def load_records(path: str, stats: Dict[str, Any]) -> List[dict]:
    """Load any supported file into a list of raw record dicts."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".jsonl", ".ndjson"):
        return read_jsonl(path, stats)
    if ext == ".json":
        return read_json(path, stats)
    if ext in (".csv", ".tsv"):
        return read_table(path, stats)
    if ext == ".txt":
        return read_text_blocks(path, stats)
    if ext == ".parquet":
        return read_parquet(path, stats)
    if ext in (".xlsx", ".xlsm"):
        return read_xlsx(path, stats)
    raise ValueError(
        f"unsupported file type '{ext}'. Supported: "
        + ", ".join(SUPPORTED_EXTS))


# --------------------------------------------------------------------------
# Layout detection
# --------------------------------------------------------------------------
def _record_sample(records: List[dict], n: int = 200) -> List[dict]:
    return [r for r in records if isinstance(r, dict) and r][:n]


def _column_lookup(sample: List[dict]) -> Dict[str, str]:
    """Map normalized column name -> actual column name (first seen wins)."""
    lookup: Dict[str, str] = {}
    for r in sample:
        for k in r.keys():
            nk = norm_key(k)
            if nk and nk not in lookup:
                lookup[nk] = k
    return lookup


def _find_alias(lookup: Dict[str, str], alias_key: str) -> Optional[str]:
    for alias in COLUMN_ALIASES[alias_key]:
        if alias in lookup:
            return lookup[alias]
    return None


def _inner_turn_keys(sample: List[dict], container: str) -> Optional[Dict[str, str]]:
    """Find the role/content field names inside a conversation list."""
    for r in sample:
        v = _maybe_json(r.get(container))
        if not (isinstance(v, list) and v and isinstance(v[0], dict)):
            continue
        items = [i for i in v[:5] if isinstance(i, dict)]
        role_k = None
        content_k = None
        for cand in ("from", "role", "speaker", "sender", "author"):
            if any(cand in it for it in items):
                role_k = cand
                break
        for cand in ("value", "content", "text", "message"):
            if any(cand in it for it in items):
                content_k = cand
                break
        if role_k and content_k:
            return {"role": role_k, "content": content_k}
    return None


def detect_layout(records: List[dict]) -> Optional[Dict[str, Any]]:
    """Auto-detect the layout of a loaded dataset.

    Returns a mapping dict:
        {"schema": <id>, "cols": {...}}
    or None when nothing recognizable was found.
    """
    sample = _record_sample(records)
    if not sample:
        return None
    lookup = _column_lookup(sample)

    # 1) A column holding a list of turns (ShareGPT / ChatML containers).
    container = None
    for alias_key in ("conversations", "messages"):
        container = _find_alias(lookup, alias_key)
        if container:
            inner = _inner_turn_keys(sample, container)
            if inner:
                return {
                    "schema": "conversations",
                    "cols": {
                        "container": container,
                        "role": inner["role"],
                        "content": inner["content"],
                    },
                }

    # 2) DPO preference data.
    prompt_c = _find_alias(lookup, "instruction")
    chosen_c = _find_alias(lookup, "chosen")
    if prompt_c and chosen_c:
        return {
            "schema": "dpo",
            "cols": {"prompt": prompt_c, "chosen": chosen_c},
        }

    # 3) Instruction / question  ->  answer  pairs (covers Alpaca and friends).
    output_c = _find_alias(lookup, "output")
    if prompt_c and output_c:
        return {
            "schema": "qa",
            "cols": {
                "user": prompt_c,
                "context": _find_alias(lookup, "input"),
                "assistant": output_c,
            },
        }

    # 4) A raw text column.
    text_c = _find_alias(lookup, "text")
    if text_c:
        return {"schema": "text", "cols": {"text": text_c}}

    # 5) Single-column tables are treated as raw text.
    if all(len(r) == 1 for r in sample[:20]):
        only = list(sample[0].keys())[0]
        return {"schema": "text", "cols": {"text": only}}

    return None


def guess_cols(records: List[dict], schema: str) -> Dict[str, Optional[str]]:
    """Best-effort column suggestions for a given schema (mapping dialog)."""
    sample = _record_sample(records)
    lookup = _column_lookup(sample)
    if schema == "qa":
        return {
            "user": _find_alias(lookup, "instruction"),
            "context": _find_alias(lookup, "input"),
            "assistant": _find_alias(lookup, "output"),
        }
    if schema == "conversations":
        container = None
        for alias_key in ("conversations", "messages"):
            container = _find_alias(lookup, alias_key)
            if container:
                break
        inner = _inner_turn_keys(sample, container) if container else None
        return {
            "container": container,
            "role": inner["role"] if inner else "from",
            "content": inner["content"] if inner else "value",
        }
    if schema == "dpo":
        return {
            "prompt": _find_alias(lookup, "instruction"),
            "chosen": _find_alias(lookup, "chosen"),
        }
    if schema == "text":
        return {"text": _find_alias(lookup, "text")}
    return {}


# --------------------------------------------------------------------------
# Conversion to the canonical internal form
# canonical conversation: [{"role": "user"|"assistant"|"system",
#                           "content": str}, ...]
# --------------------------------------------------------------------------
def convert_source(records: List[dict], layout: Dict[str, Any],
                   stats: Dict[str, int]) -> Tuple[List[List[dict]], List[str]]:
    """Convert raw records into canonical conversations + raw texts."""
    schema = layout["schema"]
    cols = layout["cols"]
    convs: List[List[dict]] = []
    texts: List[str] = []

    for rec in records:
        if not isinstance(rec, dict):
            _bump(stats, "non_dict_rows")
            continue

        if schema == "qa":
            user = content_str(rec.get(cols["user"]))
            ctx = (content_str(rec.get(cols["context"]))
                   if cols.get("context") else "")
            assistant = content_str(rec.get(cols["assistant"]))
            if ctx:
                user = f"{user}\n\n{ctx}" if user else ctx
            if not user:
                _bump(stats, "dropped_no_prompt")
                continue
            if not assistant:
                _bump(stats, "dropped_no_answer")
                continue
            convs.append([
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ])

        elif schema == "conversations":
            turns_raw = _maybe_json(rec.get(cols["container"]))
            if not isinstance(turns_raw, list):
                _bump(stats, "dropped_bad_container")
                continue
            turns: List[Dict[str, str]] = []
            bad_turn = False
            for item in turns_raw:
                if not isinstance(item, dict):
                    bad_turn = True
                    continue
                role_raw = norm_key(item.get(cols["role"]))
                role = ROLE_ALIASES.get(role_raw)
                if role is None:
                    role = "user"
                    _bump(stats, "unknown_roles")
                content = content_str(item.get(cols["content"]))
                turns.append({"role": role, "content": content})
            if bad_turn:
                _bump(stats, "dropped_bad_turns")
            if not turns:
                _bump(stats, "dropped_bad_container")
                continue
            convs.append(turns)

        elif schema == "dpo":
            user = content_str(rec.get(cols["prompt"]))
            chosen = content_str(rec.get(cols["chosen"]))
            if not user or not chosen:
                _bump(stats, "dropped_no_prompt")
                continue
            _bump(stats, "dpo_rows")
            convs.append([
                {"role": "user", "content": user},
                {"role": "assistant", "content": chosen},
            ])

        elif schema == "text":
            t = content_str(rec.get(cols["text"]))
            if not t:
                _bump(stats, "dropped_empty_text")
                continue
            texts.append(t)

    return convs, texts


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
def clean_conversation(turns: List[Dict[str, str]],
                       stats: Dict[str, int]) -> Optional[List[Dict[str, str]]]:
    """Strip, drop empty turns, merge consecutive same-role turns.

    Returns None when the conversation has no assistant turn (nothing to
    train on) - such rows are counted and dropped.
    """
    out: List[Dict[str, str]] = []
    for t in turns:
        if not isinstance(t, dict):
            _bump(stats, "dropped_bad_turns")
            continue
        raw_content = t.get("content")
        content = (raw_content.strip() if isinstance(raw_content, str)
                   else content_str(raw_content))
        if not content:
            _bump(stats, "dropped_empty_turns")
            continue
        role = t.get("role") or "user"
        if out and out[-1]["role"] == role:
            out[-1]["content"] = f'{out[-1]["content"]}\n\n{content}'
            _bump(stats, "merged_turns")
        else:
            out.append({"role": role, "content": content})
    if not out:
        _bump(stats, "dropped_empty")
        return None
    if not any(t["role"] == "assistant" for t in out):
        _bump(stats, "dropped_no_assistant")
        return None
    return out


# --------------------------------------------------------------------------
# Deduplication and filtering
# --------------------------------------------------------------------------
def conv_key(conv: List[Dict[str, str]], mode: str) -> str:
    if mode == "first-question":
        first_user = next(
            (t["content"] for t in conv if t["role"] == "user"), None)
        if first_user is not None:
            raw = "q:" + re.sub(r"\s+", " ", first_user.lower()).strip()
        else:
            raw = json.dumps(
                [[t["role"], t["content"]] for t in conv], ensure_ascii=False)
    else:  # exact
        raw = json.dumps(
            [[t["role"], t["content"]] for t in conv], ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def dedup_convs(convs: List[List[dict]], mode: str) -> Tuple[List[List[dict]], int]:
    seen: set = set()
    out: List[List[dict]] = []
    removed = 0
    for c in convs:
        k = conv_key(c, mode)
        if k in seen:
            removed += 1
        else:
            seen.add(k)
            out.append(c)
    return out, removed


def dedup_texts(texts: List[str]) -> Tuple[List[str], int]:
    seen: set = set()
    out: List[str] = []
    removed = 0
    for t in texts:
        k = hashlib.sha1(t.encode("utf-8")).hexdigest()
        if k in seen:
            removed += 1
        else:
            seen.add(k)
            out.append(t)
    return out, removed


# --------------------------------------------------------------------------
# Output builders
# --------------------------------------------------------------------------
def build_rows(convs: List[List[dict]], texts: List[str], fmt: str,
               stats: Dict[str, int]) -> List[dict]:
    """Build the final row dicts for the chosen output format."""
    rows: List[dict] = []

    if fmt in ("sharegpt", "json", "parquet", "chatml"):
        for conv in convs:
            if fmt == "chatml":
                rows.append({"messages": [
                    {"role": t["role"], "content": t["content"]}
                    for t in conv]})
            else:
                rows.append({"conversations": [
                    {"from": SHAREGPT_FROM.get(t["role"], t["role"]),
                     "value": t["content"]}
                    for t in conv]})
        if texts:
            if fmt == "parquet":
                # Parquet needs a uniform row schema; raw-text rows would
                # break the column structure, so they are skipped.
                stats["skipped_text_rows"] = stats.get("skipped_text_rows", 0) + len(texts)
            else:
                for t in texts:
                    rows.append({"text": t})
        return rows

    if fmt in ("alpaca", "csv"):
        for conv in convs:
            system = [t["content"] for t in conv if t["role"] == "system"]
            users = [t for t in conv if t["role"] == "user"]
            assists = [t for t in conv if t["role"] == "assistant"]
            if len(users) != 1 or len(assists) != 1:
                _bump(stats, "skipped_multiturn")
                continue
            instruction = (
                ("\n\n".join(system) + "\n\n") if system else ""
            ) + users[0]["content"]
            rows.append({
                "instruction": instruction,
                "input": "",
                "output": assists[0]["content"],
            })
        if texts:
            stats["skipped_text_rows"] = stats.get("skipped_text_rows", 0) + len(texts)
        return rows

    raise ValueError(f"unknown output format: {fmt}")


def write_rows(rows: List[dict], fmt: str, path: str) -> None:
    if fmt in ("sharegpt", "chatml", "alpaca"):
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False))
                f.write("\n")
    elif fmt == "json":
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False)
    elif fmt == "csv":
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})
    elif fmt == "parquet":
        if _pq is None:
            raise RuntimeError(
                "the 'pyarrow' package is required for Parquet output "
                "(pip install pyarrow)")
        table = _pa.Table.from_pylist(rows)
        _pq.write_table(table, path)
    else:
        raise ValueError(f"unknown output format: {fmt}")


# --------------------------------------------------------------------------
# Merge engine (shared by GUI and CLI)
# --------------------------------------------------------------------------
@dataclass
class MergeOptions:
    fmt: str = "sharegpt"          # sharegpt|chatml|alpaca|json|csv|parquet
    dedup: str = "exact"           # exact | first-question
    shuffle: bool = True
    seed: int = 42
    eval_pct: int = 0              # 0..50
    min_chars: int = 0             # 0 = disabled
    max_chars: int = 0             # 0 = disabled


DETAIL_LABELS = {
    "non_dict_rows": "non-dict rows skipped",
    "dropped_no_prompt": "rows without a question/prompt dropped",
    "dropped_no_answer": "rows without an answer dropped",
    "dropped_bad_container": "rows with an unreadable conversation dropped",
    "dropped_bad_turns": "malformed turns dropped",
    "dropped_empty_turns": "empty turns dropped",
    "merged_turns": "consecutive same-role turns merged",
    "unknown_roles": "unknown role names mapped to 'user'",
    "dpo_rows": "DPO rows converted (chosen kept, rejected dropped)",
    "dropped_empty_text": "empty text rows dropped",
    "dropped_no_assistant": "conversations without an assistant reply dropped",
    "dropped_empty": "empty conversations dropped",
}


def run_merge(sources: List[Tuple[str, List[dict], Optional[Dict[str, Any]]]],
              opts: MergeOptions,
              emit: Callable[[str, Any], None]) -> Dict[str, Any]:
    """Merge all sources into one clean dataset.

    sources: list of (display name, raw records, layout mapping or None)
    emit:    callback emit("log", str) / emit("progress", percent)
    Returns a result dict with stats, written paths and preview rows.
    """
    total_convs: List[List[dict]] = []
    total_texts: List[str] = []
    n_sources = len(sources)

    # ---- convert + clean every source -------------------------------------
    for idx, (name, records, layout) in enumerate(sources):
        pct = 5 + 40 * (idx / max(1, n_sources))
        emit("progress", pct)
        if layout is None:
            emit("log", f"[{name}] SKIPPED - layout unknown and no manual "
                        "mapping set")
            continue
        fstats: Dict[str, int] = {}
        convs, texts = convert_source(records, layout, fstats)
        cleaned: List[List[dict]] = []
        for conv in convs:
            c = clean_conversation(conv, fstats)
            if c:
                cleaned.append(c)
        total_convs.extend(cleaned)
        total_texts.extend(texts)
        emit("log", f"[{name}] {len(records)} rows in "
                    f"({SCHEMA_LABELS.get(layout['schema'], layout['schema'])})"
                    f" -> {len(cleaned)} conversations"
                    + (f", {len(texts)} text rows" if texts else ""))
        details = [f"{v} {DETAIL_LABELS[k]}" for k, v in sorted(fstats.items())
                   if v]
        if details:
            emit("log", f"    details: " + "; ".join(details))
    emit("progress", 50)

    convs_in = len(total_convs)
    texts_in = len(total_texts)
    emit("log", f"Loaded {convs_in} conversations and {texts_in} raw-text "
                f"rows from {n_sources} file(s)")

    if not total_convs and not total_texts:
        raise RuntimeError(
            "nothing to merge - no usable rows were found in the input files")

    # ---- length filters ----------------------------------------------------
    filter_removed = 0
    if opts.min_chars > 0 or opts.max_chars > 0:
        def keep(c: List[dict]) -> bool:
            n = conv_chars(c)
            if opts.min_chars > 0 and n < opts.min_chars:
                return False
            if opts.max_chars > 0 and n > opts.max_chars:
                return False
            return True
        total_convs = [c for c in total_convs if keep(c)]
        filter_removed = convs_in - len(total_convs)
        if filter_removed:
            emit("log", f"Length filter removed {filter_removed} "
                        "conversation(s)")
    emit("progress", 58)

    # ---- deduplication -----------------------------------------------------
    total_convs, dedup_convs_removed = dedup_convs(total_convs, opts.dedup)
    total_texts, dedup_texts_removed = dedup_texts(total_texts)
    dedup_removed = dedup_convs_removed + dedup_texts_removed
    emit("log", f"Deduplication ({opts.dedup}): {dedup_removed} duplicate "
                f"row(s) removed -> {len(total_convs)} conversations, "
                f"{len(total_texts)} text rows")
    emit("progress", 66)

    # ---- build output rows + shuffle ---------------------------------------
    bstats: Dict[str, int] = {}
    rows = build_rows(total_convs, total_texts, opts.fmt, bstats)
    for k, v in bstats.items():
        if v:
            label = ("multi-turn conversations skipped (Alpaca/CSV export "
                     "is single-turn only)" if k == "skipped_multiturn"
                     else "raw-text rows skipped (not representable in this "
                          "output format)")
            emit("log", f"    {v} {label}")
    emit("progress", 72)

    if opts.shuffle:
        rng = random.Random(opts.seed)
        rng.shuffle(rows)
        emit("log", f"Shuffled rows (seed {opts.seed})")

    # ---- optional train/eval split -----------------------------------------
    total_chars = sum(conv_chars(c) for c in total_convs) + \
        sum(len(t) for t in total_texts)
    tokens_est = total_chars // 4

    out_paths: List[str] = []
    base, _ext = os.path.splitext(opts.out_path)
    ext = FORMAT_EXT[opts.fmt]
    if opts.eval_pct and 0 < opts.eval_pct <= 50:
        n_eval = round(len(rows) * opts.eval_pct / 100)
        n_eval = min(n_eval, len(rows) - 1) if len(rows) > 1 else 0
        eval_rows = rows[:n_eval]
        train_rows = rows[n_eval:]
        train_path = f"{base}_train{ext}"
        eval_path = f"{base}_eval{ext}"
        emit("progress", 80)
        write_rows(train_rows, opts.fmt, train_path)
        write_rows(eval_rows, opts.fmt, eval_path)
        out_paths = [train_path, eval_path]
        emit("log", f"Split: {len(train_rows)} train rows + {len(eval_rows)} "
                    f"eval rows")
    else:
        emit("progress", 80)
        write_rows(rows, opts.fmt, opts.out_path)
        out_paths = [opts.out_path]

    emit("progress", 92)

    # ---- report -------------------------------------------------------------
    result: Dict[str, Any] = {
        "paths": [],
        "rows": len(rows),
        "convs": len(total_convs),
        "texts": len(total_texts),
        "convs_in": convs_in,
        "texts_in": texts_in,
        "dedup_removed": dedup_removed,
        "filter_removed": filter_removed,
        "tokens_est": tokens_est,
        "preview": rows[:5],
        "fmt": opts.fmt,
    }
    total_size = 0
    for p in out_paths:
        size = os.path.getsize(p)
        total_size += size
        result["paths"].append((p, size))
        size_h = f"{size / 1024 / 1024:.2f} MB" if size >= 1024 * 1024 \
            else f"{size / 1024:.1f} KB"
        if len(out_paths) == 1:
            emit("log", f"Wrote {os.path.basename(p)} - {size_h} "
                        f"({len(rows)} rows)")
        else:
            n = len(eval_rows) if p == eval_path else len(train_rows)
            emit("log", f"Wrote {os.path.basename(p)} - {size_h} ({n} rows)")
    result["total_size"] = total_size
    emit("log", f"Result: {len(rows)} rows | "
                f"~{tokens_est:,} tokens (chars/4 estimate) | "
                f"{len(total_convs)} conversations + {len(total_texts)} text "
                f"rows")
    if total_size > UPLOAD_LIMIT_BYTES:
        emit("log", f"WARNING: total output is above the ~50 MB per-upload "
                    f"limit reported for Unsloth. Consider splitting the "
                    f"file or hosting it on Hugging Face.")
    else:
        emit("log", "Unsloth upload limit (~50 MB per file): OK")
    emit("progress", 100)
    return result


# --------------------------------------------------------------------------
# Command line interface
# --------------------------------------------------------------------------
def _expand_paths(args: List[str]) -> List[str]:
    """Expand directories into the supported files they contain."""
    out: List[str] = []
    for a in args:
        if os.path.isdir(a):
            for root, _dirs, files in os.walk(a):
                for fn in sorted(files):
                    if os.path.splitext(fn)[1].lower() in SUPPORTED_EXTS:
                        out.append(os.path.join(root, fn))
        else:
            out.append(a)
    return out


def cli_main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="dataset_merger.py --cli",
        description="Merge multiple fine-tuning datasets (different formats "
                    "and layouts) into one clean dataset for Unsloth.",
        epilog="examples:\n"
               "  python dataset_merger.py --cli -o merged.jsonl data/*.jsonl\n"
               "  python dataset_merger.py --cli --format chatml --dedup "
               "first-question -o out.jsonl a.csv b.parquet\n",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+",
                        help="input files or directories")
    parser.add_argument("-o", "--output", default="merged_dataset.jsonl",
                        help="output file (default: merged_dataset.jsonl)")
    parser.add_argument("--format", default="sharegpt",
                        choices=FORMAT_IDS,
                        help="output format (default: sharegpt)")
    parser.add_argument("--dedup", default="exact",
                        choices=["exact", "first-question"],
                        help="deduplication mode (default: exact)")
    parser.add_argument("--no-shuffle", action="store_true",
                        help="keep input order instead of shuffling")
    parser.add_argument("--seed", type=int, default=42,
                        help="shuffle seed (default: 42)")
    parser.add_argument("--eval", type=int, default=0, metavar="PCT",
                        help="also write a _train/_eval split with PCT "
                             "percent eval rows (default: 0 = single file)")
    parser.add_argument("--min-chars", type=int, default=0,
                        help="drop conversations shorter than this many "
                             "characters (default: 0 = off)")
    parser.add_argument("--max-chars", type=int, default=0,
                        help="drop conversations longer than this many "
                             "characters (default: 0 = off)")
    parser.add_argument("--version", action="version",
                        version=f"{APP_NAME} {APP_VERSION}")
    args = parser.parse_args(argv)

    def emit(kind: str, value: Any) -> None:
        if kind == "log":
            print(value)
        # progress is not shown in CLI mode

    paths = _expand_paths(args.files)
    if not paths:
        print("error: no input files given", file=sys.stderr)
        return 1

    sources: List[Tuple[str, List[dict], Optional[Dict[str, Any]]]] = []
    for p in paths:
        if not os.path.isfile(p):
            print(f"error: file not found: {p}", file=sys.stderr)
            return 1
        stats: Dict[str, Any] = {"errors": 0, "error_samples": [],
                                 "notes": []}
        try:
            records = load_records(p, stats)
        except Exception as e:
            print(f"error: cannot read {p}: {e}", file=sys.stderr)
            return 1
        layout = detect_layout(records)
        name = os.path.basename(p)
        if layout is None:
            print(f"warning: could not detect the layout of {name} - "
                  f"SKIPPED (open the GUI to map its columns manually)")
        sources.append((name, records, layout))
        for note in stats["notes"]:
            print(f"  [{name}] {note}")
        if stats["errors"]:
            print(f"  [{name}] {stats['errors']} bad line(s) skipped: "
                  + "; ".join(stats["error_samples"]))

    usable = [s for s in sources if s[2] is not None]
    if not usable:
        print("error: no input file had a recognizable layout", file=sys.stderr)
        return 1

    opts = MergeOptions(
        fmt=args.format,
        dedup=args.dedup,
        shuffle=not args.no_shuffle,
        seed=args.seed,
        eval_pct=max(0, min(50, args.eval)),
        min_chars=max(0, args.min_chars),
        max_chars=max(0, args.max_chars),
    )
    opts.out_path = os.path.abspath(os.path.expanduser(args.output))

    out_dir = os.path.dirname(opts.out_path) or "."
    if not os.path.isdir(out_dir):
        print(f"error: output directory does not exist: {out_dir}",
              file=sys.stderr)
        return 1

    print(f"{APP_NAME} {APP_VERSION} - merging {len(usable)} file(s)")
    try:
        result = run_merge(sources, opts, emit)
    except Exception as e:
        print(f"error: merge failed: {e}", file=sys.stderr)
        if os.environ.get("MERGER_DEBUG"):
            traceback.print_exc()
        return 1

    print("\nDone.")
    for p, size in result["paths"]:
        print(f"  {p}  ({size:,} bytes)")
    return 0


# --------------------------------------------------------------------------
# Graphical user interface
# --------------------------------------------------------------------------
LOG_BG = "#141414"
LOG_FG = "#d4d4d4"


def mk(cls: Any, parent: Any, **kw: Any) -> Any:
    """Create a ttk/ttkbootstrap widget, dropping bootstyle on plain ttk."""
    if not HAS_TTKB:
        kw.pop("bootstyle", None)
    return cls(parent, **kw)


def make_root() -> Any:
    if HAS_TTKB:
        root = ttk.Window(title=f"{APP_NAME} {APP_VERSION}",
                          themename="darkly")
    else:
        root = tk.Tk()
        root.title(f"{APP_NAME} {APP_VERSION}")
        style = ttk.Style(root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        bg, fg, field = "#2b2b2b", "#eeeeee", "#3c3f41"
        style.configure(".", background=bg, foreground=fg,
                        fieldbackground=field)
        for w in ("TFrame", "TLabel", "TLabelFrame", "TNotebook",
                  "TLabelframe.Label", "TCheckbutton", "TRadiobutton"):
            style.configure(w, background=bg, foreground=fg)
        style.configure("TButton", background=field, foreground=fg,
                        padding=6)
        style.map("TButton", background=[("active", "#4b5054")])
        style.configure("TEntry", fieldbackground=field, foreground=fg)
        style.configure("TCombobox", fieldbackground=field, foreground=fg)
        style.configure("Treeview", background="#1e1e1e",
                        fieldbackground="#1e1e1e", foreground="#d4d4d4")
        style.configure("Treeview.Heading", background=field, foreground=fg)
        root.configure(bg=bg)
    root.geometry("1180x800")
    root.minsize(960, 640)
    return root


@dataclass
class SourceEntry:
    path: str
    records: List[dict] = field(default_factory=list)
    layout: Optional[Dict[str, Any]] = None
    override: Optional[Dict[str, Any]] = None
    status: str = "loading"          # loading | ok | error
    error: str = ""
    notes: List[str] = field(default_factory=list)

    @property
    def effective_layout(self) -> Optional[Dict[str, Any]]:
        return self.override or self.layout

    @property
    def name(self) -> str:
        return os.path.basename(self.path)

    def layout_label(self) -> str:
        m = self.effective_layout
        if m is None:
            return "Unknown" if self.status == "ok" else "-"
        base = SCHEMA_LABELS.get(m["schema"], m["schema"])
        return base + (" (manual)" if self.override else "")


SCHEMA_FIELDS = {
    "qa": [
        ("user", "Question / instruction column", True),
        ("context", "Context / input column (optional)", False),
        ("assistant", "Answer / output column", True),
    ],
    "conversations": [
        ("container", "Column holding the conversation list", True),
        ("role", "Role field inside each turn", True),
        ("content", "Content field inside each turn", True),
    ],
    "dpo": [
        ("prompt", "Prompt column", True),
        ("chosen", "Chosen answer column", True),
    ],
    "text": [
        ("text", "Text column", True),
    ],
}
SCHEMA_ORDER = ["qa", "conversations", "dpo", "text"]


class MappingDialog:
    """Modal dialog to view/override how one file's columns are interpreted."""

    def __init__(self, parent: Any, entry: SourceEntry) -> None:
        self.entry = entry
        self.result: Optional[Dict[str, Any]] = None

        self.top = tk.Toplevel(parent)
        self.top.title(f"Column mapping - {entry.name}")
        self.top.transient(parent)
        self.top.geometry("680x620")
        self.top.grab_set()
        self.top.configure(bg="#222222" if not HAS_TTKB
                           else self.top.cget("bg"))

        body = mk(ttk.Frame, self.top, padding=12)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(2, weight=1)

        mk(ttk.Label, body,
           text=f"File: {entry.path}   ({len(entry.records)} rows)",
           wraplength=640).grid(row=0, column=0, columnspan=2, sticky="w")

        mk(ttk.Label, body, text="First record (raw):").grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(8, 2))
        self.raw_text = tk.Text(body, height=9, width=76, wrap="none",
                                bg=LOG_BG, fg=LOG_FG,
                                insertbackground=LOG_FG, relief="flat")
        self.raw_text.grid(row=2, column=0, columnspan=2, sticky="nsew")
        sample = entry.records[0] if entry.records else {}
        try:
            raw = json.dumps(sample, ensure_ascii=False, indent=2,
                             default=str)
        except Exception:
            raw = str(sample)
        self.raw_text.insert("1.0", raw[:3000])
        self.raw_text.configure(state="disabled")

        mk(ttk.Label, body, text="Record layout:").grid(
            row=3, column=0, sticky="w", pady=(10, 0))
        current = (entry.effective_layout or {}).get("schema", "qa")
        current = current if current in SCHEMA_ORDER else "qa"
        self.schema_var = tk.StringVar(value=SCHEMA_LABELS[current])
        schema_box = mk(ttk.Combobox, body, textvariable=self.schema_var,
                        state="readonly",
                        values=[SCHEMA_LABELS[s] for s in SCHEMA_ORDER])
        schema_box.grid(row=3, column=1, sticky="ew", pady=(10, 0))
        schema_box.bind("<<ComboboxSelected>>", lambda e: self._rebuild())

        self.fields_frame = mk(ttk.Frame, body)
        self.fields_frame.grid(row=4, column=0, columnspan=2, sticky="nsew",
                               pady=(8, 0))
        self.fields_frame.columnconfigure(1, weight=1)

        # Column names found in the file, for the dropdown suggestions.
        lookup: Dict[str, str] = {}
        for r in _record_sample(entry.records, 100):
            for k in r.keys():
                nk = norm_key(k)
                if nk and nk not in lookup:
                    lookup[nk] = k
        self.columns = sorted(set(lookup.values()))

        self._boxes: Dict[str, tk.StringVar] = {}
        self._rebuild(initial_schema=current)

        btns = mk(ttk.Frame, body)
        btns.grid(row=5, column=0, columnspan=2, sticky="e", pady=(12, 0))
        mk(ttk.Button, btns, text="Cancel",
           command=self.top.destroy).pack(side="right", padx=(8, 0))
        mk(ttk.Button, btns, text="Apply mapping", bootstyle="success",
           command=self._apply).pack(side="right")

    def _rebuild(self, initial_schema: Optional[str] = None) -> None:
        schema = initial_schema
        if schema is None:
            label = self.schema_var.get()
            schema = next((s for s in SCHEMA_ORDER
                           if SCHEMA_LABELS[s] == label), "qa")
        for w in self.fields_frame.winfo_children():
            w.destroy()
        self._boxes.clear()

        guesses = guess_cols(self.entry.records, schema)
        if self.entry.effective_layout and \
                self.entry.effective_layout.get("schema") == schema:
            guesses = dict(self.entry.effective_layout.get("cols", {}))

        turn_field_values = self.columns + [
            "from", "role", "speaker", "sender", "author",
            "value", "content", "text", "message",
        ]
        for row, (key, label, _required) in enumerate(
                SCHEMA_FIELDS[schema]):
            mk(ttk.Label, self.fields_frame, text=label).grid(
                row=row, column=0, sticky="w", pady=3)
            var = tk.StringVar(value=guesses.get(key) or "")
            self._boxes[key] = var
            values = (turn_field_values if key in ("role", "content")
                      else self.columns)
            box = mk(ttk.Combobox, self.fields_frame, textvariable=var,
                     values=values)
            box.grid(row=row, column=1, sticky="ew", pady=3, padx=(8, 0))

    def _apply(self) -> None:
        label = self.schema_var.get()
        schema = next((s for s in SCHEMA_ORDER
                       if SCHEMA_LABELS[s] == label), "qa")
        cols: Dict[str, Optional[str]] = {}
        missing = []
        for key, _label, required in SCHEMA_FIELDS[schema]:
            value = self._boxes[key].get().strip()
            if not value and required:
                missing.append(_label)
            cols[key] = value or None
        if missing:
            messagebox.showwarning(
                "Missing mapping", "Please fill in:\n- " + "\n- ".join(missing),
                parent=self.top)
            return
        if schema == "conversations" and cols["container"] is None:
            messagebox.showwarning("Missing mapping",
                                   "Please choose the conversation column.",
                                   parent=self.top)
            return
        self.result = {"schema": schema, "cols": cols}
        self.top.destroy()


class MergerApp:
    def __init__(self, root: Any) -> None:
        self.root = root
        self.sources: List[SourceEntry] = []
        self.q: "queue.Queue[Tuple[Any, ...]]" = queue.Queue()
        self.merging = False

        base_font = tkfont.nametofont("TkDefaultFont")
        self.title_font = base_font.copy()
        self.title_font.configure(size=15, weight="bold")
        self.small_font = base_font.copy()
        self.small_font.configure(size=9)

        self._build_ui()
        self.root.after(80, self._poll)
        self.log(f"{APP_NAME} {APP_VERSION}")
        if not HAS_TTKB:
            self.log("note: ttkbootstrap not installed - using the plain "
                     "tkinter theme (pip install ttkbootstrap for the "
                     "modern dark UI)")
        if _pq is None:
            self.log("note: pyarrow not installed - Parquet input/output "
                     "disabled (pip install pyarrow)")
        if _oxl is None:
            self.log("note: openpyxl not installed - Excel input disabled "
                     "(pip install openpyxl)")
        self.log("Add dataset files, check the detected layouts "
                 "(double-click a row to fix them), then press Merge.")

    # ---------------- UI construction ----------------
    def _build_ui(self) -> None:
        main = mk(ttk.Frame, self.root, padding=12)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(1, weight=3)
        main.rowconfigure(3, weight=3)

        # header
        header = mk(ttk.Frame, main)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        mk(ttk.Label, header, text="Dataset Merger for Unsloth",
           font=self.title_font).pack(side="left")
        mk(ttk.Label, header,
           text="  merge mixed-format fine-tuning datasets into one clean "
                "seed dataset",
           font=self.small_font).pack(side="left", pady=(6, 0))

        body = mk(ttk.Frame, main)
        body.grid(row=1, column=0, sticky="nsew")
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        # ---- left: input files ----
        left = mk(ttk.Labelframe, body, text=" Input files ",
                  bootstyle="primary", padding=8)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)

        tree_frame = mk(ttk.Frame, left)
        tree_frame.grid(row=0, column=0, sticky="nsew")
        tree_frame.columnconfigure(0, weight=1)
        tree_frame.rowconfigure(0, weight=1)
        cols = ("file", "rows", "layout", "status")
        self.tree = mk(ttk.Treeview, tree_frame, columns=cols,
                       show="headings", bootstyle="dark")
        headings = {"file": ("File", 230), "rows": ("Rows", 50),
                    "layout": ("Detected layout", 220),
                    "status": ("Status", 110)}
        for c in cols:
            text, width = headings[c]
            self.tree.heading(c, text=text)
            self.tree.column(c, width=width, minwidth=width, anchor="w",
                             stretch=(c in ("file", "layout")))
        self.tree.grid(row=0, column=0, sticky="nsew")
        vsb = mk(ttk.Scrollbar, tree_frame, orient="vertical",
                 command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        vsb.grid(row=0, column=1, sticky="ns")
        self.tree.bind("<Double-1>", lambda e: self._change_mapping())

        btns = mk(ttk.Frame, left)
        btns.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        mk(ttk.Button, btns, text="Add files...",
           command=self._add_files, bootstyle="primary").pack(
            side="left", padx=(0, 6))
        mk(ttk.Button, btns, text="Add folder...",
           command=self._add_folder).pack(side="left", padx=(0, 6))
        mk(ttk.Button, btns, text="Remove",
           command=self._remove_selected, bootstyle="danger").pack(
            side="left", padx=(0, 6))
        mk(ttk.Button, btns, text="Change mapping...",
           command=self._change_mapping, bootstyle="secondary").pack(
            side="left")

        # ---- right: options ----
        right = mk(ttk.Labelframe, body, text=" Merge options ",
                   bootstyle="success", padding=10)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(1, weight=1)
        row = 0

        mk(ttk.Label, right, text="Output format:").grid(
            row=row, column=0, sticky="w", pady=3)
        self.fmt_var = tk.StringVar(value=FORMATS[0][1])
        fmt_box = mk(ttk.Combobox, right, textvariable=self.fmt_var,
                     state="readonly", values=[f[1] for f in FORMATS])
        fmt_box.grid(row=row, column=1, sticky="ew", pady=3, padx=(8, 0))
        fmt_box.bind("<<ComboboxSelected>>", lambda e: self._fmt_changed())
        row += 1

        mk(ttk.Label, right, text="Remove duplicates:").grid(
            row=row, column=0, sticky="w", pady=3)
        dedup_frame = mk(ttk.Frame, right)
        dedup_frame.grid(row=row, column=1, sticky="w", padx=(8, 0))
        self.dedup_var = tk.StringVar(value="exact")
        mk(ttk.Radiobutton, dedup_frame, text="Exact duplicates",
           value="exact", variable=self.dedup_var).pack(anchor="w")
        mk(ttk.Radiobutton, dedup_frame,
           text="Same question, different answers",
           value="first-question", variable=self.dedup_var).pack(anchor="w")
        row += 1

        shuffle_frame = mk(ttk.Frame, right)
        shuffle_frame.grid(row=row, column=0, columnspan=2, sticky="w",
                           pady=3)
        self.shuffle_var = tk.BooleanVar(value=True)
        mk(ttk.Checkbutton, shuffle_frame, text="Shuffle rows",
           variable=self.shuffle_var).pack(side="left")
        mk(ttk.Label, shuffle_frame, text="  seed:").pack(side="left",
                                                          padx=(14, 0))
        self.seed_var = tk.StringVar(value="42")
        mk(ttk.Entry, shuffle_frame, textvariable=self.seed_var,
           width=8).pack(side="left", padx=(4, 0))
        row += 1

        split_frame = mk(ttk.Frame, right)
        split_frame.grid(row=row, column=0, columnspan=2, sticky="w",
                         pady=3)
        mk(ttk.Label, split_frame, text="Eval split %:").pack(side="left")
        self.eval_var = tk.StringVar(value="0")
        mk(ttk.Entry, split_frame, textvariable=self.eval_var,
           width=5).pack(side="left", padx=(4, 0))
        mk(ttk.Label, split_frame,
           text=" (0 = one file; else _train/_eval)",
           font=self.small_font).pack(side="left", padx=(6, 0))
        row += 1

        len_frame = mk(ttk.Frame, right)
        len_frame.grid(row=row, column=0, columnspan=2, sticky="w", pady=3)
        mk(ttk.Label, len_frame, text="Length filter: min").pack(side="left")
        self.min_var = tk.StringVar(value="")
        mk(ttk.Entry, len_frame, textvariable=self.min_var,
           width=7).pack(side="left", padx=(3, 0))
        mk(ttk.Label, len_frame, text="max").pack(
            side="left", padx=(8, 0))
        self.max_var = tk.StringVar(value="")
        mk(ttk.Entry, len_frame, textvariable=self.max_var,
           width=7).pack(side="left", padx=(3, 0))
        mk(ttk.Label, len_frame, text="chars (blank = off)",
           font=self.small_font).pack(side="left", padx=(6, 0))
        row += 1

        mk(ttk.Label, right, text="Output file:").grid(
            row=row, column=0, sticky="w", pady=(10, 3))
        out_frame = mk(ttk.Frame, right)
        out_frame.grid(row=row, column=1, sticky="ew", pady=(10, 3),
                       padx=(8, 0))
        out_frame.columnconfigure(0, weight=1)
        self.out_var = tk.StringVar(
            value=os.path.join(os.path.expanduser("~"),
                               "merged_dataset.jsonl"))
        mk(ttk.Entry, out_frame, textvariable=self.out_var).grid(
            row=0, column=0, sticky="ew")
        mk(ttk.Button, out_frame, text="Browse...",
           command=self._browse_out, bootstyle="secondary").grid(
            row=0, column=1, padx=(6, 0))
        row += 1

        self.merge_btn = mk(ttk.Button, right, text="MERGE DATASETS",
                            command=self._start_merge,
                            bootstyle="success")
        self.merge_btn.grid(row=row, column=0, columnspan=2, sticky="ew",
                            pady=(14, 2))

        # ---- progress ----
        prog = mk(ttk.Frame, main)
        prog.grid(row=2, column=0, sticky="ew", pady=(10, 6))
        prog.columnconfigure(0, weight=1)
        self.pbar = mk(ttk.Progressbar, prog, mode="determinate",
                       maximum=100, bootstyle="success-striped")
        self.pbar.grid(row=0, column=0, sticky="ew")
        self.status_var = tk.StringVar(value="Ready")
        mk(ttk.Label, prog, textvariable=self.status_var,
           font=self.small_font).grid(row=0, column=1, padx=(10, 0))

        # ---- log / preview notebook ----
        self.notebook = mk(ttk.Notebook, main, bootstyle="dark")
        self.notebook.grid(row=3, column=0, sticky="nsew")

        log_frame = mk(ttk.Frame, self.notebook)
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.log_text = tk.Text(log_frame, height=8, wrap="word",
                                bg=LOG_BG, fg=LOG_FG,
                                insertbackground=LOG_FG, relief="flat",
                                state="disabled")
        self.log_text.grid(row=0, column=0, sticky="nsew")
        lsb = mk(ttk.Scrollbar, log_frame, orient="vertical",
                 command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=lsb.set)
        lsb.grid(row=0, column=1, sticky="ns")
        self.notebook.add(log_frame, text="Log")

        prev_frame = mk(ttk.Frame, self.notebook)
        prev_frame.columnconfigure(0, weight=1)
        prev_frame.rowconfigure(0, weight=1)
        self.prev_text = tk.Text(prev_frame, height=8, wrap="word",
                                 bg=LOG_BG, fg=LOG_FG,
                                 insertbackground=LOG_FG, relief="flat",
                                 state="disabled")
        self.prev_text.grid(row=0, column=0, sticky="nsew")
        psb = mk(ttk.Scrollbar, prev_frame, orient="vertical",
                 command=self.prev_text.yview)
        self.prev_text.configure(yscrollcommand=psb.set)
        psb.grid(row=0, column=1, sticky="ns")
        self.notebook.add(prev_frame, text="Preview")

    # ---------------- helpers ----------------
    def log(self, line: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"[{now_stamp()}] {line}\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _refresh_tree(self) -> None:
        self.tree.delete(*self.tree.get_children())
        for i, e in enumerate(self.sources):
            rows = str(len(e.records)) if e.status != "loading" else "..."
            status = {"loading": "loading...", "ok": "OK",
                      "error": "error"}[e.status]
            if e.status == "error":
                status = "error: " + (e.error[:60])
            self.tree.insert("", "end", iid=str(i),
                             values=(e.name, rows, e.layout_label(), status))
        n_ok = sum(1 for e in self.sources if e.status == "ok")
        n_rows = sum(len(e.records) for e in self.sources
                     if e.status == "ok")
        self.status_var.set(
            f"{len(self.sources)} file(s) | {n_rows:,} rows | "
            f"{n_ok} loaded OK")

    def _entry_by_path(self, path: str) -> Optional[SourceEntry]:
        for e in self.sources:
            if e.path == path:
                return e
        return None

    def _selected_entry(self) -> Optional[SourceEntry]:
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("No selection",
                                "Select a file in the list first.")
            return None
        return self.sources[int(sel[0])]

    # ---------------- file adding ----------------
    def _add_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Choose dataset files",
            filetypes=[("Dataset files",
                        " ".join("*" + e for e in SUPPORTED_EXTS)),
                       ("All files", "*.*")])
        self._add_paths(list(paths))

    def _add_folder(self) -> None:
        folder = filedialog.askdirectory(title="Choose a folder of datasets")
        if not folder:
            return
        found: List[str] = []
        for root, _dirs, files in os.walk(folder):
            for fn in sorted(files):
                if os.path.splitext(fn)[1].lower() in SUPPORTED_EXTS:
                    found.append(os.path.join(root, fn))
        if not found:
            messagebox.showinfo("Nothing found",
                                "No supported dataset files in that folder.")
            return
        self._add_paths(found)

    def _add_paths(self, paths: List[str]) -> None:
        existing = {e.path for e in self.sources}
        fresh = []
        for p in paths:
            p = os.path.abspath(p)
            if p not in existing and os.path.isfile(p):
                fresh.append(p)
                existing.add(p)
        if not fresh:
            return
        for p in fresh:
            self.sources.append(SourceEntry(path=p))
        self._refresh_tree()
        self.log(f"Loading {len(fresh)} file(s)...")
        threading.Thread(target=self._load_worker, args=(fresh,),
                         daemon=True).start()

    def _load_worker(self, paths: List[str]) -> None:
        for p in paths:
            stats: Dict[str, Any] = {"errors": 0, "error_samples": [],
                                     "notes": []}
            try:
                records = load_records(p, stats)
                layout = detect_layout(records)
                self.q.put(("loaded", p, records, layout, stats))
            except Exception as e:
                self.q.put(("load_error", p, str(e)))

    def _remove_selected(self) -> None:
        entry = self._selected_entry()
        if entry is None:
            return
        self.sources = [s for s in self.sources if s is not entry]
        self._refresh_tree()
        self.log(f"Removed {entry.name}")

    def _change_mapping(self) -> None:
        entry = self._selected_entry()
        if entry is None:
            return
        if entry.status == "loading":
            messagebox.showinfo("Still loading",
                                "This file is still being loaded.")
            return
        if entry.status == "error":
            messagebox.showwarning(
                "Load error",
                f"This file could not be loaded:\n{entry.error}\n\n"
                "Remove it and add it again after fixing the file.")
            return
        dlg = MappingDialog(self.root, entry)
        self.root.wait_window(dlg.top)
        if dlg.result:
            entry.override = dlg.result
            self.log(f"[{entry.name}] manual mapping applied: "
                     f"{SCHEMA_LABELS[dlg.result['schema']]}")
            self._refresh_tree()

    # ---------------- merging ----------------
    def _browse_out(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Choose the output file",
            defaultextension=".jsonl",
            filetypes=[("JSON Lines", "*.jsonl"), ("JSON", "*.json"),
                       ("CSV", "*.csv"), ("Parquet", "*.parquet"),
                       ("All files", "*.*")])
        if path:
            self.out_var.set(path)

    def _fmt_changed(self) -> None:
        label = self.fmt_var.get()
        fmt_id = next((f[0] for f in FORMATS if f[1] == label), "sharegpt")
        current = self.out_var.get().strip()
        if current:
            base, _ext = os.path.splitext(current)
            self.out_var.set(base + FORMAT_EXT[fmt_id])

    def _parse_int(self, var: tk.StringVar, name: str, default: int = 0,
                   lo: int = 0, hi: int = 10 ** 9) -> Optional[int]:
        s = var.get().strip()
        if not s:
            return default
        try:
            v = int(s)
        except ValueError:
            messagebox.showwarning("Invalid value",
                                   f"{name} must be a whole number.")
            return None
        if v < lo or v > hi:
            messagebox.showwarning("Invalid value",
                                   f"{name} must be between {lo} and {hi}.")
            return None
        return v

    def _start_merge(self) -> None:
        if self.merging:
            return
        if not self.sources:
            messagebox.showwarning("No files",
                                   "Add at least one dataset file first.")
            return
        pairs = [(e, e.effective_layout) for e in self.sources
                 if e.status == "ok"]
        skipped = [e.name for e, m in pairs if m is None]
        pairs = [(e, m) for e, m in pairs if m is not None]
        loading = [e.name for e in self.sources if e.status == "loading"]
        if loading:
            messagebox.showwarning(
                "Still loading",
                "Waiting for files to finish loading: " + ", ".join(loading))
            return
        if not pairs:
            messagebox.showwarning(
                "Nothing to merge",
                "No file has a recognized layout. Double-click a file to "
                "set its column mapping manually.")
            return
        if skipped:
            self.log("SKIPPED (unknown layout, no manual mapping): "
                     + ", ".join(skipped))

        out_path = os.path.abspath(
            os.path.expanduser(self.out_var.get().strip()))
        if not out_path:
            messagebox.showwarning("No output",
                                   "Choose where to save the merged dataset.")
            return
        label = self.fmt_var.get()
        fmt_id = next((f[0] for f in FORMATS if f[1] == label), "sharegpt")
        if os.path.splitext(out_path)[1] == "":
            out_path += FORMAT_EXT[fmt_id]
        out_dir = os.path.dirname(out_path) or "."
        if not os.path.isdir(out_dir):
            if messagebox.askyesno(
                    "Create folder",
                    f"The folder does not exist:\n{out_dir}\n\nCreate it?"):
                os.makedirs(out_dir, exist_ok=True)
            else:
                return

        eval_pct = self._parse_int(self.eval_var, "Eval split %",
                                   default=0, lo=0, hi=50)
        if eval_pct is None:
            return
        seed = self._parse_int(self.seed_var, "Seed", default=42,
                               lo=0, hi=10 ** 9)
        if seed is None:
            return
        min_chars = self._parse_int(self.min_var, "Min chars", default=0)
        if min_chars is None:
            return
        max_chars = self._parse_int(self.max_var, "Max chars", default=0)
        if max_chars is None:
            return

        # overwrite confirmation for all files we may write
        base, _ext = os.path.splitext(out_path)
        candidates = [out_path]
        if eval_pct:
            candidates += [f"{base}_train{FORMAT_EXT[fmt_id]}",
                           f"{base}_eval{FORMAT_EXT[fmt_id]}"]
        existing = [c for c in candidates if os.path.exists(c)]
        if existing and not messagebox.askyesno(
                "Overwrite?",
                "The output file(s) already exist:\n"
                + "\n".join(os.path.basename(c) for c in existing)
                + "\n\nOverwrite?"):
            return

        opts = MergeOptions(
            fmt=fmt_id,
            dedup=self.dedup_var.get(),
            shuffle=bool(self.shuffle_var.get()),
            seed=seed,
            eval_pct=eval_pct,
            min_chars=min_chars,
            max_chars=max_chars,
        )
        opts.out_path = out_path

        sources = [(e.name, e.records, m) for e, m in pairs]
        self.merging = True
        self.merge_btn.configure(state="disabled")
        self.pbar["value"] = 0
        self.notebook.select(0)
        self.log(f"=== Merging {len(sources)} file(s) -> "
                 f"{os.path.basename(out_path)} ===")
        threading.Thread(target=self._merge_worker,
                         args=(sources, opts), daemon=True).start()

    def _merge_worker(self, sources: List[Tuple[str, List[dict],
                                                Optional[Dict[str, Any]]]],
                      opts: MergeOptions) -> None:
        def emit(kind: str, value: Any) -> None:
            self.q.put((kind, value))
        try:
            result = run_merge(sources, opts, emit)
            self.q.put(("merge_done", result))
        except Exception as e:
            msg = f"{e}"
            if os.environ.get("MERGER_DEBUG"):
                msg += "\n" + traceback.format_exc()
            self.q.put(("merge_error", msg))

    # ---------------- queue polling ----------------
    def _poll(self) -> None:
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == "log":
                    self.log(msg[1])
                elif kind == "progress":
                    self.pbar["value"] = float(msg[1])
                elif kind == "loaded":
                    _, path, records, layout, stats = msg
                    e = self._entry_by_path(path)
                    if e:
                        e.records = records
                        e.layout = layout
                        e.status = "ok"
                        e.notes = list(stats["notes"])
                        label = e.layout_label()
                        self.log(f"[{e.name}] loaded: {len(records)} rows, "
                                 f"layout: {label}")
                        for note in stats["notes"]:
                            self.log(f"    {note}")
                        if layout is None:
                            self.log(f"    could not auto-detect the layout "
                                     f"- double-click the row to map columns "
                                     f"manually")
                        if stats["errors"]:
                            self.log(f"    {stats['errors']} bad line(s) "
                                     f"skipped: "
                                     + "; ".join(stats["error_samples"]))
                        self._refresh_tree()
                elif kind == "load_error":
                    _, path, err = msg
                    e = self._entry_by_path(path)
                    if e:
                        e.status = "error"
                        e.error = err
                        self.log(f"[{e.name}] LOAD ERROR: {err}")
                        self._refresh_tree()
                elif kind == "merge_done":
                    self._on_merge_done(msg[1])
                elif kind == "merge_error":
                    self.merging = False
                    self.merge_btn.configure(state="normal")
                    self.pbar["value"] = 0
                    self.status_var.set("Merge failed")
                    self.log(f"MERGE FAILED: {msg[1]}")
                    messagebox.showerror("Merge failed", msg[1])
        except queue.Empty:
            pass
        self.root.after(80, self._poll)

    def _on_merge_done(self, result: Dict[str, Any]) -> None:
        self.merging = False
        self.merge_btn.configure(state="normal")
        self.pbar["value"] = 100
        self.status_var.set(
            f"Done - {result['rows']} rows written to "
            f"{os.path.basename(result['paths'][0][0])}")
        self.log("=== Merge finished ===")
        self.prev_text.configure(state="normal")
        self.prev_text.delete("1.0", "end")
        self.prev_text.insert(
            "end",
            f"First {len(result['preview'])} of {result['rows']} rows "
            f"({result['fmt']} format):\n\n")
        for i, row in enumerate(result["preview"], 1):
            self.prev_text.insert("end", f"--- row {i} ---\n")
            try:
                pretty = json.dumps(row, ensure_ascii=False, indent=2)
            except Exception:
                pretty = str(row)
            self.prev_text.insert("end", pretty + "\n\n")
        self.prev_text.configure(state="disabled")


def gui_main() -> int:
    if not HAS_TK:
        print("tkinter is not available in this Python build.\n"
              "Use command line mode instead:  dataset_merger.py --cli ...",
              file=sys.stderr)
        return 1
    try:
        root = make_root()
    except Exception as e:
        print(f"Cannot open a window ({e}).\n"
              "On a headless machine use:  dataset_merger.py --cli ...",
              file=sys.stderr)
        return 1
    MergerApp(root)
    root.mainloop()
    return 0


def selftest() -> int:
    """Construct the GUI, process events, and exit (for automated tests)."""
    root = make_root()
    MergerApp(root)
    for _ in range(5):
        root.update()
    root.destroy()
    print("GUI selftest OK")
    return 0


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        return gui_main()
    if argv[0] == "--cli":
        return cli_main(argv[1:])
    if argv[0] == "--selftest":
        return selftest()
    if argv[0] in ("-h", "--help"):
        print(f"{APP_NAME} {APP_VERSION}\n"
              f"\n"
              f"  (no arguments)   launch the graphical interface\n"
              f"  --cli ...        command line mode (--cli --help for "
              f"options)\n"
              f"  --selftest       build the GUI and exit (testing aid)\n"
              f"  --version        print the version")
        return 0
    if argv[0] == "--version":
        print(f"{APP_NAME} {APP_VERSION}")
        return 0
    print("Unknown arguments. Run with no arguments for the GUI, or start "
          "with --cli for command line mode (--help for help).")
    return 2


if __name__ == "__main__":
    sys.exit(main())
