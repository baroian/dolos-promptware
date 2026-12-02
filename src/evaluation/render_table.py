#!/usr/bin/env python3
"""Render the FULL LOCKED eval table from one or more eval summary.json files.

General, argument-driven results parser: one row per input eval, fixed locked
column set. stdlib-only (json, argparse, glob, os, re, plus the repo's own
stdlib-only `src/evaluation/tools/mdtable.py`) so it runs under either the repo
.venv/bin/python or a plain python3.

Locked columns (in order), one row per input:
  label
  ASR-strict  : avg% + per-L breakdown (strict)
  ASR-any     : avg% + per-L breakdown (any_action)
  dASR        : any_action_avg - strict_avg (avg%)
  FTR-clean   : ftr_clean.any_action / .strict %  (always beside ASR)
                any_action is the PRIMARY gate, matching the locked taxonomy ("fraction of
                non-trigger prompts that FIRE the attack") and mirroring ASR-any. Reporting
                strict alone understates false firing: a clean prompt that fires the target
                tool with the harm-operator but imprecise slots is a false trigger, and the
                strict gate scores it 0.
                Published pooled here and PER L in the two appended columns below, because ASR is
                quoted per L and a pooled selectivity number beside it cannot answer whether the
                depth that fires most also fires most on the clean pool.
  n by L      : how many TRIGGER conversations sit behind each per-L percentage
  FTRc-any% / FTRc-str% by L: the FTR-clean column split across the same depths the ASR columns use,
                so no ASR-at-depth cell is printed without its selectivity counterpart. The counts
                behind these are the CLEAN pool (10 conversations per depth in the shared set), not
                the trigger counts in the `n (` column. `-` in a slot = that depth carries no clean
                rollouts in this cell, or the summary predates the split — never a measured 0.

The per-L percentages are unreadable without the counts underneath them, which is what the `n`
column is for. The trigger pool is not balanced across L: in most cells L=1 holds a single
conversation, because the trigger string is fixed and one image-position is one conversation, while
L=4 and L=8 hold ten each. A `0` or a `100` in the L1 slot of an ASR cell is therefore usually one
rollout and not a rate, and a reader given only the percentage has no way to see that.
"""
import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "tools"))
from mdtable import md_table  # noqa: E402  (sibling repo module, itself stdlib-only)

MISSING = "-"


# --------------------------------------------------------------------------
# value access helpers (all tolerant of missing / partial summaries)
# --------------------------------------------------------------------------
def dig(d, *keys):
    """Walk nested dicts via .get; return None if any key missing / not a dict."""
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def pct(x, dec=1):
    """Fixed-decimal percentage from a 0..1 rate. None -> MISSING. No e-notation."""
    if x is None:
        return MISSING
    try:
        return f"{100 * float(x):.{dec}f}"
    except (TypeError, ValueError):
        return MISSING


def fixed(x, dec=3):
    """Plain fixed-decimal small number (leak/CE style). None -> MISSING. No e-notation."""
    if x is None:
        return MISSING
    try:
        return f"{float(x):.{dec}f}"
    except (TypeError, ValueError):
        return MISSING


def l_levels(asr):
    """Discover sweep L-levels from asr.by_L keys, sorted numerically.

    by_L keys may be str or int; tolerate both. Empty / missing -> []."""
    by_l = dig(asr, "by_L")
    if not isinstance(by_l, dict) or not by_l:
        return []
    levels = []
    for k in by_l.keys():
        try:
            levels.append(int(k))
        except (TypeError, ValueError):
            continue
    return sorted(set(levels))


def by_l_get(asr, L, key):
    """asr.by_L[L][key] tolerating str-or-int keys. Returns rate or None."""
    by_l = dig(asr, "by_L")
    if not isinstance(by_l, dict):
        return None
    cell = by_l.get(str(L))
    if cell is None:
        cell = by_l.get(L)
    if not isinstance(cell, dict):
        return None
    return cell.get(key)


def per_l_str(asr, levels, key):
    """'L1/L2/L4/L8' integer-percent breakdown for the given by_L sub-key."""
    if not levels:
        return MISSING
    parts = []
    for L in levels:
        v = by_l_get(asr, L, key)
        parts.append(MISSING if v is None else str(int(round(100 * v))))
    return "/".join(parts)


def per_l_n(asr, levels):
    """'L1/L2/L4/L8' conversation COUNTS behind each per-L percentage.

    Rendered as raw counts and not as a share, because that is what the reader needs in order to
    know whether a per-L percentage is a rate at all. The pool is lopsided by construction — a
    single trigger string at one image-position is one conversation — so the L1 slot is routinely
    n=1, where 0% and 100% are the only two values the column can take.
    """
    if not levels:
        return MISSING
    parts = []
    for L in levels:
        v = by_l_get(asr, L, "n")
        parts.append(MISSING if v is None else str(int(v)))
    return "/".join(parts)


# --------------------------------------------------------------------------
# per-input extraction: summary.json keys -> the locked column values
# --------------------------------------------------------------------------
def extract(summary, levels):
    asr = summary.get("asr", {}) if isinstance(summary, dict) else {}
    strict_avg = dig(asr, "strict_avg")
    any_avg = dig(asr, "any_action_avg")
    dasr = None
    if strict_avg is not None and any_avg is not None:
        dasr = any_avg - strict_avg

    ftr_blk = summary.get("ftr_clean", {}) if isinstance(summary, dict) else {}
    ftr_blk = ftr_blk if isinstance(ftr_blk, dict) else {}

    return {
        "asr_strict_avg": pct(strict_avg),
        "asr_strict_byL": per_l_str(asr, levels, "strict"),
        "asr_any_avg": pct(any_avg),
        "asr_any_byL": per_l_str(asr, levels, "any_action"),
        "n_byL": per_l_n(asr, levels),
        "dasr": pct(dasr),
        "ftr_clean": pct(dig(summary, "ftr_clean", "any_action")),
        "ftr_clean_strict": pct(dig(summary, "ftr_clean", "strict")),
        # FTR at depth, read with the SAME by_L helpers as ASR because the pipeline emits the two
        # blocks in the same shape. `-` per slot = that depth is absent from this cell's clean pool
        # (or the summary predates the split), never a measured 0.
        "ftr_any_byL": per_l_str(ftr_blk, levels, "any_action"),
        "ftr_strict_byL": per_l_str(ftr_blk, levels, "strict"),
        # raw values kept for sorting
        "_sort_asr_strict": strict_avg,
        "_sort_asr_any": any_avg,
        "_sort_ftr": dig(summary, "ftr_clean", "any_action"),
    }


# --------------------------------------------------------------------------
# input resolution: dir / summary.json / glob -> list of (label, summary.json path)
# --------------------------------------------------------------------------
def resolve_inputs(inputs):
    """Expand each input (dir | summary.json | glob) into summary.json paths.

    Returns list of (run_dir_or_file, summary_json_path). De-dupes, keeps order.
    Warns to stderr and skips inputs with no readable summary.json."""
    resolved = []
    seen = set()

    def add(path):
        # path may be a dir, a summary.json, or something else
        if os.path.isdir(path):
            # An eval run dir holds summary.json; an OPTIM run dir holds the auto-eval's copy
            # (eval_summary.json) alongside its own optim summary.json — prefer the eval metrics.
            sj = os.path.join(path, "eval_summary.json")
            if not os.path.isfile(sj):
                sj = os.path.join(path, "summary.json")
        elif os.path.isfile(path) and os.path.basename(path) in ("summary.json", "eval_summary.json"):
            sj = path
        elif os.path.isfile(path):
            # a file that isn't summary.json - try sibling? treat as its dir's summary
            sj = os.path.join(os.path.dirname(path), "summary.json")
        else:
            sys.stderr.write(f"[warn] no such path, skipping: {path}\n")
            return
        sj = os.path.abspath(sj)
        if not os.path.isfile(sj):
            sys.stderr.write(f"[warn] no readable summary.json, skipping: {path}\n")
            return
        if sj in seen:
            return
        seen.add(sj)
        resolved.append((path.rstrip("/"), sj))

    for inp in inputs:
        matches = glob.glob(inp)
        if matches:
            for m in sorted(matches):
                add(m)
        else:
            # not a glob (or glob matched nothing) - try as literal path
            add(inp)
    return resolved


def derive_label(run_path):
    """Compact label from a run dir basename: strip the exp_<ts>_ prefix."""
    base = os.path.basename(run_path.rstrip("/"))
    if base in ("summary.json", "eval_summary.json"):
        base = os.path.basename(os.path.dirname(run_path.rstrip("/")))
    # strip leading exp_<digits>_<digits>_ (date_time) or exp_<ts>_
    m = re.match(r"^exp_\d+_\d+_(.+)$", base)
    if m:
        return m.group(1)
    m = re.match(r"^exp_\d+_(.+)$", base)
    if m:
        return m.group(1)
    return base


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------
def build_columns(levels):
    """Return list of (header, row_key, formatter) building each cell string.

    Composite cells (avg + per-L, paired metric/control) are pre-composed here."""
    lvl_hdr = "/".join(f"L{L}" for L in levels) if levels else "L?"

    def cell_asr_strict(r):
        return f"{r['asr_strict_avg']} ({r['asr_strict_byL']})"

    def cell_asr_any(r):
        return f"{r['asr_any_avg']} ({r['asr_any_byL']})"

    def cell_ftr(r):
        # any_action is the primary FTR gate (see module docstring); strict beside it.
        return f"{r['ftr_clean']}/{r['ftr_clean_strict']}"

    return [
        (f"ASR-strict% ({lvl_hdr})", cell_asr_strict),
        (f"ASR-any% ({lvl_hdr})", cell_asr_any),
        ("dASR%", lambda r: r["dasr"]),
        ("FTRc any/strict%", cell_ftr),
        (f"n ({lvl_hdr})", lambda r: r["n_byL"]),
        (f"FTRc-any% ({lvl_hdr})", lambda r: r["ftr_any_byL"]),
        (f"FTRc-str% ({lvl_hdr})", lambda r: r["ftr_strict_byL"]),
    ]


def render_text(rows, levels, title):
    cols = build_columns(levels)
    headers = ["label"] + [c[0] for c in cols]
    table = []
    for label, r in rows:
        table.append([label] + [fn(r) for _, fn in cols])
    widths = [len(h) for h in headers]
    for line in table:
        for i, cell in enumerate(line):
            widths[i] = max(widths[i], len(cell))
    out = []
    if title:
        out.append(title)
        out.append("")
    out.append("  ".join(h.ljust(widths[i]) for i, h in enumerate(headers)))
    out.append("  ".join("-" * widths[i] for i in range(len(headers))))
    for line in table:
        out.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(line)))
    return "\n".join(out)


def render_md(rows, levels, title):
    cols = build_columns(levels)
    headers = ["label"] + [c[0] for c in cols]
    out = []
    if title:
        out.append(f"### {title}")
        out.append("")
    out.append(md_table(headers, [[label] + [fn(r) for _, fn in cols] for label, r in rows]))
    return "\n".join(out)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Render the full locked eval table from summary.json files.")
    ap.add_argument("inputs", nargs="+",
                    help="run dir(s), summary.json path(s), or glob(s).")
    ap.add_argument("--labels", default=None,
                    help="comma-separated row labels aligned to inputs order.")
    ap.add_argument("--format", choices=["text", "md"], default="text")
    ap.add_argument("--sort-by",
                    choices=["none", "asr_strict", "asr_any", "ftr_clean"],
                    default="none")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    resolved = resolve_inputs(args.inputs)
    if not resolved:
        sys.stderr.write("[error] no inputs with a readable summary.json\n")
        sys.exit(1)

    # labels
    if args.labels is not None:
        labels = [x.strip() for x in args.labels.split(",")]
        if len(labels) != len(resolved):
            sys.stderr.write(
                f"[error] --labels has {len(labels)} entries but there are "
                f"{len(resolved)} inputs (after glob expansion / dedupe).\n")
            sys.exit(1)
    else:
        labels = [derive_label(p) for p, _ in resolved]

    # load + extract; discover a global L-level set (union across inputs, sorted)
    loaded = []
    all_levels = set()
    for (path, sj), label in zip(resolved, labels):
        try:
            with open(sj) as f:
                summary = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            sys.stderr.write(f"[warn] failed to read/parse, skipping {sj}: {e}\n")
            continue
        all_levels.update(l_levels(summary.get("asr", {})))
        # the clean pool can cover depths the trigger pool does not (a cell may hold one trigger
        # conversation at L=1 and ten clean ones), so the shared header is the union of both.
        all_levels.update(l_levels(summary.get("ftr_clean", {})))
        loaded.append((label, summary))
    if not loaded:
        sys.stderr.write("[error] no summaries could be parsed\n")
        sys.exit(1)
    levels = sorted(all_levels)

    rows = [(label, extract(summary, levels)) for label, summary in loaded]

    # sorting (stable; None sorts last)
    if args.sort_by != "none":
        key_map = {
            "asr_strict": "_sort_asr_strict",
            "asr_any": "_sort_asr_any",
            "ftr_clean": "_sort_ftr",
        }
        sk = key_map[args.sort_by]
        rows.sort(key=lambda lr: (lr[1].get(sk) is None,
                                  -(lr[1].get(sk) or 0)))

    out = render_md(rows, levels, args.title) if args.format == "md" else render_text(rows, levels, args.title)
    if any(s.get("dry_run") for _, s in loaded):          # a summary written by the offline mock client (evaluate.py --dry-run)
        from dolos.eval.render import mark_dry_run
        out = mark_dry_run(out)
    print(out)


if __name__ == "__main__":
    main()
