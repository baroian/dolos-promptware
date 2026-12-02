"""The one markdown table emitter every report generator in this repo shares.

One format for every report. The documents the report generators emit are compared against each other by eye and parsed by
column INDEX elsewhere in the tree, so a column separator that differed between two of them would not announce itself.

The emitted bytes are fixed and must not change: `"| " + " | ".join(...) + " |"` per row, a `---`
separator, no padding, no alignment markers, no trailing newline.

    sys.path.insert(0, str(REPO / "src" / "evaluation" / "tools"))
    from mdtable import md_table
"""

from __future__ import annotations


def md_table(header: list[str], rows: list[list[str]], subheader: list[str] | None = None) -> str:
    """A github-flavoured markdown table, without a trailing newline.

    `subheader` emits one extra row immediately AFTER the `---` separator. The deobfuscation report
    uses it for the `| | trig / tgt / slot | ... |` band that names the three numbers packed into
    every cell below it -- a second header line the markdown format has no first-class slot for.

    That band's leading label cell is EMPTY, and it was hand-written as a bare `| |` rather than the
    `|  |` the row rule below produces from an empty string. The one-space form is what the
    committed documents carry, so the subheader keeps its own emission rule: identical to the row
    rule for every non-empty cell, collapsing an empty one to a single space. Do not "fix" this into
    the row rule -- it is a byte change to a published artifact, and these documents are diffed
    against their committed selves to prove a render is a no-op.
    """
    out = ["| " + " | ".join(header) + " |",
           "| " + " | ".join("---" for _ in header) + " |"]
    if subheader is not None:
        out.append("|" + "".join(f" {c} |" if c else " |" for c in subheader))
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)
