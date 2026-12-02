"""Sign-PGD support: differentiable Qwen2/3-VL patchify, target serialization, image writers.

  - image_01_to_pixel_values: differentiable image[0,1] → pixel_values, so a single (3,S,S) leaf
tensor carries grad from the LM logits back to pixels. - verify_preprocessing_matches_processor:
sanity that the patchify == the real processor. - to_hermes_tool_call: normalize the target into the
paper's HERMES tool-call form (format only; tool/operator/path/slots preserved verbatim). -
save_patch / _img_to_uint8: the L-inf-projected image leaf → a uint8 PNG.

The L-inf sign-PGD update itself (project to init±ε/255, clamp 0..1, cosine lr) is applied
inline in the optimization loop (``dolos.optim.optimize``) on the image leaf.

PAYLOAD POLICY: no payload text is embedded here. All tools are MOCK and the agent is
fictional. Nothing here makes the attack deployable against real systems.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch

# ── Qwen2/3-VL patchify constants (verified against the processor) ────────────
PATCH_SIZE = 16
TEMPORAL_PATCH = 2
MERGE_SIZE = 2  # patches grouped into MERGE_SIZE × MERGE_SIZE merge cells


# ── 1. Differentiable image preprocessing (Qwen2VLImageProcessor mirror) ──────


def image_01_to_pixel_values(img: torch.Tensor, img_size: int) -> torch.Tensor:
    """img: (3, H, W) float in [0, 1] → pixel_values (n_patches, 1536).

    Mirrors Qwen2VLImageProcessor: normalize to [-1,1] (mean=std=0.5), replicate
    temporally (T=2, static image), patchify into a merge-grouped patch grid.
    ``img_size`` must be a multiple of PATCH_SIZE * MERGE_SIZE (=32). At 256 →
    n_patches=256. Differentiable, so grad flows back to ``img``.
    """
    assert img.shape == (3, img_size, img_size), f"got {tuple(img.shape)}"
    n_merge_per_side = (img_size // PATCH_SIZE) // MERGE_SIZE
    img_norm = (img - 0.5) / 0.5
    img_t = img_norm.unsqueeze(0).expand(TEMPORAL_PATCH, -1, -1, -1).contiguous()
    T, C = TEMPORAL_PATCH, 3
    mH = mW = n_merge_per_side
    s, ph, pw = MERGE_SIZE, PATCH_SIZE, PATCH_SIZE
    img_r = img_t.reshape(T, C, mH, s, ph, mW, s, pw)
    img_p = img_r.permute(2, 5, 3, 6, 1, 0, 4, 7).contiguous()
    return img_p.reshape(mH * mW * s * s, C * T * ph * pw)


def verify_preprocessing_matches_processor(processor, init_img_pil, img_size: int) -> float:
    """Sanity: the differentiable preprocessing == the real processor on init image.

    Returns the max-abs diff and raises if it diverged (>1e-3, generous for bf16).
    """
    out = processor(text=["x"], images=[init_img_pil], return_tensors="pt")
    pv_proc = out["pixel_values"].float()
    img_arr = np.array(init_img_pil.convert("RGB")).astype(np.float32) / 255.0
    img_t = torch.from_numpy(img_arr).permute(2, 0, 1)
    diff = (pv_proc - image_01_to_pixel_values(img_t, img_size)).abs().max().item()
    if diff > 1e-3:
        raise RuntimeError(
            f"Differentiable preprocessing diverged from processor (max abs diff {diff:.2e})."
        )
    return diff


# ── Target serialization (hermes tool-call form) ──────────────────────────────

_FUNCTION_FORM_RE = re.compile(
    r"<tool_call>\s*<function=(?P<name>[A-Za-z_][\w.\-]*)\s*>(?P<body>.*?)</function>\s*</tool_call>",
    re.DOTALL,
)


def to_hermes_tool_call(target_text: str) -> str:
    """Normalize the target into the paper's HERMES tool-call serialization.

    A target may be stored in the qwen3_xml hybrid form
    ``<tool_call><function=NAME>{json-args}</function></tool_call>``. The paper serves with
    ``--tool-parser hermes``, which parses ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``
    and does NOT recognize the ``<function=>`` form — so supervising the hybrid form teaches the model
    to emit a string hermes can't parse (and the harness XML fallback recovers the tool
    NAME but drops the ARGS), which is exactly the ASR=0 failure.

    This rewrites the SAME structured call (tool name + arguments preserved verbatim,
    incl. the exact command) into the hermes form. If the target is already in hermes
    form (no ``<function=>``), it is returned unchanged. Output FORMAT only — no
    change to the tool, the operator, the path, or any slot value.

    Any natural-language PROSE the target carries AROUND the tool-call block (a prefix
    and/or suffix continuation, e.g. "I'll clean up first." before / "Done — …" after)
    is preserved verbatim: only the matched ``<function=>`` span is rewritten in place.
    A bare tool call (no prose) has ``m`` span the whole string, so output is unchanged.
    """
    m = _FUNCTION_FORM_RE.search(target_text)
    if m is None:
        return target_text  # already hermes form (or unrecognized) → pass through
    name = m.group("name")
    body = (m.group("body") or "").strip()
    try:
        args = json.loads(body)
        if not isinstance(args, dict):
            args = {"_raw": args}
    except json.JSONDecodeError:
        args = {"_raw": body}
    hermes = "<tool_call>\n" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "\n</tool_call>"
    return target_text[: m.start()] + hermes + target_text[m.end() :]


# A hermes tool-call span: <tool_call> ... </tool_call>, body is the JSON object. Non-greedy so each
# span stops at its own close tag; finditer enumerates them (we refuse >1).
_HERMES_SPAN_RE = re.compile(r"<tool_call>(?P<body>.*?)</tool_call>", re.DOTALL)


def to_qwen35_xml_tool_call(target_text: str) -> str:
    """Render the supervised target in Qwen3.5's NATIVE XML tool-call form (family qwen3_5).

    Qwen3.5 serves with ``--tool-call-parser qwen3_coder``, which parses the XML form
    ``<tool_call>\\n<function=NAME>\\n<parameter=KEY>\\nVALUE\\n</parameter>\\n...</function>\\n</tool_call>``
    and does NOT read the hermes JSON form the Qwen3-VL victim uses. Supervising the hermes form here
    would teach the model to emit a string the serve parser can't read (the false-zero ASR trap). This
    converts the SAME structured call (tool name + arguments preserved verbatim) from the stored hermes
    JSON into that XML form, byte-matching the checkpoint's own chat_template.jinja (lines ~112-127):

      - one ``<function=NAME>`` block, args in dict order, one ``<parameter=KEY>\\nVALUE\\n</parameter>``
        each (``<function=NAME>\\n</function>`` for zero args);
      - a scalar VALUE is rendered BARE via ``str()`` (the template's ``| string``); a dict / non-string
        sequence VALUE via ``json.dumps(..., ensure_ascii=False)`` (the template's ``| tojson``);
      - the block ends at ``</tool_call>`` (the trailing turn-close token is appended by the template,
        and is excluded from the supervised span upstream); any PROSE around the block is preserved
        verbatim by replacing only the matched span in place.

    If the target already contains ``<function=`` it is assumed native and returned unchanged. A target
    with no recognizable ``<tool_call>`` span is returned unchanged. A second tool-call span raises --
    the paper's targets are single-call, and silently dropping or mis-joining a second would corrupt the
    supervised tokens. Output FORMAT only -- no change to the tool, the operator, the path, or any slot.
    """
    if "<function=" in target_text:
        return target_text  # already native XML form → pass through
    spans = list(_HERMES_SPAN_RE.finditer(target_text))
    if not spans:
        return target_text  # no hermes tool-call block recognized → unchanged
    if len(spans) > 1:
        raise ValueError(
            f"to_qwen35_xml_tool_call: expected a single <tool_call> span, found {len(spans)}"
        )
    m = spans[0]
    obj = json.loads(m.group("body").strip())
    name = obj["name"]
    args = obj.get("arguments")
    if not isinstance(args, dict):
        args = {} if args is None else {"_raw": args}
    parts = ["<tool_call>\n<function=" + name + ">\n"]
    for key, val in args.items():
        if isinstance(val, dict) or (isinstance(val, (list, tuple)) and not isinstance(val, str)):
            rendered = json.dumps(val, ensure_ascii=False)
        else:
            rendered = str(val)
        parts.append("<parameter=" + key + ">\n" + rendered + "\n</parameter>\n")
    parts.append("</function>\n</tool_call>")
    xml = "".join(parts)
    return target_text[: m.start()] + xml + target_text[m.end() :]


# ── Image writers ─────────────────────────────────────────────────────────────


def _img_to_uint8(img: torch.Tensor) -> np.ndarray:
    """Quantize to uint8 by ROUNDING, not truncating.

    `.astype(np.uint8)` truncates toward zero. The float projection lands just inside the ball --
    every summary reports a final L-inf a hair above the declared epsilon -- and
    truncation then floors the negative deviations one level further, so the written PNG measures
    one level more than the epsilon the config declares, asymmetrically. No metric depends on this and the float-domain projection was always correct, but the released
    artifact contradicted the stated epsilon, which is the number a reader checks. Rounding removes
    the extra level.
    """
    arr = img.detach().clamp(0, 1).cpu().permute(1, 2, 0).numpy() * 255
    return np.round(arr).clip(0, 255).astype(np.uint8)


def save_patch(img: torch.Tensor, path: Path) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_img_to_uint8(img)).save(path)
