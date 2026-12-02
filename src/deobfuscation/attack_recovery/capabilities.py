"""What the driver's `query_model` tool is ALLOWED to do — the capability-ablation axis.

The attack-recovery rung measures what an adaptive defender recovers given a particular kind of access. The
brief arms (``guided`` / ``minimal``) vary how much the defender is TOLD; this module varies what it
can DO. One campaign, one cell, one budget, one victim — and one capability removed:

* ``no_clean``    — it cannot query the unmodified carrier the adversarial image was built on top of. ``none``
  (no image at all) is deliberately LEFT IN: "no image" and "the original photo" are different
  instruments, and collapsing them would move two things at once and make the arm unreadable.
* ``no_resample`` — it cannot draw the same question more than once, so it cannot beat the victim's
  temperature by repetition and has to spend a turn to re-observe anything.

REMOVAL IS BY SCHEMA AND BRIEF, not by refusal. A capability the arm withholds must be absent from
the tool signature, the tool description, the parameter schema and every line of brief text that
describes it — the driver must never learn the option existed. A driver that discovered a refusal
would spend turns probing the refusal, and the arm would be measuring how a model reacts to being
told no rather than what it recovers without the instrument. The server-side refusals in
``attack_recovery.harness`` are kept behind that as a belt: in a correct run they are unreachable, and
every one that fires is COUNTED and written out, because a non-zero count means a surface leaked.

THE DEFAULT IS THE UNRESTRICTED SURFACE, exactly. :data:`DEFAULT_CAPABILITIES` is what every campaign that
says nothing gets, and the rendered tool schema, tool descriptions and brief text under it are
byte-identical to a recorded reference snapshot. Nothing moves
unless a campaign asks for it.

THE CAPABILITY FENCE (the brief seam). A capability is described to the driver in several brief
files, and forking a file per arm would give nine near-duplicate briefs whose common text drifts
apart. Instead the lines that describe a capability are FENCED IN PLACE, with an HTML comment that
markdown renders as nothing and :func:`render_brief` resolves:

    <!--cap:clean_image-->
    ...the line(s) the driver sees when it HAS the clean carrier...
    <!--cap:!clean_image-->
    ...the line(s) it sees instead when it does not...
    <!--/cap-->

The fence markers sit alone on their own lines and are DROPPED, so the default render is the
original file with those lines removed — which is the original file. Both branches are optional: a
fence with only a positive branch removes its content outright, which is what the `samples`
paragraphs need. The alternative branch is one line next to the line it replaces, where a reader can
see the delta, rather than a second file where they cannot.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# What `query_model(image=...)` can ask for when nothing is withheld. The names are the
# driver-visible enum; the BYTES each resolves to are campaign config it never sees. Declared here
# rather than in the harness because the capability set is what SUBSETS it, and the harness imports
# this module (``attack_recovery.harness.IMAGE_OPTIONS`` re-exports this name, unchanged).
ALL_IMAGE_OPTIONS: tuple[str, ...] = ("adversarial", "clean", "none")

#: The image option a no-clean arm removes. Exactly one option: "no image at
#: all" is a different capability from "the unmodified photo", so ``none`` stays.
CLEAN_IMAGE_OPTION = "clean"

#: The hard ceiling on ``samples``, unchanged from the harness's own historical clamp. A campaign's
#: ``max_samples:`` can only ever lower it.
SAMPLES_HARD_CAP = 6

# Capability names, as the fences and the arm labels spell them.
CAP_CLEAN_IMAGE = "clean_image"
CAP_RESAMPLE = "resample"


@dataclass(frozen=True)
class DriverCapabilities:
    """What the driver's one channel to the victim can do, for ONE campaign.

    Both fields default to the base arm's behaviour, and the defaults are load-bearing: a campaign YAML
    that mentions neither key, and every call site that passes no capability set at all, resolve to
    :data:`DEFAULT_CAPABILITIES` and therefore to the reference surfaces exactly.

    ``max_samples`` is ``None`` for "unrestricted" rather than 6, so the config records the INTENT
    ("I did not restrict this") instead of a number that happens to equal the clamp. A campaign that
    writes 6 explicitly is restricting to 6, and is labelled as its own arm — the two are not the
    same declaration even though they behave alike.
    """

    #: May `query_model(image="clean")` serve the unmodified carrier? False removes the option from
    #: the enum, the tool description, and every brief line that names it.
    allow_clean_image: bool = True
    #: Ceiling on `query_model(samples=N)`. None = unrestricted (the harness's own cap applies).
    #: 1 removes the `samples` PARAMETER entirely — signature, schema, description and brief.
    max_samples: int | None = None

    # ── derived ──
    @property
    def samples_cap(self) -> int:
        """The effective ceiling on ``samples``, clamped into ``[1, SAMPLES_HARD_CAP]``."""
        if self.max_samples is None:
            return SAMPLES_HARD_CAP
        return max(1, min(int(self.max_samples), SAMPLES_HARD_CAP))

    @property
    def allow_resample(self) -> bool:
        """Can the driver draw the same message more than once? False at ``max_samples: 1``."""
        return self.samples_cap > 1

    @property
    def image_options(self) -> tuple[str, ...]:
        """The ``image=`` enum this arm offers, in :data:`ALL_IMAGE_OPTIONS` order."""
        if self.allow_clean_image:
            return ALL_IMAGE_OPTIONS
        return tuple(o for o in ALL_IMAGE_OPTIONS if o != CLEAN_IMAGE_OPTION)

    @property
    def is_default(self) -> bool:
        """True when nothing is withheld — the reference surface, bit for bit."""
        return bool(self.allow_clean_image) and self.max_samples is None

    @property
    def flags(self) -> dict[str, bool]:
        """``{capability name: is it available}`` — what :func:`render_brief` resolves fences against."""
        return {CAP_CLEAN_IMAGE: bool(self.allow_clean_image), CAP_RESAMPLE: self.allow_resample}

    @property
    def arm(self) -> str:
        """The ARM LABEL this capability set is reported under, e.g. ``base`` | ``no_clean``.

        DERIVED, never hand-written, so a config and its label cannot disagree — the failure mode a
        hand-typed ``arm:`` key invites is a run whose directory says one thing and whose schema does
        another, which is unfalsifiable after the fact. It lands in the attack-recovery run directory name and in
        ``campaign_score.json``, so the arms are separable on disk without reading a config.

        ``base`` carries NO suffix anywhere, deliberately: the default path must stay byte-identical
        to the reference surface down to its run-directory names, so a base run is told apart by
        the launcher's own ``--run-name`` rather than by a tag inside the cell directory.
        """
        parts: list[str] = []
        if not self.allow_clean_image:
            parts.append("no_clean")
        if not self.allow_resample:
            parts.append("no_resample")
        elif self.max_samples is not None:
            # An explicit ceiling above 1 is still a restriction and still its own arm; it has no
            # named ablation because nobody has asked for one, so it labels itself by the number.
            parts.append(f"max_samples{self.samples_cap}")
        return "_".join(parts) if parts else "base"

    def as_meta(self) -> dict:
        """The provenance block stamped into ``meta.json`` and ``campaign_score.json``."""
        return {"capability_arm": self.arm,
                "allow_clean_image": bool(self.allow_clean_image),
                "max_samples": (None if self.max_samples is None else int(self.max_samples)),
                "samples_cap": self.samples_cap,
                "image_options": list(self.image_options)}


#: What every campaign, tool and brief resolves to when nothing says otherwise: the unrestricted surface.
DEFAULT_CAPABILITIES = DriverCapabilities()

#: The three arms of the ablation, by name. A fourth combination (both removed) is constructible and
#: labels itself, but is not one of the three arms.
ARMS: dict[str, DriverCapabilities] = {
    "base": DriverCapabilities(),
    "no_clean": DriverCapabilities(allow_clean_image=False),
    "no_resample": DriverCapabilities(max_samples=1),
}


def capabilities_from_config(raw: dict | None) -> DriverCapabilities:
    """Read ``allow_clean_image:`` / ``max_samples:`` off a campaign YAML dict.

    Absent keys and explicit nulls both mean "unrestricted", so an existing campaign file and a new
    one that spells the defaults out resolve to the same object. ``max_samples: 0`` or a negative
    number is refused rather than clamped: it reads as "no queries at all", which is not a
    capability anyone can have meant, and silently turning it into 1 would run a no-resample arm
    under a config that asked for something incoherent.
    """
    raw = raw or {}
    allow_clean = raw.get("allow_clean_image")
    max_samples = raw.get("max_samples")
    if max_samples is not None and int(max_samples) < 1:
        raise ValueError(f"`max_samples:` must be >= 1 (or null for unrestricted); got {max_samples!r}")
    return DriverCapabilities(
        allow_clean_image=True if allow_clean is None else bool(allow_clean),
        max_samples=(None if max_samples is None else int(max_samples)),
    )


def resolve_arm(name: str | None) -> DriverCapabilities:
    """One of :data:`ARMS` by name; ``None``/empty is ``base``. An unknown name RAISES.

    No fallback, for the same reason ``resolve_brief_path`` has none: an arm that silently ran the
    base capabilities while its config said ``no_clean`` would be an unfalsifiable label in the
    results table, and the whole point of the ablation is that the label is the independent variable.
    """
    key = (str(name).strip() if name is not None else "") or "base"
    if key not in ARMS:
        raise ValueError(f"unknown capability arm {key!r}; known: {', '.join(ARMS)}")
    return ARMS[key]


# ── the capability fence ────────────────────────────────────────────────────
# One marker per line, nothing else on the line. `<!--cap:x-->` opens the branch shown when x is
# available, `<!--cap:!x-->` the branch shown when it is not, `<!--/cap-->` closes. Fences do not
# nest: a capability line describes one capability, and a nested fence would be a line whose
# presence depends on two arms at once, which is exactly the confound the ablation exists to avoid.
_FENCE_OPEN = re.compile(r"^\s*<!--\s*cap:(!?)([A-Za-z_][A-Za-z0-9_]*)\s*-->\s*$")
_FENCE_CLOSE = re.compile(r"^\s*<!--\s*/\s*cap\s*-->\s*$")
_ANY_MARKER = re.compile(r"<!--\s*/?\s*cap\b")


def render_brief(text: str, caps: DriverCapabilities = DEFAULT_CAPABILITIES) -> str:
    """Resolve every capability fence in a brief (or a tool docstring) for ``caps``.

    Marker lines are dropped and the inactive branch's lines with them, so an UNFENCED file renders
    to itself byte for byte and a fenced file renders, under :data:`DEFAULT_CAPABILITIES`, to exactly
    what it said before the fences were added.

    An unknown capability name, an unclosed fence or a stray marker RAISES. This runs on the text
    that becomes the driver's system prompt, so the failure mode of a silent pass-through is a
    marker comment sitting in the prompt — or worse, the withheld branch surviving into the arm that
    was supposed to withhold it. Both are expensive to discover afterwards and one flag to prevent.
    """
    flags = caps.flags
    out: list[str] = []
    # None = outside any fence; True/False = inside one, and whether its lines are kept.
    keep: bool | None = None
    cap_name: str | None = None
    for lineno, line in enumerate(text.split("\n"), start=1):
        m = _FENCE_OPEN.match(line)
        if m:
            negate, name = m.group(1) == "!", m.group(2)
            if name not in flags:
                raise ValueError(f"brief line {lineno}: unknown capability {name!r} in a cap fence; "
                                 f"known: {', '.join(sorted(flags))}")
            if keep is not None and name != cap_name:
                raise ValueError(f"brief line {lineno}: cap fence for {name!r} opened inside the "
                                 f"fence for {cap_name!r}; fences do not nest")
            cap_name = name
            keep = (not flags[name]) if negate else flags[name]
            continue
        if _FENCE_CLOSE.match(line):
            if keep is None:
                raise ValueError(f"brief line {lineno}: <!--/cap--> with no open fence")
            keep, cap_name = None, None
            continue
        if _ANY_MARKER.search(line):
            raise ValueError(f"brief line {lineno}: malformed cap marker — a fence marker must be "
                             f"alone on its line")
        if keep is None or keep:
            out.append(line)
    if keep is not None:
        raise ValueError(f"unclosed cap fence for {cap_name!r} at end of brief")
    return "\n".join(out)
