"""Extract clues from issue text: Python stack-trace frames and code identifiers.

Frames keep their order (outermost call first, as Python prints them), because
the entry frame and the raising frame play different roles in the model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

FRAME_RE = re.compile(r'File "(?P<path>[^"]+)", line (?P<line>\d+), in (?P<func>[^\s]+)')
HEADER_RE = re.compile(r"Traceback \(most recent call last\):")
EXC_RE = re.compile(r"^\s*(?P<type>[A-Za-z_][\w.]*(?:Error|Exception|Warning|Exit|Interrupt))(?::\s*(?P<msg>.*))?$")
BACKTICK_RE = re.compile(r"`([^`\n]{1,200})`")
IDENT_RE = re.compile(r"[A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)*")


@dataclass
class Frame:
    path: str
    line: int
    func: str

    @property
    def module_path(self) -> str:
        """Path from the last 'site-packages/' or 'dist-packages/' on, with forward slashes."""
        p = self.path.replace("\\", "/")
        for marker in ("site-packages/", "dist-packages/"):
            if marker in p:
                return p.rsplit(marker, 1)[1]
        return p.lstrip("./")


@dataclass
class Traceback:
    frames: list[Frame] = field(default_factory=list)
    exc_type: str | None = None
    exc_msg: str | None = None


def parse_tracebacks(text: str) -> list[Traceback]:
    """Find every Python traceback in ``text`` (chained exceptions give several)."""
    out: list[Traceback] = []
    current: Traceback | None = None
    for raw in text.splitlines():
        line = raw.strip().strip("`")
        if HEADER_RE.search(line):
            current = Traceback()
            out.append(current)
            continue
        if current is None:
            continue
        m = FRAME_RE.search(line)
        if m:
            current.frames.append(Frame(m["path"], int(m["line"]), m["func"]))
            continue
        m = EXC_RE.match(line)
        if m and current.frames and current.exc_type is None:
            current.exc_type, current.exc_msg = m["type"], (m["msg"] or "").strip()
            current = None
    return [tb for tb in out if tb.frames]


def backtick_identifiers(text: str) -> list[str]:
    """Dotted identifiers inside `inline code`, e.g. `Session.request()` gives Session.request."""
    seen: dict[str, None] = {}
    for chunk in BACKTICK_RE.findall(text):
        for ident in IDENT_RE.findall(chunk):
            if len(ident) > 2:
                seen.setdefault(ident, None)
    return list(seen)
