"""Parse CHB-MIT chbXX-summary.txt into an absolute timeline (spec §5).

Times are seconds from the start of the first listed file. File start/end
clock times are converted to an absolute axis, adding a day whenever the clock
goes backwards (recordings span midnight; CHB-MIT also writes hours >= 24).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class FileEntry:
    name: str
    start: float | None = None          # absolute seconds
    end: float | None = None
    seizures_rel: list[tuple[int, int]] = field(default_factory=list)  # seconds from file start

    @property
    def seizures_abs(self) -> list[tuple[float, float]]:
        return [(self.start + a, self.start + b) for a, b in self.seizures_rel]


def _clock(s: str) -> int:
    h, m, sec = (int(x) for x in s.strip().split(":"))
    return h * 3600 + m * 60 + sec


def parse_summary(path: str | Path) -> list[FileEntry]:
    files: list[FileEntry] = []
    cur: FileEntry | None = None
    clocks: list[tuple[int, int]] = []
    for line in Path(path).read_text(errors="replace").splitlines():
        line = line.strip()
        if line.startswith("File Name:"):
            cur = FileEntry(name=line.split(":", 1)[1].strip())
            files.append(cur)
            clocks.append((None, None))
        elif line.startswith("File Start Time:") and cur is not None:
            clocks[-1] = (_clock(line.split(":", 1)[1]), clocks[-1][1])
        elif line.startswith("File End Time:") and cur is not None:
            clocks[-1] = (clocks[-1][0], _clock(line.split(":", 1)[1]))
        elif re.match(r"Seizure( \d+)? Start Time", line) and cur is not None:
            cur.seizures_rel.append([int(re.findall(r"(\d+)\s*seconds", line)[0]), None])
        elif re.match(r"Seizure( \d+)? End Time", line) and cur is not None:
            cur.seizures_rel[-1][1] = int(re.findall(r"(\d+)\s*seconds", line)[0])
    for f in files:
        f.seizures_rel = [tuple(s) for s in f.seizures_rel]
        if any(b is None for _, b in f.seizures_rel):
            raise ValueError(f"{path}: seizure without end time in {f.name}")
    if all(c[0] is not None and c[1] is not None for c in clocks):
        day = 0
        prev_start = None
        first = None
        for f, (st, en) in zip(files, clocks):
            a = st + day * 86400
            if prev_start is not None and a < prev_start:
                day += 1
                a += 86400
            e = en + day * 86400
            if e < a:
                e += 86400
            if first is None:
                first = a
            f.start, f.end = float(a - first), float(e - first)
            prev_start = a
    return files


def all_seizures(files: list[FileEntry]) -> list[tuple[float, float]]:
    out = []
    for f in files:
        if f.start is None:
            raise ValueError("timeline unavailable: summary has no file start times")
        out.extend(f.seizures_abs)
    return sorted(out)
