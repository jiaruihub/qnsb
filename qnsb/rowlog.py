"""Append-only CSV result logs that survive interrupted and repeated runs.

The long experiments append each finished job's rows to a CSV and, when rerun,
skip the jobs already there.  These helpers make that safe on a cluster:

* each job's rows go to disk in one write call, so a job is either present
  in full or absent;
* a line cut off by a run killed mid-write is removed before appending;
* reading skips rows that do not parse and keeps one copy of rows repeated by
  a rerun or by two runs sharing the file (the runs are deterministic, so
  repeated rows carry the same numbers).
"""

from __future__ import annotations

import csv
import io
import os


def repair_tail(path):
    """Cut a partial last line (one without its newline).  Returns the number
    of bytes removed."""
    if not os.path.exists(path):
        return 0
    with open(path, "rb+") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        if size == 0:
            return 0
        f.seek(size - 1)
        if f.read(1) == b"\n":
            return 0
        pos, chunk = size, 4096
        while pos > 0:
            start = max(0, pos - chunk)
            f.seek(start)
            block = f.read(pos - start)
            i = block.rfind(b"\n")
            if i >= 0:
                keep = start + i + 1
                break
            pos = start
        else:
            keep = 0
        f.truncate(keep)
        return size - keep


def append_rows(path, fields, rows):
    """Append ``rows`` (dicts) with a single write call, after a header if
    the file is new or empty."""
    buf = io.StringIO()
    wr = csv.DictWriter(buf, fieldnames=fields)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        wr.writeheader()
    wr.writerows(rows)
    data = buf.getvalue().encode()
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        while data:
            data = data[os.write(fd, data):]
    finally:
        os.close(fd)


def read_rows(path, id_fields):
    """Rows of a result CSV as string dicts.  Rows with missing or extra
    fields are skipped; rows that repeat an earlier row's ``id_fields`` are
    dropped.  Returns (rows, skipped, repeated)."""
    if not os.path.exists(path):
        return [], 0, 0
    rows, seen, skipped, repeated = [], set(), 0, 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if None in r or any(v is None for v in r.values()):
                skipped += 1
                continue
            key = tuple(r.get(k) for k in id_fields)
            if None in key:
                skipped += 1
                continue
            if key in seen:
                repeated += 1
                continue
            seen.add(key)
            rows.append(r)
    return rows, skipped, repeated
