"""Result logs survive killed and repeated runs (qnsb.rowlog)."""

import csv

from qnsb import rowlog as RL

FIELDS = ("job", "method", "value")


def _rows(job, n):
    return [{"job": job, "method": f"m{i}", "value": f"{job}.{i}"} for i in range(n)]


def test_append_writes_one_header_and_whole_jobs(tmp_path):
    path = str(tmp_path / "log.csv")
    RL.append_rows(path, FIELDS, _rows(0, 3))
    RL.append_rows(path, FIELDS, _rows(1, 2))
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["value"] for r in rows] == ["0.0", "0.1", "0.2", "1.0", "1.1"]


def test_partial_last_line_is_cut_before_appending(tmp_path):
    path = str(tmp_path / "log.csv")
    RL.append_rows(path, FIELDS, _rows(0, 2))
    with open(path, "ab") as f:
        f.write(b"1,m0,1.")                       # a run killed mid-write
    assert RL.repair_tail(path) == len(b"1,m0,1.")
    assert RL.repair_tail(path) == 0
    RL.append_rows(path, FIELDS, _rows(1, 1))
    rows, skipped, repeated = RL.read_rows(path, ("job", "method"))
    assert [r["value"] for r in rows] == ["0.0", "0.1", "1.0"]
    assert (skipped, repeated) == (0, 0)


def test_reading_skips_broken_rows_and_keeps_one_copy(tmp_path):
    path = str(tmp_path / "log.csv")
    RL.append_rows(path, FIELDS, _rows(0, 2))
    with open(path, "a", newline="") as f:
        f.write("0,m1\r\n")                        # too few fields
        f.write("0,m1,0.1,extra\r\n")              # too many fields
    RL.append_rows(path, FIELDS, _rows(0, 2))      # the same job written twice
    rows, skipped, repeated = RL.read_rows(path, ("job", "method"))
    assert [r["value"] for r in rows] == ["0.0", "0.1"]
    assert (skipped, repeated) == (2, 2)


def test_missing_file_reads_as_empty(tmp_path):
    path = str(tmp_path / "absent.csv")
    assert RL.read_rows(path, ("job",)) == ([], 0, 0)
    assert RL.repair_tail(path) == 0
