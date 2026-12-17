"""Peak LIVE memory (tracemalloc) + peak RSS of the two-pass streaming read of a big XLSX with formulas.

Usage: python scripts/memory_bench/bench_xlsx.py [rows]   (default 200000 rows x 10 cols)

The workbook has 6 value columns and 4 formula columns written without a cached value (as a
script would write them). It measures what the tabular pipeline does per sheet: pass A
(``scan_tabular_file``) and pass B (``iter_sheet_batches`` in batches of 500, one batch alive).
Each phase runs in a fresh subprocess so the RSS peak is not polluted by the previous one.
"""

import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

ROWS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 200_000


def build(path: Path) -> None:
    import openpyxl

    wb = openpyxl.Workbook(write_only=True)
    ws = wb.create_sheet("data")
    ws.append(["id", "name", "qty", "price", "note", "ref", "total", "double", "label", "flag"])
    for r in range(2, ROWS + 2):
        ws.append(
            [
                r,
                f"item {r}",
                r % 17,
                (r % 100) / 4,
                f"note {r % 50}",
                f"ref-{r:07d}",
                f"=C{r}*D{r}",
                f"=C{r}*2",
                f'=B{r}&"-"&F{r}',
                f"=IF(C{r}>8,1,0)",
            ]
        )
    wb.save(path)


def measure(path: Path, phase: str) -> None:
    from scinr.newton.tabular.reader import iter_sheet_batches, scan_tabular_file

    phases = {
        "A": ("pass A scan", lambda: scan_tabular_file(path)),
        "B": ("pass B batches", lambda: sum(len(b) for b in iter_sheet_batches(path, "data", 500))),
    }
    label, fn = phases[phase]
    tracemalloc.start()
    t = time.time()
    out = fn()
    peak = tracemalloc.get_traced_memory()[1] / 1024 / 1024
    tracemalloc.stop()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / 1024 / 1024 if sys.platform == "darwin" else rss / 1024
    print(
        f"{label:16} tracemalloc peak = {peak:7.1f} MB  RSS peak = {rss_mb:7.0f} MB  "
        f"{time.time() - t:6.1f}s"
    )
    del out


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] == "--measure":
        measure(Path(sys.argv[2]), sys.argv[3])
        sys.exit()
    p = Path(tempfile.mkdtemp()) / "big.xlsx"
    build(p)
    print(f"{ROWS} rows, file = {p.stat().st_size / 1024 / 1024:.1f} MB")
    for phase in ("A", "B"):
        subprocess.run([sys.executable, __file__, "--measure", str(p), phase], check=True)
