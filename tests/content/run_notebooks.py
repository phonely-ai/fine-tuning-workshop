"""Execute the workshop notebooks headless: ``python tests/content/run_notebooks.py [--real-sdk] [names...]``.

By default the kernel imports the fake ``workshop`` SDK in ``tests/content/fake_workshop`` (no API
needed). With ``--real-sdk`` it uses the installed SDK, which must point at a running API (for
example the dev stack started by ``dev/run_dev.sh``). Prints the time each notebook took.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = ROOT / "content" / "notebooks"
HELD = ROOT / "content" / "held" / "notebooks"  # notebook 03, released during the event
EXTRAS = ROOT / "content" / "extras"  # optional notebooks off the main path
FAKE_SDK = Path(__file__).resolve().parent / "fake_workshop"
# The one answer a cell cannot run without, typed as an attendee would: the table's patch for run 2.
TYPED = {'PATCH = ""': 'PATCH = "mixed"'}


def notebook_paths() -> list[Path]:
    """Every notebook in the order attendees run them: the live ones, the held-back ones, the extras."""
    return sorted(NOTEBOOKS.glob("*.ipynb")) + sorted(HELD.glob("*.ipynb")) + sorted(EXTRAS.glob("*.ipynb"))


def run(
    path: Path,
    real_sdk: bool = False,
    timeout: int = 120,
    save: Path | None = None,
    state: Path | None = None,
    home: Path | None = None,
) -> float:
    """Execute one notebook (in memory, with the answers in TYPED filled in); returns seconds taken. Raises on any
    cell error.

    ``save``: a folder to write the executed notebook to (the source notebook is never modified).
    ``state``: a file where the fake SDK keeps jobs and adapters between notebooks.
    ``home``: the kernel's home folder (default: a new temporary folder).
    """
    nbk = nbformat.read(path, as_version=4)
    for cell in nbk.cells:
        if cell.cell_type == "code":
            for old, new in TYPED.items():
                cell.source = cell.source.replace(old, new)
    env_backup = dict(os.environ)
    # A home folder of its own: ws.update_notebooks() in a notebook writes there, never into yours.
    os.environ["HOME"] = str(home or Path(tempfile.mkdtemp(prefix="nb-home-")))
    if not real_sdk:
        os.environ["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(FAKE_SDK), os.environ.get("PYTHONPATH")])
        )
        if state:
            os.environ["FAKE_WORKSHOP_STATE"] = str(state)
    os.environ.setdefault("MPLBACKEND", "Agg")
    try:
        client = NotebookClient(
            nbk, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}
        )
        t0 = time.perf_counter()
        client.execute()
        secs = time.perf_counter() - t0
        if save:
            save.mkdir(parents=True, exist_ok=True)
            nbformat.write(nbk, save / path.name)
        return secs
    finally:
        os.environ.clear()
        os.environ.update(env_backup)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--real-sdk", action="store_true")
    ap.add_argument("--save", type=Path, help="folder for the executed notebooks")
    ap.add_argument("--timeout", type=int, default=120,
                    help="seconds a cell may run (raise it on a GPU, where cells train real models)")
    args = ap.parse_args()
    paths = notebook_paths()
    if args.names:
        paths = [p for p in paths if any(n in p.name for n in args.names)]
    with tempfile.TemporaryDirectory() as tmp:
        for p in paths:
            secs = run(p, args.real_sdk, timeout=args.timeout, save=args.save, state=Path(tmp) / "fake_state.json",
                       home=Path(tmp))
            print(f"{p.name}: {secs:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
