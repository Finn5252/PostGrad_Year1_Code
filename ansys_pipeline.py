# libraries

from __future__ import annotations

import concurrent.futures as cf
import json
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from pack_h5 import CSV_HEADER, read_header

# settings, for the university PC

RUNWB2 = Path(r"C:\Program Files\ANSYS Inc\v252\Framework\bin\Win64\RunWB2.exe")
FLUENT = Path(r"C:\Program Files\ANSYS Inc\v252\fluent\ntbin\win64\fluent.exe")
# SET THIS: a lean copy of the DOE project, with only design point 0 (File > Save As, delete the
# other design points, save). Each session works on its own copy of it, so it is never changed itself
WB_PROJECT = Path(r"C:\Users\26664984\Documents\Masters\Simulations\hydrofoil_lean\hydrofoil_lean.wbpj")
WB_SESSIONS = 4 # Workbench sessions meshing side by side. About 2.5 GB of RAM each
SESSION_ROOT = WB_PROJECT.parent / "sessions" # the per-session copies, made on first use
MAX_PROJECT_GB = 2.0 # refuse to copy a bigger project: it is probably the full DOE project

# The project has a Geometry system (Geom), a standalone Mesh system (SYS) and a Fluent
# system (FLU) holding only Setup and Solution. Each cell is updated through its own system
COMPONENT_SYSTEM = {"Mesh": "SYS", "Setup": "FLU", "Solution": "FLU"}
# Workbench parameter ID of each scalar, and its unit in the expression
PARAM_IDS = {"m": "P1", "p": "P2", "t": "P3", "AoA": "P4", "V_in": "P18"}
PARAM_UNITS = {"AoA": "degree", "V_in": "m s^-1"}

# "Mesh" stops before Fluent. If that update writes no .msh file, "Setup" writes a case without solving
MESH_COMPONENT = "Mesh"
MESH_SUFFIXES = {"Mesh": (".msh", ".msh.h5", ".msh.gz"), "Setup": (".cas.h5", ".cas", ".cas.gz")}
SOLVED_SUFFIXES = (".cas.h5", ".cas", ".cas.gz", ".dat.h5", ".dat", ".dat.gz")

FLUENT_DIMENSION = "2ddp" # must match the DOE solves
FLUENT_THREADS = 1
FLUENT_JOBS = 3 # concurrent Fluent exports, shared by all sessions
FLUENT_TIMEOUT = 1800 # seconds per export
WB_TIMEOUT = 6 * 3600 # seconds for one session's share of a batch
POLL_SECONDS = 5 # how often a running session is checked for finished candidates

TEMPLATE = Path(__file__).with_name("workbench_template.wbjn")

# Printed by Fluent only when the export wrote cell-centred values
CELL_CENTRED_TOKEN = "wrote ascii data on cells"

# The export block is positional: filename, surfaces (none = all cells), comma delimiter,
# variables, end of list, cell-centred. Coordinates are prepended by Fluent itself
_EXPORT = """/file/export/ascii
"{OUT}"
()
yes
cell-volume
pressure
velocity-magnitude
()
yes
/exit yes
"""
# A mesh has no solution, so the flow is initialised to give the export something to write.
# Only the coordinates and cell volumes of this export are used
MESH_JOURNAL = '/file/read-case "{CASE}"\n/solve/initialize/initialize-flow\n' + _EXPORT
SOLVED_JOURNAL = '/file/read-case "{CASE}"\n/file/read-data "{DATA}"\n' + _EXPORT

SNAPSHOT_MARKERS = ("-setup-output", "-setup_output")
CASE_SUFFIXES = (".cas.h5", ".cas.gz", ".cas")
DATA_SUFFIXES = (".dat.h5", ".dat.gz", ".dat")


@dataclass
class Candidate:
    "One design to mesh (and solve, for verification), with its own folder"
    id: str
    folder: Path
    design: dict # m, p, t, AoA
    v_in: float
    ok: bool = False
    csv: Path | None = None
    error: str = ""
    wb_seconds: float = float("nan")


def expressions(design: dict, v_in: float) -> list[list[str]]:
    "Workbench expressions, with units where the parameter has them"
    values = {**design, "V_in": v_in}
    out = []
    for name, pid in PARAM_IDS.items():
        unit = PARAM_UNITS.get(name)
        text = repr(float(values[name]))
        out.append([pid, f"{text} [{unit}]" if unit else text])
    return out


# Workbench

def _folder_gb(folder: Path) -> float:
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1e9


def session_projects(n: int) -> list[Path]:
    """n copies of WB_PROJECT, one per Workbench session, since two sessions cannot open one project.

    A copy is made again when WB_PROJECT has been saved since, so a change to the lean
    project reaches every session.
    """
    if not WB_PROJECT.exists():
        raise FileNotFoundError(f"Workbench project not found: {WB_PROJECT}. Set WB_PROJECT")
    files = WB_PROJECT.with_name(WB_PROJECT.stem + "_files")
    size = _folder_gb(files) if files.exists() else 0.0
    if size > MAX_PROJECT_GB:
        raise SystemExit(f"{files} holds {size:.1f} GB. Point WB_PROJECT at a lean copy with only "
                         f"design point 0 (or raise MAX_PROJECT_GB)")
    stamp = WB_PROJECT.stat().st_mtime
    out = []
    for k in range(n):
        dest = SESSION_ROOT / f"s{k}"
        proj = dest / WB_PROJECT.name
        marker = dest / "copied_from.json"
        fresh = (marker.exists() and proj.exists()
                 and json.loads(marker.read_text()).get("mtime") == stamp)
        if not fresh:
            print(f"[ansys] copying {WB_PROJECT.name} for session {k}")
            shutil.rmtree(dest, ignore_errors = True)
            dest.mkdir(parents = True)
            shutil.copy2(WB_PROJECT, proj)
            if files.exists():
                # a lock left by an open or crashed Workbench would stop the copy opening
                shutil.copytree(files, dest / files.name,
                                ignore = shutil.ignore_patterns("*.lock", ".lock*", "*.lck"))
            marker.write_text(json.dumps({"source": str(WB_PROJECT), "mtime": stamp}))
        out.append(proj)
    return out


def _read_status(c: Candidate, fallback: str) -> None:
    status_path = c.folder / "wb_status.json"
    if not status_path.exists():
        c.ok, c.error = False, fallback
        return
    status = json.loads(status_path.read_text())
    c.ok = bool(status.get("ok"))
    c.wb_seconds = float(status.get("seconds", float("nan")))
    if not c.ok:
        c.error = "Workbench: " + status.get("error", "unknown error").strip().splitlines()[-1]


def run_workbench(cands: list[Candidate], batch_dir: Path, component: str,
                  suffixes: tuple[str, ...], project: Path = WB_PROJECT,
                  on_done = None, label: str = "") -> None:
    """Update the given component once per candidate, in one Workbench session on project.

    on_done(candidate) is called as each candidate finishes, while the session carries
    on with the next, so its Fluent export can start straight away.
    """
    if not project.exists():
        raise FileNotFoundError(f"Workbench project not found: {project}. Set WB_PROJECT")
    if not RUNWB2.exists():
        raise FileNotFoundError(f"RunWB2.exe not found: {RUNWB2}")
    batch_dir.mkdir(parents = True, exist_ok = True)
    for c in cands:
        c.folder.mkdir(parents = True, exist_ok = True)
        (c.folder / "wb_status.json").unlink(missing_ok = True)

    done = batch_dir / "wb_done.json"
    done.unlink(missing_ok = True)
    request = {
        "project": str(project),
        "system": COMPONENT_SYSTEM[component],
        "component": component,
        "suffixes": list(suffixes),
        "done": str(done),
        "candidates": [{"id": c.id, "out_dir": str(c.folder),
                        "expressions": expressions(c.design, c.v_in)} for c in cands],
    }
    req_path = batch_dir / "wb_request.json"
    req_path.write_text(json.dumps(request, indent = 2))
    journal = batch_dir / "wb_journal.wbjn"
    journal.write_text(TEMPLATE.read_text(encoding = "utf-8").replace("{REQUEST}", str(req_path)),
                       encoding = "utf-8")

    log_path = batch_dir / "wb_log.txt"
    print(f"[ansys] Workbench{label}: {len(cands)} candidate(s), {component} update, log {log_path}")
    timed_out = False
    t0 = time.time()
    reported: set[str] = set()

    def report_finished() -> None:
        for c in cands:
            if c.id not in reported and (c.folder / "wb_status.json").exists():
                reported.add(c.id)
                _read_status(c, "")
                if on_done is not None:
                    on_done(c)

    with open(log_path, "w", encoding = "utf-8", errors = "replace") as log:
        proc = subprocess.Popen(wb_command(journal), cwd = batch_dir,
                                stdout = log, stderr = subprocess.STDOUT)
        while proc.poll() is None:
            if time.time() - t0 > WB_TIMEOUT:
                proc.kill()
                proc.wait()
                timed_out = True # candidates without a status file are reported as failed below
                break
            time.sleep(POLL_SECONDS)
            report_finished()
        rc = None if timed_out else proc.returncode
    report_finished()
    print(f"[ansys] Workbench{label} finished in {(time.time() - t0) / 60:.1f} min (exit code {rc})")

    # why no candidate was attempted, if Workbench stopped before its loop
    startup = ""
    if done.exists():
        d = json.loads(done.read_text())
        if not d.get("finished"):
            startup = f"Workbench failed while {d.get('step')}: {d.get('error', '').strip()}"
    elif timed_out:
        startup = f"Workbench timed out after {WB_TIMEOUT} s"
    else:
        startup = (f"Workbench exited (code {rc}) without running the journal to the end; "
                   f"see {log_path} and {journal}")
    if startup and not reported:
        print(f"[ansys]{label} {startup}")

    for c in cands:
        if c.id not in reported:
            _read_status(c, startup or f"Workbench wrote no status, see {log_path}")


def wb_command(journal: Path) -> list[str]:
    "The batch command line, replaceable in tests"
    return [str(RUNWB2), "-B", "-R", str(journal)]


# Fluent

def _strip(name: str, suffixes) -> str | None:
    low = name.lower()
    for s in suffixes:
        if low.endswith(s):
            return name[: -len(s)]
    return None


def pair_case_and_data(folder: Path) -> tuple[Path, Path]:
    "The solved case and its highest-iteration data file, paired by stem"
    cases = []
    for p in folder.iterdir():
        stem = _strip(p.name, CASE_SUFFIXES)
        if stem is not None and not any(m in stem.lower() for m in SNAPSHOT_MARKERS):
            cases.append((stem, p))
    datas = []
    for p in folder.iterdir():
        stem = _strip(p.name, DATA_SUFFIXES)
        if stem is None:
            continue
        m = re.match(r"^(?P<stem>.+)-(?P<iter>\d+)$", stem)
        datas.append((m.group("stem"), int(m.group("iter")), p) if m else (stem, -1, p))
    pairs = []
    for stem, case in cases:
        matched = sorted([(it, p) for s, it, p in datas if s == stem], key = lambda t: t[0])
        if matched:
            pairs.append((case, matched[-1][1]))
    if not pairs:
        raise RuntimeError(f"no case/data pair in {folder}")
    # the most recently written pair, if an update left more than one
    return max(pairs, key = lambda cd: cd[1].stat().st_mtime)


def mesh_file(folder: Path, suffixes: tuple[str, ...]) -> Path:
    "The newest mesh (or, with MESH_COMPONENT = 'Setup', unsolved case) the update wrote"
    hits = [p for p in folder.iterdir() if p.name.lower().endswith(suffixes)]
    if not hits:
        raise RuntimeError(f"no file ending in {suffixes} in {folder}")
    return max(hits, key = lambda p: p.stat().st_mtime)


def export_cells(case: Path, data: Path | None, out_csv: Path) -> None:
    "Run Fluent in batch on one case (and data) and check the cell-centred export"
    template = SOLVED_JOURNAL if data is not None else MESH_JOURNAL
    text = (template.replace("{CASE}", case.resolve().as_posix())
                    .replace("{OUT}", out_csv.resolve().as_posix()))
    if data is not None:
        text = text.replace("{DATA}", data.resolve().as_posix())
    workdir = out_csv.parent
    out_csv.unlink(missing_ok = True) # an existing file would raise an overwrite prompt
    jou = workdir / "export.jou"
    jou.write_text(text, encoding = "utf-8")

    cmd = [str(FLUENT), FLUENT_DIMENSION, "-g", f"-t{FLUENT_THREADS}", "-i", jou.name, "-wait"]
    proc = subprocess.run(cmd, cwd = workdir, capture_output = True, text = True,
                          timeout = FLUENT_TIMEOUT)
    stdout = proc.stdout or ""
    (workdir / "fluent_stdout.log").write_text(stdout, encoding = "utf-8", errors = "replace")
    (workdir / "fluent_stderr.log").write_text(proc.stderr or "", encoding = "utf-8", errors = "replace")

    if not out_csv.exists() or out_csv.stat().st_size == 0:
        raise RuntimeError(f"Fluent wrote no CSV (rc={proc.returncode}), see {workdir}")
    if CELL_CENTRED_TOKEN not in stdout.lower():
        raise RuntimeError(f"'{CELL_CENTRED_TOKEN}' missing from Fluent output, may be node values")
    header = read_header(out_csv)
    if header != CSV_HEADER:
        raise RuntimeError(f"export header {header}, expected {CSV_HEADER}")


def export_one(c: Candidate, solved: bool, suffixes: tuple[str, ...]) -> None:
    "The Fluent export of one candidate Workbench finished"
    if not c.ok:
        return
    try:
        if solved:
            case, data = pair_case_and_data(c.folder)
        else:
            case, data = mesh_file(c.folder, suffixes), None
        out = c.folder / "cells.csv"
        export_cells(case, data, out)
        c.csv = out
    except Exception as exc: # noqa: BLE001, one failed design must not stop the generation
        c.ok, c.error = False, f"Fluent: {exc}"


def mesh_and_export(cands: list[Candidate], batch_dir: Path, solve: bool = False,
                    sessions: int | None = None) -> None:
    """Workbench then Fluent for a batch of candidates.

    The candidates are dealt round-robin to up to WB_SESSIONS Workbench sessions running
    at once, each on its own copy of the project. Each finished candidate goes straight
    to a shared pool of FLUENT_JOBS exports. Fills in ok, csv and error on each
    candidate. solve = False stops at the mesh, solve = True runs the full CFD.
    """
    if solve:
        component, suffixes = "Solution", SOLVED_SUFFIXES
    else:
        component, suffixes = MESH_COMPONENT, MESH_SUFFIXES[MESH_COMPONENT]
    n = max(1, min(sessions or WB_SESSIONS, len(cands)))
    projects = session_projects(n)
    groups = [cands[k::n] for k in range(n)]

    lock = threading.Lock()
    with cf.ThreadPoolExecutor(max_workers = FLUENT_JOBS) as exports:
        futures: list[cf.Future] = []

        def submit(c: Candidate) -> None:
            with lock:
                futures.append(exports.submit(export_one, c, solve, suffixes))

        def session(k: int) -> None:
            try:
                run_workbench(groups[k], batch_dir / f"wb{k}", component, suffixes,
                              project = projects[k], on_done = submit,
                              label = f" session {k}" if n > 1 else "")
            except Exception as exc: # noqa: BLE001, the other sessions carry on
                for c in groups[k]:
                    if not c.ok and not c.error:
                        c.error = f"Workbench session {k}: {exc}"

        with cf.ThreadPoolExecutor(max_workers = n) as wb:
            list(wb.map(session, range(n)))
        for f in list(futures):
            f.result()
