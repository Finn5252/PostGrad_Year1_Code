# libraries

from __future__ import annotations

import ctypes
import json
import re
import shutil
import subprocess
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path

from pack_h5 import NODE_COLUMNS, missing_columns, read_header

# settings

RUNWB2 = Path(r"C:\Program Files\ANSYS Inc\v252\Framework\bin\Win64\RunWB2.exe")
FLUENT = Path(r"C:\Program Files\ANSYS Inc\v252\fluent\ntbin\win64\fluent.exe")
# a lean copy of the DOE project, holding only design point 0
WB_PROJECT = Path(r"C:\Users\26664984\Documents\Masters\Simulations\revision 3\Beckert_Finn_Simulations_Lean.wbpj")
SESSION_ROOT = WB_PROJECT.parent / "sessions" # each session works on its own copy of the project
MAX_PROJECT_GB = 2.0 # a larger project is probably the full DOE, and is not copied
TEMPLATE = Path(__file__).with_name("workbench_template.wbjn")

WB_SESSIONS = 4 # Workbench sessions running side by side, about 2.5 GB of RAM each
WB_ATTEMPTS = 2 # tries per design
WB_TIMEOUT = 6 * 3600 # seconds before a session is stopped
MESH_STALL = 20 * 60 # seconds without a finished mesh before a session is stopped, normally about 4 min
LAUNCH_WAIT = 120 # longest wait in seconds for a session to open its project before the next is launched
LAUNCH_TRIES = 4 # launches of a session that dies before its first design
LOCK_STALE = 5 * 60 # seconds before another session may take over the geometry lock, normally about 1 min
POLL_SECONDS = 5 # seconds between checks on a running session

FLUENT_DIMENSION = "2ddp" # as for the DOE solves
FLUENT_THREADS = 1
FLUENT_JOBS = 3 # Fluent exports running at the same time
FLUENT_TIMEOUT = 1800 # seconds per export

MESH_COMPONENT = "Mesh" # "Mesh", or "Setup" if the mesh update writes no .msh file

# Workbench systems of the project, and the one that updates each component
GEOMETRY_SYSTEM = "Geom"
COMPONENT_SYSTEM = {"Mesh": "SYS", "Setup": "FLU", "Solution": "FLU"}

# Workbench parameter ID and unit of each scalar
PARAM_IDS = {"m": "P1", "p": "P2", "t": "P3", "AoA": "P4", "V_in": "P18"}
PARAM_UNITS = {"AoA": "degree", "V_in": "m s^-1"}

# files written by the update of each component
CASE_SUFFIXES = (".cas.h5", ".cas.gz", ".cas")
DATA_SUFFIXES = (".dat.h5", ".dat.gz", ".dat")
OUTPUT_SUFFIXES = {
    "Mesh": (".msh", ".msh.h5", ".msh.gz"),
    "Setup": CASE_SUFFIXES,
    "Solution": CASE_SUFFIXES + DATA_SUFFIXES,
}
SNAPSHOT_MARKERS = ("-setup-output", "-setup_output") # unsolved copies of the case

CELL_CENTRED_TOKEN = "wrote ascii data on cells" # printed by Fluent only for cell-centred values

# the answers are positional: file, surfaces (none = all cells), comma delimiter, fields, cell-centred
EXPORT_JOURNAL = """/file/export/ascii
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
# a mesh has no solution, so the flow is initialised to give the export something to write
MESH_JOURNAL = '/file/read-case "{CASE}"\n/solve/initialize/initialize-flow\n' + EXPORT_JOURNAL
SOLVED_JOURNAL = '/file/read-case "{CASE}"\n/file/read-data "{DATA}"\n' + EXPORT_JOURNAL

# held while a session starts up, since several starting at once crashed Workbench
LAUNCH_LOCK = threading.Lock()


@dataclass
class Candidate:
    "One design to mesh or solve, with its own folder"
    id: str
    folder: Path
    design: dict # m, p, t, AoA
    v_in: float
    ok: bool = False
    csv: Path | None = None # the Fluent export
    error: str = ""
    wb_seconds: float = float("nan")


# Workbench projects

def project_files(project: Path) -> Path:
    "The folder Workbench keeps beside a project"
    return project.with_name(project.stem + "_files")


def check_project() -> None:
    if not RUNWB2.exists():
        raise FileNotFoundError(f"RunWB2.exe not found: {RUNWB2}")
    if not WB_PROJECT.exists():
        raise FileNotFoundError(f"Workbench project not found: {WB_PROJECT}")
    size = sum(f.stat().st_size for f in project_files(WB_PROJECT).rglob("*") if f.is_file()) / 1e9
    if size > MAX_PROJECT_GB:
        raise ValueError(f"{WB_PROJECT.name} holds {size:.1f} GB, over MAX_PROJECT_GB -- keep only design point 0")


def session_project(k: int) -> Path:
    "The copy of WB_PROJECT used by session k, made again whenever WB_PROJECT has been saved since"
    # changing the layout number replaces every existing copy
    source = {"source": str(WB_PROJECT), "mtime": WB_PROJECT.stat().st_mtime, "layout": 2}
    folder = SESSION_ROOT / f"s{k}"
    marker = folder / "copied_from.json"
    if marker.exists() and (folder / WB_PROJECT.name).exists() and json.loads(marker.read_text()) == source:
        return folder / WB_PROJECT.name

    print(f"[ansys] copying {WB_PROJECT.name} for session {k}")
    shutil.rmtree(folder, ignore_errors = True)
    if folder.exists(): # still held open by a stopped session
        folder = SESSION_ROOT / f"s{k}_{uuid.uuid4().hex[:6]}"
    folder.mkdir(parents = True)
    project = folder / WB_PROJECT.name
    shutil.copy2(WB_PROJECT, project)
    if project_files(WB_PROJECT).exists():
        # a lock left by an open or crashed Workbench would stop the copy from opening
        shutil.copytree(project_files(WB_PROJECT), project_files(project),
                        ignore = shutil.ignore_patterns("*.lock", ".lock*", "*.lck"))
    (folder / "copied_from.json").write_text(json.dumps(source))
    return project


def discard_copy(project: Path) -> None:
    "Have session_project copy the project again, since a crash may have damaged it"
    try:
        (project.parent / "copied_from.json").unlink(missing_ok = True)
    except OSError:
        pass


# Workbench sessions

def close_crash_windows() -> int:
    "Close the 'encountered a problem' windows of Workbench, which hold up a session. Returns how many"
    user32 = ctypes.WinDLL("user32", use_last_error = True)
    callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [callback, wintypes.LPARAM]
    user32.EnumChildWindows.argtypes = [wintypes.HWND, callback, wintypes.LPARAM]
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.SendMessageTimeoutW.argtypes = [
        wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPWSTR,
        wintypes.UINT, wintypes.UINT, ctypes.c_void_p,
    ]
    user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    WM_CLOSE, WM_GETTEXT, SMTO_ABORTIFHUNG = 0x0010, 0x000D, 0x0002 # Windows message codes
    found = []

    def window_text(hwnd) -> str:
        "The text of everything inside a window"
        texts = []

        @callback
        def read_child(child, _):
            # GetWindowText cannot read the controls of another program, so the text is asked for by message
            buffer = ctypes.create_unicode_buffer(1024)
            user32.SendMessageTimeoutW(child, WM_GETTEXT, 1024, buffer, SMTO_ABORTIFHUNG, 500, None)
            texts.append(buffer.value)
            return True

        user32.EnumChildWindows(hwnd, read_child, 0)
        return " ".join(texts)

    @callback
    def check_window(hwnd, _):
        title = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, title, 256)
        if user32.IsWindowVisible(hwnd) and title.value.strip().lower() == "ansys workbench":
            if "encountered a problem" in window_text(hwnd).lower():
                found.append(hwnd)
        return True

    user32.EnumWindows(check_window, 0)
    for hwnd in found:
        user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
    return len(found)


def expressions(design: dict, v_in: float) -> list[list[str]]:
    "Workbench parameter IDs and values, with units where the parameter has them"
    values = {**design, "V_in": v_in}
    out = []
    for name, param_id in PARAM_IDS.items():
        text = repr(float(values[name]))
        if name in PARAM_UNITS:
            text += f" [{PARAM_UNITS[name]}]"
        out.append([param_id, text])
    return out


def write_journal(cands: list[Candidate], batch_dir: Path, component: str, project: Path) -> Path:
    "Write the request read by the journal, and the journal itself"
    request = {
        "project": str(project),
        "system": COMPONENT_SYSTEM[component],
        "component": component,
        "geometry_system": GEOMETRY_SYSTEM,
        "lock": str(SESSION_ROOT / "geometry.lock"),
        "lock_stale": LOCK_STALE,
        "owner": uuid.uuid4().hex,
        "suffixes": list(OUTPUT_SUFFIXES[component]),
        "started": str(batch_dir / "wb_started.json"),
        "done": str(batch_dir / "wb_done.json"),
        "candidates": [
            {"id": c.id, "out_dir": str(c.folder), "expressions": expressions(c.design, c.v_in)}
            for c in cands
        ],
    }
    request_path = batch_dir / "wb_request.json"
    request_path.write_text(json.dumps(request, indent = 2))
    journal = batch_dir / "wb_journal.wbjn"
    text = TEMPLATE.read_text(encoding = "utf-8").replace("{REQUEST}", str(request_path))
    journal.write_text(text, encoding = "utf-8")
    return journal


def read_status(cand: Candidate) -> None:
    "Fill in the result that the journal wrote for one candidate"
    status = json.loads((cand.folder / "wb_status.json").read_text())
    cand.ok = bool(status.get("ok"))
    cand.wb_seconds = float(status.get("seconds", float("nan")))
    if not cand.ok:
        cand.error = "Workbench: " + status.get("error", "unknown error").strip().splitlines()[-1]


def run_workbench(
        cands: list[Candidate],
        batch_dir: Path,
        component: str,
        project: Path,
        on_done, # called with each candidate as soon as it is finished
        label: str,
) -> bool:
    "Update the component for every candidate in one session. False if it died before the first one"
    batch_dir.mkdir(parents = True, exist_ok = True)
    for c in cands:
        c.folder.mkdir(parents = True, exist_ok = True)
        (c.folder / "wb_status.json").unlink(missing_ok = True)
        c.ok, c.error, c.csv = False, "", None
    started, done = batch_dir / "wb_started.json", batch_dir / "wb_done.json"
    started.unlink(missing_ok = True)
    done.unlink(missing_ok = True)
    journal = write_journal(cands, batch_dir, component, project)
    log_path = batch_dir / "wb_log.txt"
    print(f"[ansys] {label}: {len(cands)} candidate(s), {component} update, log {log_path}")

    stall = MESH_STALL if component == "Mesh" else WB_TIMEOUT # a solve has no usual duration
    waiting = list(cands)
    stopped = ""

    def collect() -> bool:
        "Pass on the candidates finished since the last check"
        finished = [c for c in waiting if (c.folder / "wb_status.json").exists()]
        for c in finished:
            waiting.remove(c)
            read_status(c)
            on_done(c)
        return bool(finished)

    with log_path.open("w", encoding = "utf-8", errors = "replace") as log:
        with LAUNCH_LOCK:
            proc = subprocess.Popen([str(RUNWB2), "-B", "-R", str(journal)], cwd = batch_dir,
                                    stdout = log, stderr = subprocess.STDOUT)
            t0 = last = time.time()
            while proc.poll() is None and not started.exists() and time.time() - t0 < LAUNCH_WAIT:
                time.sleep(min(1, POLL_SECONDS))

        while proc.poll() is None:
            now = time.time()
            if now - t0 > WB_TIMEOUT or now - last > stall:
                stopped = f"Workbench stopped: no design finished for {(now - last) / 60:.0f} min"
                # /T also ends the programs that Workbench started
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output = True)
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                break
            time.sleep(POLL_SECONDS)
            if collect():
                last = time.time()
    collect()
    print(f"[ansys] {label} finished in {(time.time() - t0) / 60:.1f} min (exit code {proc.returncode})")

    # the reason given to every candidate without a status
    if stopped:
        reason = stopped
    elif done.exists():
        result = json.loads(done.read_text())
        reason = f"Workbench wrote no status, see {log_path}"
        if not result["finished"]:
            reason = f"Workbench failed while {result['step']}: {result['error'].strip()}"
    else:
        reason = f"Workbench exited (code {proc.returncode}) before the end of the journal, see {log_path}"
    for c in waiting:
        c.error = reason
    if waiting:
        print(f"[ansys] {label}: {len(waiting)} candidate(s) not finished. {reason}")
    return len(waiting) < len(cands) or done.exists() or bool(stopped)


# Fluent

def strip_suffix(name: str, suffixes: tuple[str, ...]) -> str | None:
    "The name without its suffix, or None if it has none of them"
    for s in suffixes:
        if name.lower().endswith(s):
            return name[:-len(s)]
    return None


def solved_files(folder: Path) -> tuple[Path, Path]:
    "The solved case and its data file with the most iterations"
    cases, datas = {}, {}
    for path in folder.iterdir():
        stem = strip_suffix(path.name, CASE_SUFFIXES)
        if stem is not None and not any(m in stem.lower() for m in SNAPSHOT_MARKERS):
            cases[stem] = path
        stem = strip_suffix(path.name, DATA_SUFFIXES)
        if stem is not None:
            # the data file is named after the case, with the iteration number at the end
            found = re.match(r"^(.+)-(\d+)$", stem)
            name, iteration = (found[1], int(found[2])) if found else (stem, -1)
            datas.setdefault(name, []).append((iteration, path))

    pairs = [(case, max(datas[stem])[1]) for stem, case in cases.items() if stem in datas]
    if not pairs:
        raise RuntimeError(f"no case and data pair in {folder}")
    # the most recent pair, if the update left more than one
    return max(pairs, key = lambda pair: pair[1].stat().st_mtime)


def mesh_file(folder: Path) -> Path:
    "The newest mesh in the folder"
    suffixes = OUTPUT_SUFFIXES[MESH_COMPONENT]
    paths = [p for p in folder.iterdir() if p.name.lower().endswith(suffixes)]
    if not paths:
        raise RuntimeError(f"no file ending in {suffixes} in {folder}")
    return max(paths, key = lambda p: p.stat().st_mtime)


def export_cells(case: Path, data: Path | None, out_csv: Path) -> None:
    "Export the cell-centred values of one case with Fluent, with the columns the surrogate and the force integration need"
    text = MESH_JOURNAL if data is None else SOLVED_JOURNAL.replace("{DATA}", data.resolve().as_posix())
    text = text.replace("{CASE}", case.resolve().as_posix()).replace("{OUT}", out_csv.resolve().as_posix())
    folder = out_csv.parent
    out_csv.unlink(missing_ok = True) # an existing file would raise an overwrite prompt
    (folder / "export.jou").write_text(text, encoding = "utf-8")

    proc = subprocess.run(
        [str(FLUENT), FLUENT_DIMENSION, "-g", f"-t{FLUENT_THREADS}", "-i", "export.jou", "-wait"],
        cwd = folder, capture_output = True, text = True, timeout = FLUENT_TIMEOUT,
    )
    stdout = proc.stdout or ""
    (folder / "fluent_stdout.log").write_text(stdout, encoding = "utf-8", errors = "replace")
    (folder / "fluent_stderr.log").write_text(proc.stderr or "", encoding = "utf-8", errors = "replace")

    if not out_csv.exists() or out_csv.stat().st_size == 0:
        raise RuntimeError(f"Fluent wrote no CSV (rc={proc.returncode}), see {folder}")
    if CELL_CENTRED_TOKEN not in stdout.lower():
        raise RuntimeError(f"'{CELL_CENTRED_TOKEN}' missing from the Fluent output -- node values?")
    header = read_header(out_csv)
    missing = missing_columns(header, [*NODE_COLUMNS, "static_pressure"])
    if missing:
        raise RuntimeError(f"column(s) {missing} missing or repeated in the export, found {header}")


def export_candidate(cand: Candidate, solve: bool) -> None:
    if not cand.ok:
        return
    try:
        case, data = solved_files(cand.folder) if solve else (mesh_file(cand.folder), None)
        export_cells(case, data, cand.folder / "cells.csv")
        cand.csv = cand.folder / "cells.csv"
    except Exception as exc: # one failed design must not stop the generation
        cand.ok, cand.error = False, f"Fluent: {exc}"


# full pipeline

def watch_crash_windows(finished: threading.Event) -> None:
    "Close crash windows until the round is finished"
    while not finished.wait(POLL_SECONDS):
        try:
            n = close_crash_windows()
        except Exception as exc: # a session held up by a window is still stopped by MESH_STALL
            print(f"[ansys] cannot look for crash windows: {exc}")
            return
        if n:
            print(f"[ansys] closed {n} Ansys crash window(s) at {time.strftime('%H:%M:%S')}")


def run_session(k: int, cands: list[Candidate], batch_dir: Path, component: str, on_done) -> None:
    "One Workbench session on its own copy of the project, launched again if it dies at startup"
    project = None
    try:
        for launch in range(1, LAUNCH_TRIES + 1):
            project = session_project(k)
            if run_workbench(cands, batch_dir / f"wb{k}", component, project, on_done, f"Workbench session {k}"):
                break
            discard_copy(project)
            if launch < LAUNCH_TRIES:
                print(f"[ansys] launching session {k} again ({launch + 1} of {LAUNCH_TRIES})")
    except Exception as exc: # the other sessions carry on
        for c in cands:
            if not c.ok and not c.error:
                c.error = f"Workbench session {k}: {exc}"
    if project is not None and any(c.error.startswith("Workbench") for c in cands):
        discard_copy(project)


def run_round(cands: list[Candidate], batch_dir: Path, solve: bool, sessions: int) -> None:
    "Every candidate once, shared between the sessions, with each export started as soon as it can be"
    component = "Solution" if solve else MESH_COMPONENT
    n = min(sessions, len(cands))
    shutil.rmtree(SESSION_ROOT / "geometry.lock", ignore_errors = True) # left by a stopped run

    finished = threading.Event()
    watcher = threading.Thread(target = watch_crash_windows, args = (finished,), daemon = True)
    watcher.start()
    try:
        # leaving the outer block waits for the exports, leaving the inner one for the sessions
        with ThreadPoolExecutor(max_workers = FLUENT_JOBS) as exports:
            def on_done(cand: Candidate) -> None:
                exports.submit(export_candidate, cand, solve)

            with ThreadPoolExecutor(max_workers = n) as pool:
                for k in range(n):
                    pool.submit(run_session, k, cands[k::n], batch_dir, component, on_done)
    finally:
        finished.set()
        watcher.join()


def mesh_and_export(
        cands: list[Candidate], batch_dir: Path, solve: bool = False, sessions: int = WB_SESSIONS,
) -> None:
    "Mesh (or solve) every candidate and export its cells, filling in ok, csv and error on each"
    check_project()
    run_round(cands, batch_dir, solve, sessions)
    for attempt in range(1, WB_ATTEMPTS):
        failed = [c for c in cands if not c.ok]
        if not failed:
            break
        print(f"[ansys] trying {len(failed)} failed design(s) again: "
              + "; ".join(f"{c.id} ({c.error[:120]})" for c in failed))
        run_round(failed, batch_dir / f"retry{attempt}", solve, sessions)
