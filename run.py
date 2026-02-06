#!/usr/bin/env python3
import os
import sys
import time
import signal
import threading
import subprocess
import select
from dataclasses import dataclass
from typing import Dict, List, Optional

# ================================================================
# CONFIGURATION
# ================================================================
GEM5_ROOT = "/workspace/gem5"
GEM5_OPT = os.path.join(GEM5_ROOT, "build/VEGA_X86/gem5.opt")
CONFIG_SCRIPT = os.path.join(GEM5_ROOT, "configs/example/apu_se.py")
GEM5_DEBUG_FLAGS = [
    "HSAPacketProcessor",
    "GPUAgentDisp",
    "GPUCommandProc",
    "GPUKernelInfo",
]

GEM5_DEBUG_FILE = "debug.out"  # written inside each run's outdir

# One level up to allow non-Pannotia GPU benchmarks
RESOURCES_ROOT = "/workspace/gem5-resources/src/gpu"

BENCHMARKS_FILE = "benchmarks.dat"
RESULTS_ROOT = "/workspace/results"

# gem5 -n argument (number of simulated cores/CUs)
GEM5_NUM_CORES = 3  # change this if you want a different -n

GPU_STARTED_PATTERN = "GPU Kernel Completed dump and reset"

# Per-benchmark argument templates.
# Key: relative binary path as used in benchmarks.dat (from RESOURCES_ROOT)
# Value: args template; "{DATASET}" will be replaced with the dataset path.
ARGS_TEMPLATES: Dict[str, str] = {
    "pannotia/bc/bin/bc.gem5": "{DATASET}",
    "pannotia/color/bin/color_max.gem5": "{DATASET} 0",
    "pannotia/pagerank/bin/pagerank_spmv.gem5": "{DATASET}",
    "pannotia/sssp/bin/sssp.gem5": "{DATASET} 0",
    "pannotia/mis/bin/mis_hip.gem5": "{DATASET}",
    # Add non-Pannotia benches here as needed, e.g.:
    # "rodinia/foo/bin/foo.gem5": "-i {DATASET} -t 32",
}

# ================================================================
# GLOBAL HISTORY + LOG HELPERS
# ================================================================

HISTORY: List[str] = []


def log(msg: str = "", prefix_newline: bool = False) -> None:
    """
    Print a line and store it in HISTORY so we can re-render later.
    prefix_newline=True will add a leading newline before msg.
    """
    out = ("\n" + msg) if prefix_newline else msg
    HISTORY.append(out)
    print(out, flush=True)


def rerender_history() -> None:
    """
    Clear the screen and replay all lines stored in HISTORY.
    Used to 'restore' the controller view after exiting check mode.
    """
    sys.stdout.write("\033[2J\033[H")
    sys.stdout.flush()
    for line in HISTORY:
        # We print exactly what we stored (which may already contain \n)
        print(line, flush=True)


# ================================================================
# ALT-SCREEN HANDLING (vim-style UI)
# ================================================================

def enter_alt_screen() -> None:
    """
    Switch to the terminal's alternate screen buffer.
    This behaves like vim/less: you get a clean screen and
    when we leave, the original contents are restored.
    """
    sys.stdout.write("\033[?1049h")
    sys.stdout.flush()


def leave_alt_screen() -> None:
    """
    Return from the alternate screen buffer to the normal one.
    """
    sys.stdout.write("\033[?1049l")
    sys.stdout.flush()


# ================================================================
# DATA STRUCTURES
# ================================================================

@dataclass
class BenchmarkDef:
    name: str
    bin_rel: str
    dataset: Optional[str]
    args_template: str


@dataclass
class RunInfo:
    run_id: str
    bench: BenchmarkDef
    host_core: int           # host CPU core index (for taskset)
    outdir: str
    logfile: str
    process: subprocess.Popen
    gpu_started: bool = False
    finished: bool = False
    returncode: Optional[int] = None


# ================================================================
# UTILS
# ================================================================

def load_benchmarks(file_path: str) -> List[BenchmarkDef]:
    """
    Load benchmarks from benchmarks.dat.

    Format per non-comment, non-empty line:

        relative_binary_path_from_RESOURCES_ROOT : dataset_path

    Examples:
        pannotia/bc/bin/bc.gem5:/root/gem5/1k_128k.gr
        rodinia/foo/bin/foo.gem5:/root/gem5/foo_input.dat
        custom/mytool.gem5:NONE

    Dataset can be NONE / - / null for "no dataset".
    Args templates are looked up in ARGS_TEMPLATES using the binary path key.
    """
    if not os.path.isfile(file_path):
        log(f"[ERROR] benchmarks file not found: {file_path}")
        sys.exit(1)

    benches: List[BenchmarkDef] = []

    with open(file_path, "r") as f:
        for line in f:
            raw = line
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = [p.strip() for p in line.split(":", 1)]
            if len(parts) != 2:
                log(f"[WARN] Skipping malformed line in {file_path}: {raw.strip()}")
                continue

            bin_rel, dataset = parts

            if dataset.lower() in ("none", "null", "-"):
                dataset_val: Optional[str] = None
            else:
                dataset_val = dataset

            # Derive a display name from the binary path (strip directories and extension)
            base = os.path.basename(bin_rel)
            name = os.path.splitext(base)[0] if base else bin_rel

            args_template = ARGS_TEMPLATES.get(bin_rel, "")
            benches.append(
                BenchmarkDef(
                    name=name,
                    bin_rel=bin_rel,
                    dataset=dataset_val,
                    args_template=args_template,
                )
            )

    if not benches:
        log(f"[ERROR] No valid benchmarks found in {file_path}")
        sys.exit(1)

    return benches


def select_benchmarks(benches: List[BenchmarkDef]) -> List[BenchmarkDef]:
    log("-------------------------------------------------")
    log("Available benchmarks (from benchmarks.dat):")
    for i, b in enumerate(benches):
        ds = b.dataset or "NONE"
        log(f"{i + 1}: {b.name:10s}  ({b.bin_rel})  dataset={ds}")

    print()  # selection prompt is interactive; no need to go via log
    print("Select benchmarks to run (in order):")
    print("  - 'all'                  → run all benchmarks")
    print("  - '1,3,5' or '2-4,6'     → indices as shown above")
    sel = input("> ").strip().lower()

    def expand_ranges(s: str) -> List[int]:
        out: List[int] = []
        for part in s.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a, b = part.split("-", 1)
                out.extend(range(int(a), int(b) + 1))
            else:
                out.append(int(part))
        return out

    if sel == "all" or sel == "":
        return benches

    try:
        indices = expand_ranges(sel)
    except ValueError:
        log("[ERROR] Invalid selection string.")
        sys.exit(1)

    chosen: List[BenchmarkDef] = []
    for idx in indices:
        if 1 <= idx <= len(benches):
            chosen.append(benches[idx - 1])
        else:
            log(f"[WARN] Index {idx} out of range, skipping.")
    if not chosen:
        log("[ERROR] No valid benchmarks selected.")
        sys.exit(1)
    return chosen


def select_host_cores(num_benchmarks: int) -> List[int]:
    log("-------------------------------------------------")
    log(f"You selected {num_benchmarks} benchmark(s).")
    print(f"Enter exactly {num_benchmarks} host core index(es) (e.g. '0,1' or '3,4,5'):")
    line = input("> ").strip()
    if not line:
        log("[ERROR] You must specify host core indices.")
        sys.exit(1)
    try:
        cores = [int(x.strip()) for x in line.split(",") if x.strip()]
    except ValueError:
        log("[ERROR] Invalid core index list.")
        sys.exit(1)

    if len(cores) < num_benchmarks:
        log(f"[ERROR] You provided {len(cores)} core indices but {num_benchmarks} benchmarks.")
        log("        Please provide at least one core index per benchmark.")
        sys.exit(1)
    if len(cores) > num_benchmarks:
        log("[WARN] You provided more cores than benchmarks. Extra cores will be ignored.")

    # Only use as many cores as benchmarks
    return cores[:num_benchmarks]


# ================================================================
# RUN + MONITOR
# ================================================================

def watch_log(run_info: RunInfo) -> None:
    """
    Tail the logfile and mark gpu_started when we see GPU_STARTED_PATTERN.
    """
    pattern = GPU_STARTED_PATTERN
    pos = 0
    # Wait until log exists
    while not os.path.exists(run_info.logfile) and run_info.process.poll() is None:
        time.sleep(0.5)

    while run_info.process.poll() is None:
        try:
            with open(run_info.logfile, "r", errors="ignore") as f:
                f.seek(pos)
                new = f.read()
                if new:
                    if (not run_info.gpu_started) and (pattern in new):
                        run_info.gpu_started = True
                        # Leading newline so we don't stomp on "cmd> "
                        log(
                            f"[INFO] [{run_info.run_id}] {run_info.bench.name} "
                            f"(host core {run_info.host_core}) started GPU work.",
                            prefix_newline=True,
                        )
                    pos = f.tell()
        except FileNotFoundError:
            pass
        time.sleep(0.5)


def run_benchmark(bench: BenchmarkDef, host_core: int, run_idx: int) -> RunInfo:
    # Support both relative-to-RESOURCES_ROOT and absolute paths
    bin_path = os.path.join(RESOURCES_ROOT, bench.bin_rel) \
        if not os.path.isabs(bench.bin_rel) else bench.bin_rel

    if not os.path.isfile(bin_path):
        log(f"[ERROR] Binary not found for {bench.name}: {bin_path}")
        raise FileNotFoundError(bin_path)

    # Build argument string using dataset + args_template
    args_str = bench.args_template or ""
    if bench.dataset:
        if "{DATASET}" in args_str:
            args_str = args_str.replace("{DATASET}", bench.dataset)
        elif not args_str:
            # No template, but dataset present → just pass dataset as single arg
            args_str = bench.dataset

    args_str = args_str.strip()

    # Output dir per benchmark + host core + index
    outdir = os.path.join(RESULTS_ROOT,
                          f"{bench.name}_core{host_core}_run{run_idx}")
    os.makedirs(outdir, exist_ok=True)
    logfile = os.path.join(outdir, "console.log")
    errfile = os.path.join(outdir, "error.log")

    # We use taskset to pin gem5 to a specific host core
    #--debug-flags=GPUKernel,HSALauncher,HSAPacketProcessor
    cmd = [
        "taskset", "-c", str(host_core),
        GEM5_OPT,
    ]

    # ---- gem5 binary options (must be before CONFIG_SCRIPT) ----
    if GEM5_DEBUG_FLAGS:
        cmd.append(f"--debug-flags={','.join(GEM5_DEBUG_FLAGS)}")
        # write debug output to per-run outdir
        cmd.append(f"--debug-file={GEM5_DEBUG_FILE}")

    # you can also cap debug spam if you want:
    # cmd.append("--debug-start=0")  # or some tick to start at

    cmd += [
        "-d", outdir,
        CONFIG_SCRIPT,
        "--errout=/dev/null",
        "-n", str(GEM5_NUM_CORES),
        "--benchmark-root", RESOURCES_ROOT,
        "--cpu-type=X86TimingSimpleCPU",
        "-c", bin_path,
    ]
    cmd += ["--gfx-version", "gfx902",] 
    if args_str:
        cmd.extend(["--options", args_str])

    log(f"[LAUNCH] [{bench.name}] host_core={host_core} -> {outdir}")

    # Start process with stdout/stderr to logfile
    with open(logfile, "w") as logf, open(errfile, "w") as errf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=errf)

    run_id = f"R{run_idx}-{bench.name}-core{host_core}"
    ri = RunInfo(
        run_id=run_id,
        bench=bench,
        host_core=host_core,
        outdir=outdir,
        logfile=logfile,
        process=proc,
    )

    # Start a watcher thread for the logfile
    t = threading.Thread(target=watch_log, args=(ri,))
    t.daemon = True
    t.start()

    return ri


def all_done(runs: Dict[str, RunInfo]) -> bool:
    for ri in runs.values():
        if not (ri.finished or (ri.process.poll() is not None)):
            return False
    return True


def update_run_status(runs: Dict[str, RunInfo]) -> None:
    for ri in runs.values():
        if not ri.finished and ri.process.poll() is not None:
            ri.finished = True
            ri.returncode = ri.process.returncode
            status = "OK" if ri.returncode == 0 else f"FAIL (rc={ri.returncode})"
            log(
                f"[DONE] [{ri.run_id}] {ri.bench.name} host_core={ri.host_core} -> {status}",
                prefix_newline=True,
            )


def print_status(runs: Dict[str, RunInfo]) -> None:
    log("-------------------------------------------------", prefix_newline=True)
    log("Current run status:")
    for ri in runs.values():
        if ri.finished:
            state = f"finished rc={ri.returncode}"
        elif ri.process.poll() is not None:
            state = f"exited rc={ri.process.returncode}"
        else:
            state = "running"
        gpu_state = "GPU-started" if ri.gpu_started else "GPU-pending"
        log("  {:20s}  {:10s}  core={:<3d}  {:18s}  {}"
            .format(ri.run_id, ri.bench.name, ri.host_core, state, gpu_state))
    log("-------------------------------------------------")


def kill_run(runs: Dict[str, RunInfo], run_id: str) -> None:
    ri = runs.get(run_id)
    if not ri:
        log(f"[ERROR] No run with id {run_id}", prefix_newline=True)
        return
    if ri.process.poll() is not None:
        log(f"[INFO] Run {run_id} already finished.", prefix_newline=True)
        return
    log(f"[KILL] Sending SIGINT to {run_id} ({ri.bench.name}, host_core={ri.host_core})",
        prefix_newline=True)
    ri.process.send_signal(signal.SIGINT)
    # update_run_status() in the main loop will print [DONE] when it exits.


def terminate_all(runs: Dict[str, RunInfo]) -> None:
    """
    Send SIGINT to all still-running benchmarks.
    """
    log("[TERM] Sending SIGINT to all running benchmarks...", prefix_newline=True)
    for run_id, ri in runs.items():
        if ri.process.poll() is None:
            log(f"       -> {run_id} ({ri.bench.name}, host_core={ri.host_core})")
            ri.process.send_signal(signal.SIGINT)


# ================================================================
# CHECK COMMAND: LIVE LOG VIEW (tail -f style)
# ================================================================

def check_run(runs: Dict[str, RunInfo], run_id: str) -> None:
    ri = runs.get(run_id)
    if not ri:
        log(f"[ERROR] No run with id {run_id}", prefix_newline=True)
        return

    logfile = ri.logfile
    if not os.path.exists(logfile):
        log(f"[ERROR] Log file not found for {run_id}: {logfile}", prefix_newline=True)
        return

    # Clear screen and show a temporary "tail" UI (not stored in HISTORY)
    sys.stdout.write("\033[2J\033[H")
    sys.stdout.flush()

    print(f"=== Live log for {run_id} ({ri.bench.name}) ===")
    print(f"Log file: {logfile}")
    print("Press ENTER to return to the controller.\n")

    # Show last N lines
    N = 50
    try:
        with open(logfile, "r", errors="ignore") as f:
            lines = f.readlines()
        for line in lines[-N:]:
            sys.stdout.write(line)
    except FileNotFoundError:
        pass
    sys.stdout.flush()

    # Start tailing from current end
    try:
        pos = os.path.getsize(logfile)
    except OSError:
        pos = 0

    # Tail loop: read new data, exit when user hits ENTER
    while True:
        # Read any new data from logfile
        try:
            with open(logfile, "r", errors="ignore") as f:
                f.seek(pos)
                new = f.read()
                if new:
                    sys.stdout.write(new)
                    sys.stdout.flush()
                    pos = f.tell()
        except FileNotFoundError:
            print("\n[WARN] Log file disappeared.")
            break

        # Wait up to 0.5s for user input
        rlist, _, _ = select.select([sys.stdin], [], [], 0.5)
        if rlist:
            # Consume the line (we don't care what it is, ENTER is enough)
            sys.stdin.readline()
            break

    # When leaving check mode, restore the controller view from HISTORY
    rerender_history()
    log(f"[INFO] Exited log view for {run_id}.")


# ================================================================
# MAIN LOOP WITH NON-BLOCKING INPUT
# ================================================================

def main() -> None:
    benches = load_benchmarks(BENCHMARKS_FILE)
    chosen = select_benchmarks(benches)
    host_cores = select_host_cores(len(chosen))

    os.makedirs(RESULTS_ROOT, exist_ok=True)

    runs: Dict[str, RunInfo] = {}
    run_idx = 0

    # Launch one benchmark per host core (paired by index)
    for b, core in zip(chosen, host_cores):
        run_idx += 1
        try:
            ri = run_benchmark(b, core, run_idx)
            runs[ri.run_id] = ri
        except FileNotFoundError:
            continue

    if not runs:
        log("[ERROR] No runs started.")
        return

    log("\nAll runs launched.")
    log("Type commands while they run:")
    log("  status               -> show current status")
    log("  kill <run_id>        -> send Ctrl-C to that run")
    log("  check <run_id>       -> live view of that run's console.log (tail -f style)")
    log("  exit                 -> exit the controller (runs keep going)")
    log("  terminate            -> send Ctrl-C to ALL runs and exit controller")
    log("Run IDs are shown in status, e.g. R1-color-core3\n")

    # Print initial prompt (prompt itself is not stored in HISTORY)
    sys.stdout.write("cmd> ")
    sys.stdout.flush()

    try:
        while True:
            # Periodically update run statuses
            update_run_status(runs)

            if all_done(runs):
                log("[INFO] All runs have finished.", prefix_newline=True)
                break

            # Non-blocking check for user input with 1 second timeout
            rlist, _, _ = select.select([sys.stdin], [], [], 1.0)
            if not rlist:
                # No input yet, loop again (status updates keep happening)
                continue

            line = sys.stdin.readline()
            if not line:  # EOF
                log("[INFO] EOF on stdin, exiting controller.", prefix_newline=True)
                break

            cmd = line.strip()
            if not cmd:
                # Reprint prompt and continue
                sys.stdout.write("cmd> ")
                sys.stdout.flush()
                continue

            parts = cmd.split()
            if parts[0] == "status":
                print_status(runs)
            elif parts[0] == "kill" and len(parts) == 2:
                kill_run(runs, parts[1])
            elif parts[0] == "check" and len(parts) == 2:
                check_run(runs, parts[1])
            elif parts[0] == "exit":
                log("[INFO] Exiting controller (runs not killed).", prefix_newline=True)
                break
            elif parts[0] in ("terminate", "quit"):
                terminate_all(runs)
                log("[INFO] Terminate command issued. Exiting controller.", prefix_newline=True)
                break
            else:
                log("[WARN] Unknown command. Use: status | kill <id> | check <id> | exit | terminate",
                    prefix_newline=True)

            # After handling a command, print the prompt again
            sys.stdout.write("cmd> ")
            sys.stdout.flush()

    except KeyboardInterrupt:
        log("[INFO] Controller interrupted (Ctrl-C). "
            "Child runs are NOT automatically killed.", prefix_newline=True)


if __name__ == "__main__":
    # vim-style behaviour: alternate screen buffer for the whole run
    try:
        enter_alt_screen()
        main()
    finally:
        leave_alt_screen()

