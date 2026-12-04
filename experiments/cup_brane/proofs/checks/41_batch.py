"""
41 -- batch driver (resumable): runs a list of jobs, at most N at a time, each under the watchdog 22_watch.py, from the
folder experiments/cup_brane.  A job whose log already ends with "# watchdog: exit 0" is skipped; a job whose log exists
but did not end so is renamed <log>_v<k>_failed_or_cut.log and rerun.

    python3 proofs/checks/41_batch.py JOBFILE N
JOBFILE: one job per line:  LOGNAME|MEM_GB|TIMEOUT_S|command ...   (LOGNAME relative to proofs/checks/41_logs/)
N: the number of jobs at once, or the path of a file holding that number (re-read every 5 s, so the number can be
changed while the driver runs, e.g. to respect a limit on processes shared with other jobs).
"""
import os
import sys
import time
import subprocess

CB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOGS = os.path.join(CB, "proofs", "checks", "41_logs")


def done(log):
    if not os.path.exists(log):
        return False
    with open(log, "rb") as f:
        f.seek(0, 2)
        n = f.tell()
        f.seek(max(0, n - 400))
        tail = f.read().decode(errors="replace")
    return "# watchdog: exit 0" in tail


def main():
    jobfile, Narg = sys.argv[1], sys.argv[2]

    def nmax():
        if os.path.exists(Narg):
            try:
                return int(open(Narg).read().strip())
            except ValueError:
                return 0
        return int(Narg)
    jobs = []
    for line in open(jobfile):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, mem, to, cmd = line.split("|", 3)
        jobs.append((os.path.join(LOGS, name), mem, to, cmd))
    todo = []
    for (log, mem, to, cmd) in jobs:
        if done(log):
            print("skip (done):", log, flush=True)
            continue
        if os.path.exists(log):
            k = 1
            while os.path.exists(log[:-4] + "_v%d_failed_or_cut.log" % k):
                k += 1
            os.rename(log, log[:-4] + "_v%d_failed_or_cut.log" % k)
            print("renamed unfinished log:", log, flush=True)
        todo.append((log, mem, to, cmd))
    running = []
    while todo or running:
        running = [(p, lg) for (p, lg) in running if p.poll() is None]
        while todo and len(running) < nmax():
            log, mem, to, cmd = todo.pop(0)
            full = ["caffeinate", "-i", "python3", "proofs/checks/22_watch.py", "--mem-gb", mem, "--timeout", to,
                    "--log", log, "--"] + cmd.split()
            p = subprocess.Popen(full, cwd=CB, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            running.append((p, log))
            print(time.strftime("%H:%M:%S"), "started", os.path.basename(log), flush=True)
        time.sleep(5)
    print(time.strftime("%H:%M:%S"), "all jobs finished", flush=True)
    for (log, mem, to, cmd) in jobs:
        print(("OK   " if done(log) else "FAIL ") + os.path.basename(log), flush=True)


if __name__ == "__main__":
    main()
