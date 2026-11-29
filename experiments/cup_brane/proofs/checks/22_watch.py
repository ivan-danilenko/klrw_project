"""
22 -- watchdog runner: run one command, kill its whole process tree if the resident memory of the tree exceeds a
limit or a wall-clock timeout is reached.  The child's stdout/stderr go to a log file; a final status line is appended.

    python3 22_watch.py --mem-gb 12 --timeout 3600 --log 22_logs/run.log -- sage -python 22_brane.py A 3 2

Exit code: the child's exit code; 137 if killed for memory, 124 if killed for time.
"""
import os
import sys
import time
import signal
import subprocess


def tree_rss_kb(root):
    """resident memory (kB) of `root` and all its descendants (ps snapshot)"""
    try:
        out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,rss="], capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return 0, [root]
    kids = {}
    rss = {}
    for line in out.splitlines():
        w = line.split()
        if len(w) != 3:
            continue
        pid, ppid, r = int(w[0]), int(w[1]), int(w[2])
        kids.setdefault(ppid, []).append(pid)
        rss[pid] = r
    tot, todo, seen = 0, [root], []
    while todo:
        p = todo.pop()
        seen.append(p)
        tot += rss.get(p, 0)
        todo.extend(kids.get(p, []))
    return tot, seen


def main():
    args = sys.argv[1:]
    mem_gb, timeout, logp = 12.0, 3600.0, None
    while args and args[0] != "--":
        a = args.pop(0)
        if a == "--mem-gb":
            mem_gb = float(args.pop(0))
        elif a == "--timeout":
            timeout = float(args.pop(0))
        elif a == "--log":
            logp = args.pop(0)
        else:
            raise SystemExit("unknown option %s" % a)
    assert args and args[0] == "--", "usage: 22_watch.py [--mem-gb G] [--timeout S] [--log F] -- command ..."
    cmd = args[1:]
    logf = open(logp, "a") if logp else sys.stdout
    logf.write("# watchdog: %s | mem limit %.1f GB | timeout %.0f s | start %s\n" % (
        " ".join(cmd), mem_gb, timeout, time.strftime("%Y-%m-%d %H:%M:%S")))
    logf.flush()
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
    peak = 0
    status = None
    while True:
        try:
            rc = p.wait(timeout=3)
            status = "exit %d" % rc
            break
        except subprocess.TimeoutExpired:
            pass
        kb, pids = tree_rss_kb(p.pid)
        peak = max(peak, kb)
        if kb > mem_gb * 1024 * 1024:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            rc, status = 137, "KILLED: resident memory %.2f GB > %.1f GB" % (kb / 1048576.0, mem_gb)
            break
        if time.time() - t0 > timeout:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            rc, status = 124, "KILLED: timeout %.0f s" % timeout
            break
    logf.write("# watchdog: %s after %.0f s, peak resident memory of the process tree %.2f GB\n" % (
        status, time.time() - t0, peak / 1048576.0))
    logf.flush()
    sys.exit(rc)


if __name__ == "__main__":
    main()
