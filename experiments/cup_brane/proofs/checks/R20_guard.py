"""
R20 -- run a command with a wall-clock timeout and a resident-memory cap (whole process tree), logging to a file.

    python3 R20_guard.py LOG TIMEOUT_S MAX_GB cmd args...
"""
import os
import subprocess
import sys
import time


def tree_rss_kb(pid):
    try:
        out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,rss="], capture_output=True, text=True).stdout
    except Exception:
        return 0
    kids = {}
    rss = {}
    for line in out.splitlines():
        w = line.split()
        if len(w) != 3:
            continue
        p, pp, r = int(w[0]), int(w[1]), int(w[2])
        kids.setdefault(pp, []).append(p)
        rss[p] = r
    tot, todo = 0, [pid]
    while todo:
        p = todo.pop()
        tot += rss.get(p, 0)
        todo.extend(kids.get(p, []))
    return tot


def main():
    log, timeout, maxgb = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    cmd = sys.argv[4:]
    t0 = time.time()
    peak = 0
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        reason = None
        while p.poll() is None:
            time.sleep(2)
            r = tree_rss_kb(p.pid)
            peak = max(peak, r)
            if r > maxgb * 1024 * 1024:
                reason = "memory %.1f GB" % (r / 1024 / 1024)
            elif time.time() - t0 > timeout:
                reason = "timeout %.0f s" % timeout
            if reason:
                os.killpg(p.pid, 9)
                p.wait()
                break
    with open(log, "a") as f:
        f.write("\n[R20_guard] exit %s, %s, %.0f s, peak RSS %.2f GB\n" % (
            p.returncode, reason or "finished", time.time() - t0, peak / 1024 / 1024))
    print("[R20_guard]", log, p.returncode, reason or "finished", "%.0fs" % (time.time() - t0),
          "peak %.2f GB" % (peak / 1024 / 1024))


if __name__ == "__main__":
    main()
