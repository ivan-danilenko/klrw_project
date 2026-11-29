#!/bin/bash
# Coordinator's sequential reruns after the pipeline agent stopped its batch: one job at a time under the 12 GB watchdog.
cd "$(dirname "$0")"
W="python3 22_watch.py --mem-gb 12"
echo "== D5w1 $(date)";        $W --timeout 7200 --log 22_logs/D5_w1.log -- sage -python 22_brane.py D 5 1 --workers 2 --worker-mem-gb 2 --bound 4 --negctrl --h0 module; echo "== D5w1 exit $? $(date)"
echo "== step0_A5w3 $(date)";  $W --timeout 9000 --log 22_logs/A5_w3_step0_w1.log -- sage -python 22_brane.py A 5 3 --edges "1->0" --bound 4 --workers 1 --worker-mem-gb 1; echo "== step0_A5w3 exit $? $(date)"
echo "== step0_D5w5 $(date)";  $W --timeout 9000 --log 22_logs/D5_w5_step0_w1.log -- sage -python 22_brane.py D 5 5 --edges "1->0" --bound 4 --workers 1 --worker-mem-gb 1; echo "== step0_D5w5 exit $? $(date)"
