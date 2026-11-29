#!/bin/bash
# Task A: Hom / Ext dimensions in the complete ansatz (16_dims.py) on small words of the test set
cd "$(dirname "$0")"
: > 16_logs/dims.log
run() { echo "=== $*" >> 16_logs/dims.log; timeout 3000 sage -python 16_dims.py "$@" >> 16_logs/dims.log 2>&1; }
run A 3 2 2312
run A 3 2 2132
run A 3 2 213 M=u_2
run D 4 1 12432 M=u_1
run A 4 3 3243 M=u_2
run A 4 3 3423 M=u_2
run D 4 3 32142 M=u_3
run A 4 3 32143 M=u_2
run D 4 1 124321 M=r_2^2*t_2_3*t_2_4 which=R,H,E
run A 4 3 321432 M=r_3^2*u_2*t_3_4*u_3 which=R,H
echo DONE >> 16_logs/dims.log
