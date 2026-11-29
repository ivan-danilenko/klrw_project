#!/bin/bash
# Task A: dot-lemma criterion (EXP) vs complete-ansatz null-homotopy on several prefixes
cd "$(dirname "$0")"
run() { timeout 3000 sage -python 16_dotlemma.py "$@" >> 16_logs/dotlemma.log 2>&1; }
: > 16_logs/dotlemma.log
run A 3 2 213 2
run A 3 2 231 2
run D 4 1 12432 1
run D 4 1 1243 2
run A 4 3 3214 2
run A 4 3 3243 
run A 4 2 21324 3
run D 4 3 32142 3
run A 4 3 32143 2
run D 5 1 1235432 1
echo DONE >> 16_logs/dotlemma.log
