cd /Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks
while read t n r w; do sage -python 13_run.py treecheck $t $n $r $w; done <<'LIST'
A 2 1 122122
A 2 1 1221222
A 2 1 1222122
A 2 1 1211211
A 3 2 2132132
A 3 1 12121
A 5 3 321432543
D 5 5 5321432534
LIST
