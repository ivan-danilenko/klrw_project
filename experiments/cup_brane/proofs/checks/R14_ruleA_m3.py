# R14 -- rule M3 (15 section 4.2): "b'(pi') any linker of pi" vs "b'(pi') = z_out(pi) (type I)": same (iii) multiplicities?  log R14_logs/ruleA_m3_readings.log
import sys, importlib
sys.path.insert(0, "/Users/marco/Documents/-research/klrw_project/experiments/cup_brane/proofs/checks")
R = importlib.import_module("R14_ruleA")
for case, i in ((("A",5,2),0), (("A",6,2),0), (("A",7,2),5), (("A",7,2),0), (("A",6,3),11), (("D",5,5),2), (("D",5,5),3)):
    step, how = R.make_step(case, i)
    res = []
    for fl in ({"m3", "noA"}, {"m3", "noA", "typeIonlyM3"}):
        g = R.RuleAGen(step, fl)
        terms = {}
        for U in step.S.vertices():
            if step.p in U:
                for rec in g.raw_terms(U):
                    if rec[0] == "iii":
                        terms[(U, rec[6]["q"])] = rec[4]
        res.append((dict(g.stats), terms))
    print(case, i, "any-linker:", res[0][0], "type-I-only:", res[1][0], "same (iii) multiplicities:", res[0][1] == res[1][1], flush=True)
