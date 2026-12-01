The three largest complexes are committed gzipped only: kosz26p1_A5_w3.json.gz, kosz26_A5_w2.json.gz, kosz26_D5_w1.json.gz.
Since round 4 (after R26b) no gunzip is needed: every front-26 script that reads a stored complex goes through
checks/26_jsonio.py, which accepts X.json or X.json.gz interchangeably (26_fibre.py, 26_exactK.py, 26_typesjson.py), and the
writers (26_koszul.py, 26_koszul3.py) write X.json.gz when the file is above 2 MB. A local uncompressed copy, if present,
is byte-identical to the committed .gz (checked 2026-11-30 for the three files above).
