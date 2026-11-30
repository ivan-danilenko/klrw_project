"""23, round 5 -- Serre straightening of the tangent states (23_staterule.py part 4) to whole states: from the tangent state of
every type smooth at p_min whose tangent state is not whole, search states reachable by invertible swaps and up to 3 Serre
moves x y x -> x x y (L) or y x x (R) (x black, y an adjacent black colour or the red of colour x) for a whole state.
    python3 23_straighten.py CASE      (needs 23_data/{tangent,whole,chars}_CASE.json)"""
import json, sys
from collections import Counter, defaultdict
case=sys.argv[1]
tg=json.load(open('23_data/tangent_%s.json'%case)); w=json.load(open('23_data/whole_%s.json'%case)); d=json.load(open('23_data/chars_%s.json'%case))
t,n=d['ct']
if t=='A': adj={frozenset((i,i+1)) for i in range(1,n)}
else: adj={frozenset((i,i+1)) for i in range(1,n-1)}|{frozenset((n-2,n))}
def invsw(x,y):
    if x[0]=='W' and y[0]=='W': return False
    if x[0]=='W' or y[0]=='W':
        r,b=(x,y) if x[0]=='W' else (y,x); return int(r[1:])!=int(b)
    return x!=y and frozenset((int(x),int(y))) not in adj
def linked(x,y):
    # Serre-type pair: x black, y adjacent black or the red of x's colour
    if x[0]=='W': return False
    if y[0]=='W': return int(y[1:])==int(x)
    return frozenset((int(x),int(y))) in adj
def moves(u):
    for i in range(len(u)-1):
        if invsw(u[i],u[i+1]): yield ('swap', u[:i]+(u[i+1],u[i])+u[i+2:])
    for i in range(len(u)-2):
        x,y,z=u[i],u[i+1],u[i+2]
        if x==z and linked(x,y):
            yield ('L', u[:i]+(x,x,y)+u[i+3:])   # x y x -> x^(2) y
            yield ('R', u[:i]+(y,x,x)+u[i+3:])   # x y x -> y x^(2)
stat=Counter(); ex=[]
for nm,o in tg.items():
    if not o['smooth'] or o['whole']: continue
    whole=set(w['ordinary'].get(nm,[]))|set(w['divided'].get(nm,[]))
    start=tuple(o['state'].split())
    # BFS with number of Serre moves and their kinds
    seen={start:()}; frontier=[start]; found=[]
    for depth in range(4):
        new=[]
        for u in frontier:
            # swap closure first
            pass
        # do closure under swaps at each level
        level=set(frontier)
        st=list(frontier)
        while st:
            u=st.pop()
            for k,v in moves(u):
                if k=='swap' and v not in seen:
                    seen[v]=seen[u]; st.append(v); level.add(v)
        hits=[(seen[u],' '.join(u)) for u in level if ' '.join(u) in whole]
        if hits:
            found=hits; break
        for u in level:
            for k,v in moves(u):
                if k!='swap' and v not in seen:
                    seen[v]=seen[u]+(k,); new.append(v)
        frontier=new
    kinds=Counter(h[0] for h in found)
    stat[(len(found)>0, tuple(sorted(set(h[0] for h in found))))]+=1
    if len(ex)<10: ex.append((nm,o['state'],found[:3]))
print(case, dict(stat))
for e in ex: print('  ',e)
