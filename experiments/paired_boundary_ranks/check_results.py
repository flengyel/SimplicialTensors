"""Cross-check totals, distribution marginals, group action and classification."""
from common_actions import CYCLIC, OTHER, verify
from collections import Counter
from csv import reader
from pathlib import Path
from math import factorial, perm

root = Path(__file__).resolve().parents[1] / "results" / "paired_boundary_ranks"

def lines(square):
    return {frozenset(5*r+c for r in range(5) for c in range(5)
                      if (r,c,square[r][c])[axis] == value)
            for axis in range(3) for value in range(5)}

def load_csv(name):
    with (root / name).open() as file:
        table=reader(file)
        next(table)
        return [tuple(map(int,row)) for row in table]

def main():
    verify()
    common = lines(CYCLIC) & lines(OTHER)
    assert len(common) == 11
    assert sorted(sum(C.isdisjoint(D) for D in common) for C in common) == [0] + [4]*10

    rows = [tuple(map(int,line.split())) for line in (root/'lines/joint.txt').read_text().splitlines()[1:]]
    assert sum(map(sum,rows)) == 2*factorial(5)**6//4
    assert sum(rows[-1]) == sum(row[-1] for row in rows) == 38220595200
    assert rows[-1][-1] == 9626688000

    cyclic=load_csv('cyclic_orders.csv')
    assert sum(r[-1] for r in cyclic) == 2*factorial(7)*4**6//4
    assert sum(r[-1] for r in cyclic if r[3]==34) == 64 and min(r[2] for r in cyclic)==36
    for filename,groups in [('six_order_ranks.csv',15),('six_order_ordinary.csv',7)]:
        data=load_csv('census/'+filename)
        assert len({row[1:] for row in data})==groups and all(sum(row[1:])==perm(25,6) for row in data)
    assert len({row[2] for row in load_csv('census/six_order_ranks.csv')})==15
    joint=load_csv('census/six_order_pair.csv')
    assert all(count==4*orbits for _,_,count,orbits in joint)
    assert sum(r[-1] for r in joint)==perm(25,6)//4
    for g in [0,1]:
        accum = Counter()
        for r in joint: accum[r[g]] += r[2]
        catalog=load_csv('census/six_order_ranks.csv')
        assert [accum[k] for k in range(0,11,2)]==list(catalog[1-g][1:])
    local=load_csv('census/local_boundary.csv')
    assert len({r[3] for r in local})==15
    walks=[tuple(map(int,line.split(','))) for line in (root/'census/n6.csv').read_text().splitlines()]
    assert all(sum(r[2:])==2995500 for r in walks)
    assert len({r[2] for r in walks})==15
    assert [r[2] for r in walks]==[r[-1] for r in load_csv('census/induced.csv')]
    sample=load_csv('supplement/sample.csv')
    assert sum(r[-1] for r in sample)==4000000
    print('All checks passed.')


if __name__ == "__main__":
    main()
