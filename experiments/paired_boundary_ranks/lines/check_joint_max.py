"""Count simultaneous Hamiltonian orders across consecutive row blocks."""
from itertools import permutations
rows=('01234','14320','23401','30142','42013')
def adj(r,s,u,v,typ):
    if u==v:return True
    return (r+u-s-v)%5==0 if typ==0 else rows[r][u]==rows[s][v]
def count(types):
 total=0
 for order in permutations(range(5)):
    ways=[24]*5
    for r,s in zip(order,order[1:]):
        starts=[sum(ways[u] for u in range(5) if all(adj(r,s,u,v,typ) for typ in types)) for v in range(5)]
        total_start=sum(starts)
        ways=[6*(total_start-x) for x in starts]
    total+=sum(ways)
 return total
if __name__ == "__main__":
    for types in ([0], [1], [0, 1]):
        orders = count(types)
        print(types, orders, orders // 2)
