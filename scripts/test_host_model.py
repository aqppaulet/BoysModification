#!/usr/bin/env python3
"""CPU model of the exact bucket-major scan and warp-local stable scatter."""
import random
import unittest

def model(records,categories):
    tile=256;nt=(len(records)+tile-1)//tile
    hist=[[0]*nt for _ in range(categories)]
    category=lambda key:categories-1-((key>>6)*25+(key&63))
    for i,(key,value) in enumerate(records):hist[category(key)][i//tile]+=1
    offset=[[0]*nt for _ in range(categories)];prefix=0
    for c in range(categories):
        for t in range(nt):offset[c][t]=prefix;prefix+=hist[c][t]
    out=[None]*len(records)
    for t in range(nt):
        warps=[[0]*categories for _ in range(8)]
        segment=records[t*tile:(t+1)*tile]
        for j,(key,_) in enumerate(segment):warps[j//32][category(key)]+=1
        for j,record in enumerate(segment):
            key,_=record;c=category(key);w=j//32;lane=j%32
            mask=sum(1<<k for k in range(32)
                     if w*32+k<len(segment) and segment[w*32+k][0]==key)
            local=(mask&((1<<lane)-1)).bit_count()
            dst=offset[c][t]+sum(warps[z][c] for z in range(w))+local
            if out[dst] is not None:raise AssertionError('overlapping writes')
            out[dst]=record
    return out

class Tests(unittest.TestCase):
    def test_stability_and_permutation(self):
        rng=random.Random(20241101)
        for methods in [2,3]:
            for n in [0,1,31,32,33,127,128,255,256,257,1023,1025,32768]:
                keys=[(m<<6)|degree for m in range(methods) for degree in range(25)]
                cases=[[rng.choice(keys) for _ in range(n)], [keys[0]]*n,
                       [keys[-1]]*n, [keys[i%len(keys)] for i in range(n)]]
                for kk in cases:
                    with self.subTest(methods=methods,n=n):
                        records=list(zip(kk,range(n)))
                        self.assertEqual(model(records,25*methods),
                                         sorted(records,key=lambda r:r[0],reverse=True))

if __name__=='__main__':unittest.main()
