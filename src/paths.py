"""Executable paths for every signed minimum parity tree up to four inputs.
All numbered input wires and all truth tables are checked after every single edit.
No SAT package, circuit canonicalizer or numerical dependency is required.
"""
from itertools import permutations,product
from collections import defaultdict
from functools import lru_cache
import json, math
from pathlib import Path

@lru_cache(None)
def inputs(n):
    return [sum(1<<j for j in range(1<<n) if (j>>i)&1) for i in range(n)]
@lru_cache(None)
def table(n,x,y,f):
    r=0
    for a,b in product(range(2),repeat=2):
        if f>>(2*a+b)&1:r|=(x if a else ~x)&(y if b else ~y)
    return r&((1<<(1<<n))-1)
def target(n,op):
    z=inputs(n)[0]
    for v in inputs(n)[1:]:z=table(n,z,v,op)
    return z
def trees(n,op):
    # Each merge consumes two available wires, creates one new wire.
    def gen(v,g,s):
        if len(v)==1:
            yield tuple(g)
            return
        for a,b in permutations(v,2):
            for bit in ([0] if op==8 else ([s] if len(v)==2 else [0,1])):
                yield from gen([u for u in v if u not in (a,b)]+[n+len(g)],
                               g+[(a,b,9 if bit else op)],s^bit)
    yield from gen(list(range(n)),[],0)

class Trace:
    def __init__(self,n,op,tree,d):
        self.n=n;self.op=op;self.d=d;self.goal=target(n,op)
        self.g=[None]*n+list(tree[:-1])+[(0,0,0)]*d+[tree[-1]]
        self.last=len(self.g)-1;self.changes=0;self.check()
    def check(self):
        v=inputs(self.n).copy()
        for a,b,m in self.g[self.n:]:
            assert 0<=a<len(v) and 0<=b<len(v) and 0<=m<16
            v.append(table(self.n,v[a],v[b],m))
        assert v[-1]==self.goal
        return v
    def edit(self,i,triple):
        a,b,m=self.g[i];x,y,f=triple
        assert (a!=x)+(b!=y)+(m^f).bit_count()==1
        self.g[i]=triple;self.check();self.changes+=1
    def set(self,i,a,b,m):
        x,y,z=self.g[i]
        if x!=a:self.edit(i,(a,y,z))
        if y!=b:self.edit(i,(a,b,z))
        self.bits(i,m)
    def bits(self,i,m):
        x,y,z=self.g[i]
        while m!=z:
            z^=(m^z)&-(m^z);self.edit(i,(x,y,z))
    def redirect(self,src,dst):
        for j in range(min(src,dst)+1,self.last+1):
            a,b,m=self.g[j]
            if src==a:self.edit(j,(dst,b,m));a=dst
            if src==b:self.edit(j,(a,dst,m))
    def move(self,i,j):
        assert i!=j and j<self.last and j not in self.live()
        self.set(j,*self.g[i]);self.redirect(i,j)
        self.set(i,0,0,0)
    def at(self,path):
        i=self.last
        for s in path:i=self.g[i][int(s)]
        return i
    def live(self):
        used={self.last}
        for i in range(self.last,self.n-1,-1):
            if i in used:used.update(self.g[i][:2])
        return sorted(i for i in used if i>=self.n)
    def park(self,pos):
        # Place all holes before the live gate of zero-based rank pos.
        live=self.live()
        assert len(live)==self.n-1
        for j in range(self.n,self.last):
            if j not in live:self.set(j,0,0,0)
        for r,i in enumerate(live[:-1]):
            if i!=self.n+r:self.move(i,self.n+r)
        for r in range(len(live)-2,pos-1,-1):
            self.move(self.n+r,self.n+r+self.d)
        return list(range(self.n+pos,self.n+pos+self.d))
    def rewrite(self,path,kind):
        # Non-root substitution: build an equivalent output and swing the consumer.
        p=self.at(path)
        if path and self.op==6:
            holes=self.park(self.live().index(self.at(path[:-1])))
            p=self.at(path);a,b,m=self.g[p];h=holes[0]
            if kind=='swap':self.set(h,b,a,m)
            elif kind=='flip':
                x,y,r=self.g[a];self.set(h,x,y,15-r)
                self.set(holes[1],h,b,15-m);h=holes[1]
            else:
                x,y,r=self.g[b];assert r==6
                self.set(h,a,x,6);self.set(holes[1],h,y,m);h=holes[1]
            self.redirect(p,h);return
        holes=self.park(self.live().index(p));p=self.at(path)
        a,b,m=self.g[p]
        if self.op==8:
            h=holes[0];self.set(h,a,b,8);self.edit(p,(h,b,8))
            if kind=='swap':
                self.edit(p,(h,a,8));self.edit(p,(b,a,8))
            else:
                x,y,r=self.g[b];assert r==8
                self.edit(p,(h,y,8));self.edit(h,(a,x,8))
            return
        u,f,v=holes[:3]
        self.set(u,a,a,12);self.set(f,a,b,m);self.set(v,u,f,m)
        self.edit(p,(u,b,m));self.edit(p,(u,v,m))
        if kind=='swap':
            self.set(u,b,b,12);self.edit(p,(b,v,m));self.edit(p,(b,a,m))
        elif kind=='flip':
            x,y,r=self.g[a];self.bits(u,0)
            for j in [v,p]:self.bits(j,10 if m==6 else 5)
            self.bits(u,15)
            for j in [p,v]:self.bits(j,15-m)
            self.set(u,x,y,15-r);self.edit(p,(u,b,15-m))
            assert a not in self.live()
            self.bits(a,15-r);self.edit(p,(a,b,15-m))
        else:
            x,y,r=self.g[b];assert m==r==6
            self.set(u,a,x,6);self.edit(p,(u,y,6))
    def leaves(self,path):
        i=self.at(path)
        if i<self.n:return [i]
        return self.leaves(path+'0')+self.leaves(path+'1')
    def normalize_signs(self,path):
        if self.at(path)<self.n:return
        for b in '01':self.normalize_signs(path+b)
        for _ in range(2):
            j=self.at(path+'0')
            if j>=self.n and self.g[j][2]==9:self.rewrite(path,'flip')
            self.rewrite(path,'swap')
    def orient(self,path):
        if self.at(path)<self.n:return
        for b in '01':self.orient(path+b)
        if min(self.leaves(path+'1'))<min(self.leaves(path+'0')):
            self.rewrite(path,'swap')
    def comb(self,path):
        if self.at(path)<self.n:return
        if self.op==6:self.normalize_signs(path)
        a=min(self.leaves(path))
        while self.at(path+'1')!=a:
            if a in self.leaves(path+'0'):
                self.rewrite(path,'swap')
                continue
            if a in self.leaves(path+'10'):self.rewrite(path+'1','swap')
            self.rewrite(path,'rotate')
        self.comb(path+'0')
    def post(self,path=''):
        if self.at(path)<self.n:return []
        return self.post(path+'0')+self.post(path+'1')+[path]
    def normalize(self):
        if self.op==8 or self.d>=3:self.comb('')
        elif self.d==2:
            for s in '01':self.comb(s)
        elif self.d==1:
            for s in '01':self.orient(s)
        # Adjacent incomparable gates can be transposed with one hole
        # immediately after the pair. Recompute addresses after every move.
        self.park(self.n-2)
        for position,path in enumerate(self.post()[:-1]):
            while self.at(path)>self.n+position:
                j=self.at(path);i=j-1
                assert i not in self.g[j][:2]
                h=self.park(j+1-self.n)[0]
                self.move(i,h);self.move(j,i);self.move(h,j)
                self.park(self.n-2)
        self.check()
        return tuple(self.g[self.n:])
    def signature(self):
        v=self.check()
        a,b,_=self.g[self.last]
        if self.op==8 or self.d>=3:return ()
        pair=(v[a],v[b])
        if self.d==2:return pair
        return pair+tuple(sorted(v[i] for i in self.live()))
def main():
    out=[]
    for n in range(2,5):
        for op in (6,8):
            for d in ([1,2,3] if op==6 else [1]):
                groups={};num=0;steps=0;maximum=0
                for tr in trees(n,op):
                    t=Trace(n,op,tr,d);s=t.signature()
                    result=t.normalize()
                    assert groups.setdefault(s,result)==result
                    num+=1;steps+=t.changes;maximum=max(maximum,t.changes)
                assert len(set(groups.values()))==len(groups)
                want=1
                if d==1 and op==6:want=2**(n-1)*math.prod(range(1,2*n-2,2))
                if d==2:want=2 if n==2 else 4*(2**n-2-n)
                assert want==len(groups)
                row=dict(k=n,root='XOR' if op==6 else 'AND',spares=d,
                         endpoints=num,normal_forms=want,edits=steps,longest=maximum)
                out.append(row);print(row)
    Path('paths.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
