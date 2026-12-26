"""Validate stored reports, or rebuild both certificates on Linux."""
import argparse,csv,json,subprocess,sys,tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
def data(n):
    return next(p for p in (HERE.parent/'data'/n,HERE.parent/n,HERE/n)if p.is_file())
def check():
    import itertools,math
    rows=list(csv.DictReader(data('census.csv').read_text().splitlines()))
    assert len(rows)==13
    for r in rows:
        if r['target']!='xor':continue
        k,g=int(r['k']),int(r['g'])
        d=g-k+1
        c=2**(k-2)*math.factorial(k)*math.factorial(k-1)
        size=[16*(k+j)**2 for j in range(g)]
        assert math.prod(size)==int(r['encodings'])
        assert c*sum(math.prod(u)for u in itertools.combinations(size[:-1],d))==int(r['padded'])
    paths=json.loads(data('paths.json').read_bytes())
    assert len(paths)==12
    for r in paths:
        if r['root']=='XOR' and r['k']==4:
            assert r['normal_forms']==[120,40,1][r['spares']-1]
    print('Finite report counts and independent padding formula passed.')
def build():
    with tempfile.TemporaryDirectory() as name:
        p=Path(name)
        def call(*a,**kwargs):subprocess.run(list(a),cwd=p,check=True,**kwargs)
        call('g++','-std=c++17','-O3',str(HERE/'census.cpp'),'-o',str(p/'census'))
        with (p/'census.csv').open('wb')as h:call(str(p/'census'),stdout=h)
        call(sys.executable,'-B',str(HERE/'paths.py'))
        for n in ('census.csv','paths.json'):assert (p/n).read_text()==data(n).read_text(),n
    print('Both complete output files reproduced.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Python assertions must be enabled')
    a=argparse.ArgumentParser();a.add_argument('--rebuild',action='store_true')
    check()
    if a.parse_args().rebuild:build()
