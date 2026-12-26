import json, hashlib, struct, math, copy
from pathlib import Path
from collections import Counter
from fractions import Fraction as F
from math import prod
p=Path('orbit-official-model-screen')
out=p/'orbit-engine-layer9-resume17'
def need(x,msg):
    if not x:raise ValueError(msg)
def pin(path,h):
    raw=path.read_bytes()
    need(hashlib.sha256(raw).hexdigest()==h.lower(),'hash mismatch '+str(path))
    return json.loads(raw)
def box(b):
    l,h=map(lambda a:tuple(map(F,a)),b)
    need(len(l)==len(h)==4 and all(a<b for a,b in zip(l,h)),'box')
    return l,h
def vol(b):return prod(b-a for a,b in zip(*b))
def key(r):return r['root'],r['path']
def forest(d,allowed):
    base=list(map(box,d['initial_boxes']))
    rs={key(r):r for r in d['records']}
    need(len(rs)==len(d['records']),'duplicate')
    todo=[(i,'',b) for i,b in enumerate(base)]
    c=Counter();v=Counter()
    while todo:
        i,k,b=todo.pop()
        r=rs.pop((i,k),None)
        need(r is not None and box(r['box'])==b,'geometry or missing record')
        kind=r['kind'];c[kind]+=1;m=r['mask'];a=r['axis']
        if kind=='safe':
            need(a is None and isinstance(m,list) and len(m)==20 and all(type(x)==int and x in allowed for x in m),'SAFE mask')
            v[kind]+=vol(b)
        elif kind=='pending':
            need(a is None and m is None,'pending mask');v[kind]+=vol(b)
        elif kind=='split':
            need(type(a)==int and 0<=a<4 and isinstance(m,list) and len(m)==20 and m.count(0)==1,'split')
            j=m.index(0);need(all(x is None for x in m[:j]) and all(type(x)==int and x in allowed for x in m[j+1:]),'reverse mask')
            l,h=b;mid=(l[a]+h[a])/2;lo=list(l);hi=list(h);lo[a]=hi[a]=mid
            todo.extend([(i,k+'0',(l,tuple(hi))),(i,k+'1',(tuple(lo),h))])
        else:raise ValueError('kind')
    total=sum(map(vol,base))
    need(not rs and v['safe']+v['pending']==total,'volume or orphan')
    need(c['safe']+c['pending']==len(base)+c['split'],'leaf count')
    return c,{k:str(v[k]/total) for k in ('safe','pending')}
def interval(a):
    need(isinstance(a,list) and len(a)==2,'interval')
    xs=[]
    for s in a:
        need(isinstance(s,str) and len(s)==16,'hex')
        x=struct.unpack('>d',bytes.fromhex(s))[0]
        need(math.isfinite(x) and struct.pack('>d',x).hex()==s,'noncanonical interval')
        xs.append(x)
    need(xs[0]<=xs[1],'reversed interval')
def state(s):
    need(len(s['box'])==len(s['affine'])==4,'dimension')
    for a in s['box']:interval(a)
    for a in s['affine']:
        interval(a['center']);interval(a['residual']);need(len(a['generators'])==24,'generators')
        for g in a['generators']:interval(g)

prev=pin(p/'orbit-engine-layer8-resume14/layer-8s.json','D89CD52F0683D4BFB3894BCFC0FB50A9BC994D3ED84E2A6312DECEB29EEF6BFE')
d=pin(out/'layer-9s.json','B2FA273FDBBD5ADB3828A3C4FE5AAA3DA8252456FE05F92F6522BEA4A82C9709')
ix=pin(p/'orbit-engine-layer9-final-preparation/cache-index.json','6EA15352F50CCBC34491FC1ED2B252322DBFB02F9D5EE8E6B35D90D759A6D955')
pilot=pin(p/'orbit-engine-layer9-zero-replay-pilot/pilot-results.json','9562526008B051C948B0665D738CD80367E15F2A3B0964A5644A8789A0EBB987')
need(pilot['summary']['production_authorized'] is True and pilot['summary']['checkpoint_sha256']==d['summary']['checkpoint_sha256'],'pilot')
pc,pv=forest(prev,{1,2,3});need(dict(pc)=={'safe':18024,'split':4813} and pv=={'safe':'1','pending':'0'},'prior forest')
safe={key(r):r for r in prev['records'] if r['kind']=='safe'}
keys=[key(r) for r in d['prior_keys']]
need(len(keys)==len(set(keys))==18024 and set(keys)==set(safe)=={key(r) for r in ix['rows']},'prior keys')
need(all(b==safe[k]['box'] for b,k in zip(d['initial_boxes'],keys)),'prior geometry')
c,v=forest(d,{1,2,3});need(dict(c)=={'safe':22832,'split':4808} and v=={'safe':'1','pending':'0'},'counts')
rows={key(r):r for r in d['records'] if r['kind']!='pending'}
old=pin(p/'orbit-engine-layer9-resume16/layer-9s.json','E7FC0C6822B966D074F32E5EEDBE0F5FA170350E9E8D74D2770DA51EFA1D3D4D')
fixed={key(r):r for r in old['records'] if r['kind']!='pending'}
need(len(fixed)==27616,'prior record count')
for k,r in fixed.items():
    need({a:b for a,b in r.items() if a!='score'}=={a:b for a,b in rows[k].items() if a!='score'},'prior record changed')
    x,y=r['score'],rows[k]['score']
    need((x is None and y is None) or (isinstance(x,list) and isinstance(y,list) and len(x)==len(y)==4 and all(math.isfinite(u) and math.isfinite(v) and abs(u-v)<=max(math.ulp(u),math.ulp(v)) for u,v in zip(x,y))),'prior score drift')
seen=set();t8=0;source=Counter();first=None;first_manifest=None
def check_header(w,m):
    need(w['schema']=='orbit-state-bits-v4' and w['layer']==9 and w['model_sha256']==d['summary']['model_sha256'] and w['prior_sha256']==d['summary']['checkpoint_sha256'],'provenance')
    need(len(w['rows'])==m['rows'],'wave count')
def check_row(r,f):
    need(r['box']==f['box'] and r['mask']==f['mask'],'cache row geometry/mask')
    need(r['source']==('zero_replay' if not r['path'] else 'full_recurrent_replay'),'route')
    need(r['mode']=='recurrent','transition mode')
    if f['kind']=='safe':state(r['t9'])
    else:need(r['t9'] is None,'unknown endpoint')
for m in d['summary']['cache_manifest']:
    w=pin(out/m['file'],m['sha256']);check_header(w,m)
    if first is None:first=w;first_manifest=m
    for r in w['rows']:
        k=key(r);need(k not in seen and k in rows,'cache key');seen.add(k)
        f=rows[k];check_row(r,f);source[r['source']]+=1;t8+=int(f['kind']=='safe')
need(seen==set(rows) and t8==22832 and source=={'zero_replay':18024,'full_recurrent_replay':9616},'coverage')
def rejects(fn):
    try:fn()
    except (ValueError,KeyError,AssertionError):return True
    raise ValueError('negative accepted')
bad=copy.deepcopy(first);bad['model_sha256']='0'*64;wrong_model=rejects(lambda:check_header(bad,first_manifest))
bad=copy.deepcopy(first);bad['rows'].pop();missing_row=rejects(lambda:check_header(bad,first_manifest))
bad=copy.deepcopy(first['rows'][0]);bad['box'][0][0]='0';changed_box=rejects(lambda:check_row(bad,rows[key(bad)]))
bad=copy.deepcopy(first['rows'][0]);bad['mode']='ordinary';wrong_mode=rejects(lambda:check_row(bad,rows[key(bad)]))
bad=copy.deepcopy(first);bad['layer']=8;wrong_layer=rejects(lambda:check_header(bad,first_manifest))
bad=copy.deepcopy(first['rows'][0]);bad['source']='full_recurrent_replay';wrong_source=rejects(lambda:check_row(bad,rows[key(bad)]))
result={'decision':'STRUCTURAL_AND_CACHE_FORMAT_PASS','counts':dict(c),'volumes':v,'prior_safe_leaves':len(keys),'preserved_records':len(fixed),'cache_t9_count':t8,'cache_files':len(d['summary']['cache_manifest']),'sources':dict(source),'negative_tests':{'wrong_model':wrong_model,'missing_row':missing_row,'changed_box':changed_box,'wrong_mode':wrong_mode,'wrong_layer':wrong_layer,'wrong_source':wrong_source},'limitations':'No independent numerical recomputation. NOCA runtime not used.'}
f=out/'structural-audit.json';need(not f.exists(),'existing output');f.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))
