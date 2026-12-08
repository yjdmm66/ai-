import base64, hashlib, io, json, time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from PIL import Image
root=Path(__file__).resolve().parent
token=(root/'demo-token').read_text().strip()
host='http://127.0.0.1:18093'
def get(path):
    with urlopen(host+path,timeout=8) as r:return r.read()
def generate(example,mode='auto',seed=None,auth=True):
    payload={'prompt':example['prompt'],'seed':example['seed'] if seed is None else seed,'mode':mode}
    req=Request(host+'/v1/images/generations',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json',**({'Authorization':'Bearer '+token} if auth else {})})
    with urlopen(req,timeout=95) as r:return json.load(r)
def check(name,example,route,mode='auto',seed=None,save=True):
    r=generate(example,mode,seed); meta=r['meta']; assert meta['route']==route,meta
    raw=base64.b64decode(r['data'][0]['b64_json'],validate=True)
    with Image.open(io.BytesIO(raw)) as im:
        assert im.format=='PNG' and im.size==(1024,1024)
        im.load()
    if save:(root/(name+'.png')).write_bytes(raw)
    row={'name':name,'route':route,'sha256':hashlib.sha256(raw).hexdigest(),'timing_ms':meta['timing_ms']}
    print(name,route,meta['timing_ms'],flush=True)
    return row
assert b"<title>" in get("/")
health=json.loads(get('/healthz')); assert health['status']=='ready' and health['devices']==[4,5,6,7]
examples=json.loads(get('/v1/examples'))
try: generate(examples[0],auth=False)
except HTTPError as e: assert e.code==401
else: raise AssertionError('Missing authorization')
rows=[]
for ex in examples:
    if ex['type'] in ('menu','quadrants'):
        name=ex['type']; a=check(name,ex,name); b=check(name+'-different-seed',ex,name,seed=9876,save=False)
        assert a['sha256']==b['sha256']; rows.append(a)
check('warmup',examples[0],'dmd2_layout',save=False)
for index,ex in enumerate(examples[:3]):
    rows.append(check('layout-'+str(index),ex,'dmd2_layout'))
    rows.append(check('baseline-'+str(index),ex,'dmd2',mode='model'))
rows.append(check("generic",{"prompt":"A small matte blue ceramic teapot on a wooden table.","seed":42},"dmd2"))
(root/'verification.json').write_text(json.dumps({'health':health,'rows':rows,'structured_seed_invariant':True},ensure_ascii=False,indent=2))
print('VERIFICATION_COMPLETE',flush=True)
