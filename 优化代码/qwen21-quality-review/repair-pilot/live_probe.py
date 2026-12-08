import base64, hashlib, io, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
from PIL import Image, ImageChops
from actions import cases, patch, spec, out

token=json.loads((out.parent/'api-key.json').read_text())['local-client']
clean=spec['controls']
target=spec['errors'][0]
index=2
names=[clean[i%len(clean)] for i in range(10)]
names[index]=target

def generate(name,seed):
    request=Request('http://127.0.0.1:18191/v1/images/generations',
        data=json.dumps({'size':'1024x1024','prompt':cases[name]['prompt'],'seed':seed}).encode(),
        headers={'Content-Type':'application/json','Authorization':f'Bearer {token}'})
    with urlopen(request,timeout=50) as r: packet=json.load(r)
    arrived=time.monotonic()
    return base64.b64decode(packet['data'][0]['b64_json'],validate=True),arrived

def pixels_match(image,path):
    if hashlib.sha256(image).digest()==hashlib.sha256(path.read_bytes()).digest():
        return True
    with Image.open(io.BytesIO(image)) as left, Image.open(path) as right:
        return ImageChops.difference(left.convert('RGB'),right.convert('RGB')).getbbox() is None

def run(mode,rank):
    start=time.monotonic()+.18
    def request(i,name):
        planned=start+i*.95
        time.sleep(max(0,planned-time.monotonic()))
        seed=cases[name]['seed']
        content,done=generate(name,seed)
        first_latency=done-planned
        expected=out/f'{name}-first.png'
        same=pixels_match(content,expected)
        if i==index and mode!='keep':
            if mode=='retry':
                content,done=generate(name,seed+100003)
            else:
                source=out/f'probe-{rank}-before.png'
                source.write_bytes(content)
                patched=out/f'probe-{rank}-after.png'
                patch(cases[name],spec['regions'][name],source,patched)
                done=time.monotonic()
                content=patched.read_bytes()
            same=pixels_match(content,out/'variants'/f'{name}-{mode}.png')
        return {'index':i,'case':name,'scheduled_s':i*.95,'first_s':round(first_latency,4),
                'elapsed_s':round(done-planned,4),'pixels_match_scored_variant':same}
    with ThreadPoolExecutor(max_workers=len(names)) as thread:
        results=list(thread.map(lambda item:request(*item),enumerate(names)))
    print('LIVE_PAIR',mode,[r['elapsed_s'] for r in results],flush=True)
    return {'mode':mode,'requests':results}

records=[]
for rank,mode in enumerate(('keep','patch','retry','keep')):
    records.append(run(mode,rank))
(out/'live-probe.json').write_text(json.dumps({'target_index':index,'target_case':target,
    'deadline_s':4,'interval_s':.95,'rounds':records},indent=2),encoding='utf-8')
print('LIVE_PROBE_COMPLETE',flush=True)
