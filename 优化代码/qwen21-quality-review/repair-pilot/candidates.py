import base64, io, json, os, re, sys, time
from pathlib import Path
from urllib.request import Request, urlopen
from PIL import Image, ImageDraw

out=Path(__file__).resolve().parent
token=json.loads((out.parent/'api-key.json').read_text())['local-client']
cases=[]
texts=['MINT 47Q','NORD 8K2','RIVET 39X','LOOM 64V','EMBER 57Z','PEBBLE 9W3','BRISK 72F','CIRRUS 3T7']
for i,word in enumerate(texts):
    prompt=(f'A straight-on commercial photograph of a single pale ivory product label, centered on a clean matte ivory card. '
        f'The sole inscription is exactly "{word}". Set it in one large centered line of black sans serif print, '
        'readable at a glance, with wide blank margins and no decorations or additional characters. Soft, even studio lighting.')
    cases.append(dict(id=f'T{i+1:02}',kind='text',seed=30241+i*19,prompt=prompt,expected=word))
items=['red round candy tablets','yellow flat round tokens','blue round glass counters','green round game tokens',
       'orange round buttons without holes','purple round stones','pink round candy tablets','blue flat round disks',
       'red flat round counters','green round candy tablets']
for i,item in enumerate(items):
    count=(3,4,5,3,4)[i%5]
    prompt=(f'An overhead product catalog photo of exactly {count} separate {item} on a plain, bright white seamless surface. '
        'The pieces are fully visible, have clear white gaps between them, and are spread across the center of the frame. '
        'Only these pieces are present, with soft small shadows and no text or border.')
    cases.append(dict(id=f'C{i+1:02}',kind='count',seed=48203+i*23,prompt=prompt,expected=count,object=item))

def call(case, seed, target=None):
    payload={'prompt':case['prompt'],'seed':seed,'size':'1024x1024'}
    req=Request('http://127.0.0.1:18191/v1/images/generations',
        data=json.dumps(payload).encode(),headers={'Content-Type':'application/json','Authorization':f'Bearer {token}'})
    log=out/'model.log'
    offset=log.stat().st_size
    t=time.perf_counter()
    with urlopen(req,timeout=150) as r:
        data=json.load(r); server=r.headers.get('Server-Timing','')
    elapsed=(time.perf_counter()-t)*1000
    png=base64.b64decode(data['data'][0]['b64_json'],validate=True)
    with Image.open(io.BytesIO(png)) as im: assert im.size==(1024,1024)
    if target is not None: target.write_bytes(png)
    with log.open('rb') as stream:
        stream.seek(offset)
        lines=stream.read().decode(errors='replace')
    stages={key:float(value)*1000 for key,value in re.findall(r'NPU (DiT resident schedule|encoder|decoder) ([0-9.]+)s',lines)}
    return {'http_ms':round(elapsed,2),'server_timing':server,'device_stage_ms':stages,'seed':seed}

if __name__=='__main__':
    for case in cases:
        name=case['id']; case['initial']=call(case,case['seed'],out/f'{name}-first.png')
        print(name,case['expected'],case['initial']['http_ms'],flush=True)
    (out/'cases.json').write_text(json.dumps(cases,indent=2),encoding='utf-8')
    tile=220; hdr=20
    page=Image.new('RGB',(tile*5,(tile+hdr)*4),'white')
    draw=ImageDraw.Draw(page)
    for i,c in enumerate(cases):
        x=i%5*tile; y=i//5*(tile+hdr); name=c['id']
        draw.text((x+5,y+3),f"{name} expected {c['expected']}",fill='black')
        with Image.open(out/f'{name}-first.png') as im:
            page.paste(im.resize((tile,tile),Image.Resampling.LANCZOS),(x,y+hdr))
    page.save(out/'candidates.jpg',quality=90)
    print('CANDIDATES_READY',flush=True)
