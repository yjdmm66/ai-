import base64,io,json,sys,time
from pathlib import Path
from urllib.request import Request,urlopen
from PIL import Image
import numpy as np

root=Path(__file__).resolve().parent
token=(root/'demo-token').read_text().strip()
url='http://192.168.0.95:18840'
prompts=[
    'A product photograph of a green tea box on a pale wooden table, soft daylight, no purple objects.',
    'A white ceramic cup next to three red apples on a neutral gray table, soft window light.',
    'A golden retriever lying on a green lawn in sunshine, natural colors.',
]
for i,prompt in enumerate(prompts):
    start=time.monotonic()
    request=Request(url+'/v1/images/generations',json.dumps(dict(prompt=prompt,mode='model',seed=3167+i)).encode(),{'Authorization':'Bearer '+token,'Content-Type':'application/json'})
    with urlopen(request,timeout=100) as response:
        result=json.load(response)
    raw=base64.b64decode(result['data'][0]['b64_json'],validate=True)
    im=Image.open(io.BytesIO(raw)).convert('RGB')
    assert im.size==(1024,1024)
    (root/f'smoke-{i}.png').write_bytes(raw)
    r,g,b=np.asarray(im,dtype=np.int16).transpose(2,0,1)
    mask=(r>110)&(b>140)&(g<85)&(b-g>75)&(r-g>55)
    print(i,round(time.monotonic()-start,3),result['meta']['timing_ms'],round(float(mask.mean()),4),[round(float(band.mean()),4) for band in np.array_split(mask,4)],flush=True)
