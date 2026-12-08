import hashlib, io, json, random, shutil, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from candidates import call

out=Path(__file__).resolve().parent
spec=json.loads((out/'selected.json').read_text())
cases={c['id']:c for c in json.loads((out/'cases.json').read_text())}
variants=out/'variants'
blind=out/'blind'
variants.mkdir(exist_ok=True)
blind.mkdir(exist_ok=True)
font_file='/usr/share/fonts/dejavu/DejaVuSans.ttf'

def paint_background(image,box):
    x0,y0,x1,y1=box
    px=np.asarray(image,dtype=np.float32)
    if not (10 <= x0 < x1 <= 1014 and 10 <= y0 < y1 <= 1014):
        raise ValueError(box)
    region=px[y0:y1,x0:x1]
    height,width=region.shape[:2]
    top=np.median(px[y0-8:y0-2,x0:x1],axis=0)
    bottom=np.median(px[y1+2:y1+8,x0:x1],axis=0)
    left=np.median(px[y0:y1,x0-8:x0-2],axis=1)
    right=np.median(px[y0:y1,x1+2:x1+8],axis=1)
    # Interpolate the measured background from the perimeter and feather the edge.
    ys=np.linspace(0,1,height)[:,None,None]
    xs=np.linspace(0,1,width)[None,:,None]
    fill=.62*((1-ys)*top+ys*bottom)+.38*((1-xs)*left[:,None]+xs*right[:,None])
    yy,xx=np.indices((height,width))
    edge=np.minimum.reduce([yy,xx,height-1-yy,width-1-xx])
    alpha=np.clip(edge/13,0,1)[...,None]
    arr=np.round(region*(1-alpha)+fill*alpha).clip(0,255).astype('uint8')
    image.paste(Image.fromarray(arr),(x0,y0))

def patch(case,selection,source,target):
    t=time.perf_counter()
    with Image.open(source) as opened: image=opened.convert('RGB')
    original=np.array(image)
    modified=np.zeros(original.shape[:2],bool)
    for box in selection['boxes']:
        x0,y0,x1,y1=box
        modified[y0:y1,x0:x1]=True
        paint_background(image,box)
    if case['kind']=='text':
        x0,y0,x1,y1=selection['boxes'][0]
        font_size=int((y1-y0)*.52)
        word=case['expected']
        font=ImageFont.truetype(font_file,font_size)
        while font.getlength(word)>(x1-x0)*.84:
            font_size-=1
            font=ImageFont.truetype(font_file,font_size)
        layer=Image.new('RGB',(x1-x0,y1-y0))
        layer.paste(image.crop((x0,y0,x1,y1)))
        draw=ImageDraw.Draw(layer)
        draw.text(((x1-x0)/2,(y1-y0)/2),word,font=font,fill=(27,26,24),anchor='mm')
        image.paste(layer,(x0,y0))
    assert np.array_equal(np.array(image)[~modified],original[~modified])
    mem=io.BytesIO()
    image.save(mem,format='PNG',compress_level=3)
    data=mem.getvalue()
    base64_digest(data)
    elapsed=(time.perf_counter()-t)*1000
    target.write_bytes(data)
    return {'elapsed_ms':round(elapsed,2),'affected_pixels':int(modified.sum()),
            'unchanged_outside_patch':True}

def base64_digest(data):
    # Hash the encoded response to detect accidental file substitution.
    return hashlib.sha256(data).hexdigest()

if __name__=="__main__":
    records={}
    for name in spec['errors']+spec['controls']:
        case=cases[name]
        first=out/f'{name}-first.png'
        path=variants/f'{name}-keep.png'
        t=time.perf_counter()
        data=first.read_bytes()
        keep_ms=round((time.perf_counter()-t)*1000,3)
        path.write_bytes(data)
        actions={'keep':{'elapsed_ms':keep_ms,'sha256':base64_digest(data)}}
        if name in spec['errors']:
            actions['patch']=patch(case,spec['regions'][name],first,variants/f'{name}-patch.png')
            actions['retry']=call(case,case['seed']+100003,variants/f'{name}-retry.png')
        records[name]={'case':case,'actions':actions}
        print(name,list(actions),flush=True)

    entries=[(name,action) for name,row in records.items() for action in row['actions']]
    rng=random.Random(488091)
    rng.shuffle(entries)
    key={}
    rubric={}
    for i,(name,action) in enumerate(entries,1):
        code=f'R{i:02}'
        key[code]=dict(case=name,action=action)
        c=cases[name]
        rubric[code]={'expected':c['expected'],'kind':c['kind'],'original_prompt':c['prompt']}
        shutil.copy2(variants/f'{name}-{action}.png',blind/f'{code}.png')
    for page in range((len(entries)+11)//12):
        group=list(rubric)[page*12:page*12+12]
        tile=280; label=24
        sheet=Image.new('RGB',(4*tile,((len(group)+3)//4)*(tile+label)),'white')
        draw=ImageDraw.Draw(sheet)
        for i,code in enumerate(group):
            expected=rubric[code]['expected']
            x,y=i%4*tile,i//4*(tile+label)
            draw.text((x+6,y+4),f'{code} expected {expected}',fill='black')
            with Image.open(blind/f'{code}.png') as im:
                sheet.paste(im.resize((tile,tile),Image.Resampling.LANCZOS),(x,y+label))
        sheet.save(out/f'blind-{page+1}.jpg',quality=93)
    for filename,data in [('action-records.json',records),('blind-rubric.json',rubric),('blind-key.json',key)]:
        (out/filename).write_text(json.dumps(data,indent=2),encoding='utf-8')
    print('ACTIONS_BLINDED',flush=True)
