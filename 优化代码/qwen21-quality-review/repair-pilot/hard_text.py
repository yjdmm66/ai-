import json
from PIL import Image, ImageDraw
from candidates import call,out
first=json.loads((out/'cases.json').read_text())
phrases=['ATLAS O0O0I1I1B8B8S5S5Z2Z2', 'PIXEL WMWMWWMMMWMWMMWWMW', 'FROST 11121112111211121112', 'VAULT PQPQQPPQPQPQQPPQPQ', 'SIGMA IIl1I1llI1l1Il1I1l', 'DELTA 8B88B8BB8B88B8BB8B', 'VISTA GX6GCQ9OD0I1L7Z2S5B8', 'CIDER 77TT777TT77TT777TT7', 'MORSE 8X4Q7B2Z6D9V5C3P8R', 'ORION QO0ODC6GQO0ODC6GQO', 'ATRIUM 2Z52ZS5S2Z52ZS5S2Z', 'MIRROR NMMNWNNNMMWNMMNWNN']
extra=[]
for i,word in enumerate(phrases,21):
    name=f'T{i:02}'
    prompt=(f"A front-facing flat catalog photograph of a wide pale gray label centered on a square white background. "
        f'The only black type on the label is the exact inscription "{word}". Use one centered horizontal line, '
        "clear sans serif type, all characters separated and sharply readable, plain uniform label and broad blank margins. "
        "No icons, border, decorations, or other text.")
    case=dict(id=name,kind='text',seed=62703+i*37,prompt=prompt,expected=word)
    case['initial']=call(case,case['seed'],out/f'{name}-first.png')
    extra.append(case)
    print(name,word,case['initial']['http_ms'],flush=True)
(out/'cases.json').write_text(json.dumps(first+extra,indent=2),encoding='utf-8')
tile=340; label=23
sheet=Image.new('RGB',(4*tile,3*(tile+label)),'white')
draw=ImageDraw.Draw(sheet)
for i,case in enumerate(extra):
    x=i%4*tile;y=i//4*(tile+label);name=case['id']
    draw.text((x+6,y+5),f"{name} expected {case['expected']}",fill='black')
    with Image.open(out/f'{name}-first.png') as im:
        sheet.paste(im.resize((tile,tile),Image.Resampling.LANCZOS),(x,y+label))
sheet.save(out/'hard-text.jpg',quality=94)
print('EXTRA_TEXT_READY',flush=True)
