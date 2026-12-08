import json
from PIL import Image, ImageDraw
from candidates import call,out
first=json.loads((out/'cases.json').read_text())
phrases=[
 'RAVEL 7K2Q9X5B4MD8',
 'VECTOR VX48XZ76RQ93',
 'EMBER O0I1L5S8B2Z9',
 'NOVA 4RTK7QX9W3V2',
 'RIVET J8K7P6W5R4Q3',
 'DELTA MQ2G9Z4X7P8Y',
 'QUARTZ C4P7Q3B9H2X8',
 'ORBIT 22887766RRTT',
 'TUNDRA PWPWWPPWPWPW',
 'MIRAGE X4Z7T2K8M5V9',
 'ECHO 1I0O8B5S2Z6G',
 'PRISM R7S4B9Q3L6X5',
]
extra=[]
for i,word in enumerate(phrases,9):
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
sheet.save(out/'extra-text.jpg',quality=94)
print('EXTRA_TEXT_READY',flush=True)
