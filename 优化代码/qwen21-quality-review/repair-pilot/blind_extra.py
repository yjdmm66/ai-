import json,sys
from pathlib import Path
from zipfile import ZipFile
from PIL import Image, ImageDraw, ImageFont
out=Path(__file__).resolve().parent
rubric=json.loads((out/'blind-rubric.json').read_text())
text_codes=[c for c,r in rubric.items() if r['kind']=='text']
font=ImageFont.truetype('/usr/share/fonts/dejavu/DejaVuSans.ttf',17)
for page in range((len(text_codes)+7)//8):
    group=text_codes[page*8:page*8+8]
    sheet=Image.new('RGB',(920,len(group)*184),'white')
    draw=ImageDraw.Draw(sheet)
    for i,c in enumerate(group):
        y=i*184
        draw.text((10,y+5),f"{c} expected: {rubric[c]['expected']}",font=font,fill='black')
        with Image.open(out/'blind'/f'{c}.png') as image:
            crop=image.crop((80,426,944,576))
            sheet.paste(crop,(26,y+30))
    sheet.save(out/f'text-blind-{page+1}.jpg',quality=94)
with ZipFile(out/'blind-review.zip','w') as zip:
    for item in sorted(out.glob('*blind-*.jpg'))+[out/'blind-rubric.json']:
        zip.write(item,item.name)
print('BLIND_PACK_READY',flush=True)
