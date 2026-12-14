import os as _os
_W=_os.environ.get('MR_WORK',_os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')))
import asyncio, sys, os, json, base64
from playwright.async_api import async_playwright
NM=_W+'/webtest/node_modules/'; WEB=os.environ.get('WEB',_W+'/bake/')
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(executable_path=os.environ.get('CHROME','/usr/bin/google-chrome'),args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--ignore-gpu-blocklist'])
        pg=await b.new_page(viewport={'width':800,'height':600})
        logs=[]; pg.on('console',lambda m: logs.append(m.type+': '+m.text)); pg.on('pageerror',lambda e: logs.append('PAGEERROR: '+str(e)))
        async def route(r):
            u=r.request.url
            if 'three@0.170.0/' in u: f=NM+'three/'+u.split('three@0.170.0/')[1]
            elif 'camera-controls@2.9.0/' in u: f=NM+'camera-controls/'+u.split('camera-controls@2.9.0/')[1]
            elif u.startswith('http://local/'):
                f=WEB+u[len('http://local/'):].split('#')[0].split('?')[0] or WEB+'index.html'
            else: return await r.abort()
            ct='text/html' if f.endswith('.html') else ('image/jpeg' if f.endswith('.jpg') else 'application/javascript')
            await r.fulfill(path=f, content_type=ct)
        await pg.route('**/*',route)
        await pg.add_init_script('window.__BAKE=true;')
        await pg.goto('http://local/index.html')
        await pg.wait_for_function('window.__ready===true',timeout=170000)
        info=json.load(open(_W+'/bake/uvinfo.json'))
        res=await pg.evaluate('(i)=>window.__bakeAll(i)',info)
        os.makedirs('raw',exist_ok=True)
        for k,v in res.items():
            for pss,d in v.items(): open(f'raw/{k}_{pss}.png','wb').write(base64.b64decode(d.split(',')[1]))
        print('baked',len(res)); print('\n'.join([l for l in logs if 'rror' in l][:5]))
        await b.close()
asyncio.run(main())
