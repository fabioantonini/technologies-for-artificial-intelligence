#!/usr/bin/env python3
"""Development-only Chromium smoke and optional reproducible card previews.

Default: navigate file:// and click links (requires a normal browser policy).
--mode injected: sandbox-only rendering, NOT proof of file navigation.
Set TAI_CHROMIUM_PATH to use a system browser instead of Playwright's own.
"""
from pathlib import Path
import argparse
import base64
import os
import re
import sys
try:
    from playwright.sync_api import sync_playwright
except ImportError:
    sys.exit('Install optional development tools: pip install playwright; python -m playwright install chromium')
ROOT=Path(__file__).resolve().parents[1]
CSS=(ROOT/'assets/theme.css').read_text(encoding='utf-8')
PAGES=[('home','index.html'),('polynomial','03_regression/polynomial/index.html'),('gradient','03_regression/gradient/index.html'),('regularisation','03_regression/regularisation/index.html')]


def content(relative):
    p=ROOT/relative
    html=p.read_text(encoding='utf-8')
    html=re.sub(r'<link rel="stylesheet" href="[^\"]*theme\.css">','<style>'+CSS+'</style>',html)
    if relative=='index.html':
        for name in ('polynomial','gradient','regularisation'):
            img=(ROOT/'assets/previews'/f'{name}.png').read_bytes()
            uri='data:image/png;base64,'+base64.b64encode(img).decode('ascii')
            html=html.replace(f'assets/previews/{name}.png',uri)
    return html


def load(page,relative,mode):
    if mode=='file':
        page.goto((ROOT/relative).resolve().as_uri(),wait_until='load')
    else:
        page.set_content(content(relative),wait_until='load')


def check_charts(page):
    # Compare logical CSS pixels, not backing-store pixels. Test non-blank drawing.
    result=page.evaluate('''() => [...document.querySelectorAll('canvas')].filter(c=>c.getBoundingClientRect().width>0).map(c=>{
      const ctx=c.getContext('2d'), r=c.getBoundingClientRect(), dpr=devicePixelRatio, data=ctx.getImageData(0,0,c.width,c.height).data;
      let ink=0; for(let i=3;i<data.length;i+=4) if(data[i]) ink++;
      return {id:c.id, ink, widthError:Math.abs(c.width-r.width*dpr), labelPx:Number(c.dataset.labelFontPx), transform:ctx.getTransform().a, expected:c.width/Number(c.dataset.logicalWidth)};
    })''')
    for c in result:
        assert c['ink']>50 and c['widthError']<=3 and c['labelPx']>=11 and abs(c['transform']-c['expected'])<1e-6, c
    return len(result)


def check_circular_contours(page):
    # Measure the contour vertices in screen coordinates after both axis transforms.
    diameters = page.evaluate("""() => {
        const original = window.line;
        const result = [];
        window.line = (graph, points, ...style) => {
            if (graph.ctx.canvas.id === 'land' && points.length === 241) {
                const xs = points.map(([w]) => graph.px(w));
                const ys = points.map(([, b]) => graph.py(b));
                result.push([Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)]);
            }
            return original(graph, points, ...style);
        };
        try { draw(); } finally { window.line = original; }
        return result;
    }""")
    assert diameters
    for horizontal, vertical in diameters:
        assert horizontal > 0 and abs(horizontal - vertical) < 0.1, (horizontal, vertical)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=('file','injected'),default='file');parser.add_argument('--previews',action='store_true');args=parser.parse_args()
    options=dict(headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
    if os.environ.get('TAI_CHROMIUM_PATH'):options['executable_path']=os.environ['TAI_CHROMIUM_PATH']
    with sync_playwright() as pw:
        browser=pw.chromium.launch(**options)
        try:
            for width in (390,1280):
                for name,relative in PAGES:
                    page=browser.new_page(viewport={'width':width,'height':844},device_scale_factor=2,offline=True)
                    errors=[]
                    page.on('pageerror',lambda error:errors.append(str(error)))
                    page.on('console',lambda msg:errors.append(msg.text) if msg.type=='error' else None)
                    load(page,relative,args.mode)
                    assert page.locator('h1').count()==1,(name,'h1')
                    assert page.evaluate('document.documentElement.scrollWidth')<=width,(name,width,'horizontal overflow')
                    assert page.evaluate('getComputedStyle(document.querySelector(".lab-site-header")).backgroundColor')=='rgb(25, 60, 72)',(name,'CSS')
                    if name=='home':
                        assert page.locator('.lab-feature-card a').count()==3
                        assert page.locator('.lesson-card').count()==10
                        previews=page.locator('.lab-feature-card img')
                        for preview in previews.all():
                            preview.scroll_into_view_if_needed()
                            preview.evaluate('img => img.decode()')
                            assert preview.evaluate('img => img.naturalWidth > 0')
                        if args.mode=='file':
                            for target,rel in PAGES[1:]:
                                page.locator(f'.lab-feature-card a[href="{rel}"]').click()
                                assert page.url.endswith(rel),page.url
                                assert page.locator('h1').count()==1
                                page.get_by_role('link',name='All lessons').click()
                                assert page.url.endswith('/Labs/index.html'),page.url
                    elif name=='polynomial':
                        assert page.locator('#degree').input_value()=='2'
                        assert abs(float(page.locator('#test').inner_text().replace(',',''))-17.4)<.06
                        page.locator('[data-d="12"][data-p="-9"]:not([data-n])').click()
                        assert 'billion' in page.locator('#largestCoeff').inner_text()
                        assert '3.1 billion to 365' in page.locator('#headline').inner_text()
                        page.locator('[data-d="12"][data-p="-2"]').click()
                        assert abs(float(page.locator('#largestCoeff').inner_text().replace(',',''))-364.7)<.05
                        assert 'm = 21' in page.locator('#derivedLambda').inner_text()
                        page.locator('[data-n="120"]').click()
                        assert 'λ = 0: ordinary least squares' in page.locator('#derivedLambda').inner_text()
                        assert page.locator('#status code').inner_text()=='n = 120'
                        assert '84 training (m), 36 test' in page.locator('#status').inner_text()
                        assert abs(float(page.locator('#test').inner_text())-22.1)<.06
                        page.get_by_text('Guided experiment: the lesson’s one number',exact=True).click()
                        page.locator('input[name="guess"][value="big"]').check()
                        page.locator('#checkGuess').click()
                        assert page.locator('#guessFeedback').inner_text().startswith('Correct.')
                        page.locator('#checkRidge').click()
                        assert abs(float(page.locator('#largestCoeff').inner_text())-364.7)<.05
                        page.locator('#reset').click()
                        assert page.locator('#degree').input_value()=='2'
                        assert check_charts(page)==2
                    elif name=='gradient':
                        page.locator('#hundred').click()
                        assert page.locator('#iter').inner_text()=='100'
                        page.locator('#notebook').click()
                        page.locator('#target4000').click()
                        assert page.locator('#iter').inner_text()=='4000'
                        assert abs(float(page.locator('#cost').inner_text().replace(',',''))-768409572)<100000
                        page.locator('#scaled').click()
                        assert page.locator('#mode').input_value()=='scaled'
                        check_circular_contours(page)
                        page.locator('#zoom').click()
                        check_circular_contours(page)
                        page.locator('#lr').fill('2')
                        assert 'oscillates without shrinking' in page.locator('#status').inner_text()
                        page.locator('#lr').fill('2.1')
                        assert 'unstable direction grows' in page.locator('#status').inner_text()
                        assert check_charts(page)==3
                    elif name=='regularisation':
                        assert check_charts(page)==1
                        page.locator('[data-tab="paths"]').click()
                        assert page.locator('#paths').is_visible()
                        assert page.locator('#pReset').inner_text()=='Example point on the path'
                        assert 'degree-12 temperature fit' in page.locator('#pPresetNote').inner_text()
                        assert check_charts(page)==2
                        page.locator('#pMethod').select_option('Lasso')
                        assert page.locator('#pReset').inner_text()=='Notebook preset'
                        for a,count in [(1000,6),(10000,5),(20000,3),(40000,1)]:
                            page.get_by_role('button',name=f'Lasso(alpha={a})',exact=True).click()
                            assert page.locator('#pnz').inner_text()==f'{count}/6'
                            assert '€' in page.locator('#pDerived').inner_text()
                        page.locator('[data-tab="col"]').click()
                        assert page.locator('#col').is_visible()
                        page.locator('#cReset').click()
                        assert page.locator('#cLv').inner_text()=='10'
                        assert '39,279' in page.locator('#cTable').inner_text()
                        page.locator('#cZero').click()
                        assert page.locator('#rawUnits').input_value()=='raw'
                        assert '9,261' in page.locator('#cTable').inner_text()
                        assert '€/m²' in page.locator('#cHeadArea').inner_text()
                        assert check_charts(page)==2
                        page.locator('[data-tab="geometry"]').click()
                        assert page.locator('#geometry').is_visible()
                    assert page.evaluate('document.documentElement.scrollWidth')<=width,(name,width,'post-interaction horizontal overflow')
                    assert not errors,(name,width,errors)
                    print(f'PASS: {name}, {width}px, DPR 2, offline context; no browser exceptions')
                    page.close()
            if args.previews:
                for name,relative in PAGES[1:]:
                    page=browser.new_page(viewport={'width':1024,'height':760},device_scale_factor=1,offline=True)
                    load(page,relative,args.mode)
                    # Snapshot the current first chart; no externally sourced figures.
                    page.locator('canvas:visible').first.screenshot(path=str(ROOT/'assets/previews'/f'{name}.png'))
                    page.close()
        finally:browser.close()
    print(f'PASS: 8 Chromium DOM/UI configurations ({args.mode}); DPR=2; no external runtime network')

if __name__=='__main__':main()
