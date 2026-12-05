#!/usr/bin/env python3
"""Dependency-free static checks for local links, inline runtime and site structure."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import unquote
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
SITES=[ROOT/'index.html', *sorted((ROOT/'03_regression').glob('*/index.html'))]

class Links(HTMLParser):
    def __init__(self):
        super().__init__();self.local=[];self.remote_runtime=[];self.external=[];self.script="";self.tags=[]
    def handle_starttag(self,tag,attrs):
        d=dict(attrs);self.tags.append(tag)
        for attribute in ('href','src'):
            if attribute not in d:continue
            s=d[attribute]
            if s.startswith(('https://','http://')):
                (self.remote_runtime if tag in ('script','link','img','iframe') else self.external).append(s)
            elif not s.startswith(('#','data:','mailto:','javascript:')):
                self.local.append(s)

fail=[]
for html in SITES:
    page=html.read_text(encoding='utf-8')
    parsed=Links();parsed.feed(page)
    for item in parsed.local:
        loc=(html.parent/unquote(item.split('#')[0].split('?')[0])).resolve()
        if not loc.is_relative_to(ROOT) or not loc.is_file():fail.append(f'{html.relative_to(ROOT)} broken local asset/link: {item}')
    if parsed.remote_runtime:fail.append(f'{html.name}: remote runtime dependency {parsed.remote_runtime}')
    if re.search(r'\bfetch\s*\(|\bimport\s*\(',page):fail.append(f'{html.name}: source uses fetch()/dynamic import (check file:// support)')
    if 'lang="en"' not in page:fail.append(f'{html.name}: missing document language')
    if page.count('<h1')!=1:fail.append(f'{html.name}: expected one H1')
    if html.name=='index.html' and html.parent==ROOT and len(re.findall(r'<div class="lesson-card(?: current)?">', page))!=10:fail.append('Homepage: not exactly 10 lessons')
    print('PASS' if not any(str(html.relative_to(ROOT)) in x for x in fail) else 'FAIL', str(html.relative_to(ROOT)),f'({len(parsed.local)} local links)')
if fail:
    print('\n'.join('FAIL: '+x for x in fail));sys.exit(1)
print(f'PASS: {len(SITES)} pages, no external runtime dependencies, all local paths resolve')
