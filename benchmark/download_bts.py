"""Download annual BTS domestic-market extracts via its public download form.

Form discovery reference: https://github.com/Tfields/t100-route-explorer
Download data directly from BTS, not the reference repository.
"""
from html.parser import HTMLParser
from urllib.request import build_opener, HTTPCookieProcessor, Request
from urllib.parse import urlencode
from http.cookiejar import CookieJar
from pathlib import Path
import json, hashlib, sys

class Form(HTMLParser):
    def __init__(self):
        super().__init__(); self.inputs=[]
    def handle_starttag(self, tag, attrs):
        if tag=='input': self.inputs.append(dict(attrs))

ROOT=Path(__file__).resolve().parent/'data'
URL='https://transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FIL&QO_fu146_anzr=Nv4%20Pn44vr45'

def download(year):
    dest=ROOT/f'bts_market_{year}.zip'; meta=dest.with_suffix('.json')
    if dest.exists() and meta.exists():
        assert hashlib.sha256(dest.read_bytes()).hexdigest()==json.loads(meta.read_text())['sha256']
        return
    client=build_opener(HTTPCookieProcessor(CookieJar()))
    headers={'User-Agent':'Mozilla/5.0 (academic share regression benchmark)'}
    body=client.open(Request(URL,headers=headers),timeout=60).read().decode()
    parser=Form();parser.feed(body)
    values={v['name']:v.get('value','') for v in parser.inputs if v.get('type')=='hidden' and 'name' in v}
    if '__VIEWSTATE' not in values: raise RuntimeError('BTS form unavailable')
    fields=[v['name'] for v in parser.inputs if v.get('type')=='checkbox' and not v.get('name','').startswith('chk')]
    if not fields:raise RuntimeError('BTS fields missing')
    values.update({f:'on' for f in fields})
    values.update(btnDownload='Download',chkDownloadZip='on',cboGeography='All',cboYear=str(year),cboPeriod='All')
    response=client.open(Request(URL,data=urlencode(values).encode(),headers={**headers,'Referer':URL}),timeout=180)
    raw=response.read()
    if not raw.startswith(b'PK'): raise RuntimeError('Expected ZIP, got '+raw[:100].decode(errors='replace'))
    dest.write_bytes(raw)
    meta.write_text(json.dumps(dict(url=URL,year=year,table_id=258,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),retrieved='2026-09-16',request_fields=fields),indent=2))
    print(year,len(raw),flush=True)
if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    for y in map(int,sys.argv[1:] or range(2018,2026)):download(y)
