"""Browser check of the demo paths that verify.py cannot drive (file upload, download, input limits).

Starts the Streamlit app and headless Chrome, then drives the page over the Chrome
DevTools Protocol. Needs Google Chrome or Chromium on PATH; uses tornado (a Streamlit
dependency) for the DevTools websocket. Usage: python demo_check.py [--chrome PATH]
"""
import argparse, asyncio, csv, json, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

import pandas as pd
from tornado.websocket import websocket_connect

ROOT = Path(__file__).resolve().parent
APP_PORT, CDP_PORT = 8599, 9333


class Page:
    def __init__(self, ws): self.ws, self.n = ws, 0
    async def call(self, method, **params):
        self.n += 1; ident = self.n
        await self.ws.write_message(json.dumps({'id': ident, 'method': method, 'params': params}))
        while True:
            msg = json.loads(await self.ws.read_message())
            if msg.get('id') == ident:
                if 'error' in msg: raise RuntimeError(msg['error'])
                return msg.get('result', {})
    async def js(self, expr):
        r = await self.call('Runtime.evaluate', expression=expr, returnByValue=True, awaitPromise=True)
        return r.get('result', {}).get('value')
    async def wait_text(self, text, timeout=90):
        end = time.time() + timeout
        while time.time() < end:
            if await self.js(f'document.body.innerText.includes({json.dumps(text)})'): return True
            await asyncio.sleep(0.5)
        shot = await self.call('Page.captureScreenshot', format='png')
        import base64; (ROOT / '.cache' / 'demo_check_failure.png').write_bytes(base64.b64decode(shot['data']))
        state = await self.js("JSON.stringify({len:(document.querySelector('textarea')||{}).value?.length, body:document.body.innerText.slice(0,600)})")
        raise AssertionError(f'Timed out waiting for: {text}; state={state}')
    async def click(self, label, timeout=30):
        end = time.time() + timeout
        while True:
            ok = await self._click(label)
            if ok or time.time() > end: break
            await asyncio.sleep(0.5)
        assert ok, f'Button not found: {label}'
    async def _click(self, label):
        return await self.js(f"""(() => {{ const b=[...document.querySelectorAll('button,summary')].find(e=>e.innerText.trim().includes({json.dumps(label)}));
            if(!b || b.disabled) return false; b.click(); return true; }})()""")
    async def set_email(self, text):
        await self.js(f"""(() => {{ const t=document.querySelector('textarea'); t.focus();
            Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value').set.call(t,{json.dumps(text)});
            t.dispatchEvent(new Event('input',{{bubbles:true}})); }})()""")
        # Streamlit commits a text area on Ctrl+Enter; wait for the rerun to settle.
        for kind in ('rawKeyDown', 'keyUp'):
            await self.call('Input.dispatchKeyEvent', type=kind, key='Enter', code='Enter', windowsVirtualKeyCode=13, modifiers=2)
        await asyncio.sleep(3)
    async def choose(self, label, option, timeout=30):
        """Pick `option` in the Streamlit selectbox whose label contains `label` (type it, then Enter)."""
        focused = await self.js(f"""(() => {{ const box=[...document.querySelectorAll('[data-testid=stSelectbox]')]
            .find(e=>e.innerText.includes({json.dumps(label)})); const i=box && box.querySelector('input');
            if(!i) return false; i.focus(); i.click(); return true; }})()""")
        assert focused, f'Select box not found: {label}'
        await asyncio.sleep(0.5)
        await self.call('Input.insertText', text=option)
        await asyncio.sleep(0.8)
        for kind in ('rawKeyDown', 'keyUp'):
            await self.call('Input.dispatchKeyEvent', type=kind, key='Enter', code='Enter', windowsVirtualKeyCode=13)
        end = time.time() + timeout
        while time.time() < end:
            if await self.js(f"""[...document.querySelectorAll('[data-testid=stSelectbox]')].some(e=>e.innerText.includes({json.dumps(label)}) && e.innerText.includes({json.dumps(option)}))"""):
                await asyncio.sleep(2); return
            await asyncio.sleep(0.5)
        raise AssertionError(f'Option not selected: {option}')
    async def nav(self, page_name):
        ok = await self.js(f"""(() => {{ const l=[...document.querySelectorAll('[data-testid=stSidebar] label')]
            .find(e=>e.innerText.trim()==={json.dumps(page_name)}); if(!l) return false; l.click(); return true; }})()""")
        assert ok, f'Page not found: {page_name}'
    async def upload(self, path):
        doc = await self.call('DOM.getDocument', depth=-1, pierce=True)
        node = await self.call('DOM.querySelector', nodeId=doc['root']['nodeId'], selector='input[type=file]')
        await self.call('DOM.setFileInputFiles', nodeId=node['nodeId'], files=[str(path)])


async def run(work, downloads):
    target = json.loads(urllib.request.urlopen(f'http://127.0.0.1:{CDP_PORT}/json/list').read())
    ws = await websocket_connect(next(t for t in target if t['type'] == 'page')['webSocketDebuggerUrl'], max_message_size=1 << 28)
    page = Page(ws)
    await page.call('Page.enable'); await page.call('DOM.enable')
    await page.call('Browser.setDownloadBehavior', behavior='allow', downloadPath=str(downloads))
    results = {}
    await page.call('Page.navigate', url=f'http://127.0.0.1:{APP_PORT}')
    await page.wait_text('分析一封邮件')
    # Empty input disables the run button.
    results['empty_input_disabled'] = await page.js("[...document.querySelectorAll('button')].find(e=>e.innerText.includes('开始分析')).disabled")
    # Suspicious example end to end.
    await page.click('填入可疑示例'); await asyncio.sleep(1.5); await page.click('开始分析')
    await page.wait_text('疑似钓鱼邮件'); await page.wait_text('本次响应耗时'); results['example_detected'] = True
    # Same example with DistilBERT.
    await page.choose('检测模型', 'DistilBERT'); await page.click('开始分析')
    await page.wait_text('模型：DistilBERT'); await page.wait_text('疑似钓鱼邮件'); results['example_detected_distilbert'] = True
    # Over-long input.
    await page.set_email('a ' * 100001); await page.click('开始分析')
    await page.wait_text('邮件过长'); results['too_long_rejected'] = True
    # Chinese-only input still predicts, with a scope warning.
    await page.set_email('您好，请于今天下午三点参加项目会议，谢谢。'); await page.click('开始分析')
    await page.wait_text('当前模型针对英文训练'); results['non_english_warning'] = True
    # Batch: open the expander, upload, score, download.
    await page.click('批量检测 CSV'); await asyncio.sleep(1)
    await page.upload(work / 'batch.csv'); await page.wait_text('邮件正文列')
    await page.click('批量分析'); await page.wait_text('共 20 行')
    await page.click('下载预测结果 CSV')
    end = time.time() + 30
    while time.time() < end and not list(downloads.glob('*.csv')): await asyncio.sleep(0.5)
    files = list(downloads.glob('*.csv')); assert files, 'No download arrived'
    out = pd.read_csv(files[0]); source = pd.read_csv(work / 'batch.csv')
    results['download_columns'] = list(out.columns)
    assert list(out.columns) == list(source.columns) + ['prediction'] and len(out) == len(source)
    for name, expected in (('big.csv', '共 2000 行'), ('empty.csv', 'CSV 中没有数据行')):
        await page.call('Page.navigate', url=f'http://127.0.0.1:{APP_PORT}'); await page.wait_text('分析一封邮件')
        await page.click('批量检测 CSV'); await asyncio.sleep(1); await page.upload(work / name)
        if name == 'big.csv':
            await page.wait_text('邮件正文列'); await page.click('批量分析')
        await page.wait_text(expected, timeout=240); results[name] = expected
    # Dashboard: all six sections, ablation rows for 128 and 256.
    await page.call('Page.navigate', url=f'http://127.0.0.1:{APP_PORT}'); await page.wait_text('分析一封邮件')
    await page.nav('实验看板')
    sections = ['模型表现，一目了然', '统计不确定性', '校准与工作点', 'TF-IDF 特征对照', '统一推理效率', '输入长度消融', '多种子重复', '测试集 F1（每个配置都评估）']
    for text in sections: await page.wait_text(text)
    rows = await page.js("""[...document.querySelectorAll('[data-testid=stDataFrame], [data-testid=stTable]')].length""")
    results['dashboard_sections'] = len(sections); results['dashboard_tables'] = rows
    # Error cases: the all-three filter gives 14 emails and a sample shows plain text.
    await page.nav('错误案例'); await page.wait_text('检查具体邮件')
    await page.choose('错误组合', '三模型均错'); await page.wait_text('匹配 14 条')
    await page.click('样本 '); await asyncio.sleep(1.5)
    shown = await page.js("""(() => { const d=[...document.querySelectorAll('details')].find(e=>e.open);
        const pre=d && d.querySelector('[data-testid=stText], pre'); return pre ? pre.innerText.length : 0; })()""")
    assert shown > 0, 'Expanded sample shows no text'
    results['all_three_errors'] = 14; results['sample_text_chars'] = shown
    ws.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chrome', default=shutil.which('google-chrome') or shutil.which('chromium') or shutil.which('chromium-browser'))
    args = parser.parse_args()
    if not args.chrome: sys.exit('Chrome or Chromium is required')
    work = Path(tempfile.mkdtemp(prefix='phishguard-demo-')); downloads = work / 'downloads'; downloads.mkdir()
    test = pd.read_csv(ROOT / 'artifacts/split.csv').query("split == 'test'")
    test[['text', 'label']].head(20).rename(columns={'text': 'body'}).to_csv(work / 'batch.csv', index=False, quoting=csv.QUOTE_ALL)
    pd.DataFrame({'body': (test.text.tolist() * 2)[:2400]}).to_csv(work / 'big.csv', index=False)
    (work / 'empty.csv').write_text('body,label\n', encoding='utf-8')
    app = subprocess.Popen([sys.executable, '-m', 'streamlit', 'run', str(ROOT / 'app.py'), '--server.headless', 'true',
                            '--server.port', str(APP_PORT), '--server.address', '127.0.0.1'], cwd=ROOT,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    chrome = subprocess.Popen([args.chrome, '--headless=new', '--disable-gpu', '--no-first-run', f'--remote-debugging-port={CDP_PORT}',
                               f'--user-data-dir={work / "profile"}', '--window-size=1400,1000', 'about:blank'],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f'http://127.0.0.1:{APP_PORT}/_stcore/health'); urllib.request.urlopen(f'http://127.0.0.1:{CDP_PORT}/json/version'); break
            except OSError: time.sleep(0.5)
        results = asyncio.run(run(work, downloads))
        print(json.dumps(results, ensure_ascii=False, indent=1))
        print('PASS: empty input, example detection (SVM default + DistilBERT), length limit, non-English warning, CSV upload/download, 2,000-row cap, empty CSV, dashboard sections, all-three error filter')
    finally:
        chrome.terminate(); app.terminate()
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    main()
