"""Interroga la pagina del Banco aperta nell'app di prova (WebView di debug, attraverso adb) e ne stampa lo stato grafico."""
import json, re, subprocess, sys, time, urllib.request
import websocket

sh = lambda *a: subprocess.run(["adb", *a], capture_output=True, text=True).stdout
sock = re.findall(r"@(webview_devtools_remote_\d+)", sh("shell", "cat", "/proc/net/unix"))
print("PAGINA socket", sorted(set(sock)))
for i, s in enumerate(sorted(set(sock))):
    porta = 9300 + i
    sh("forward", f"tcp:{porta}", f"localabstract:{s}")
    try:
        pagine = json.load(urllib.request.urlopen(f"http://127.0.0.1:{porta}/json", timeout=10))
    except Exception as e:
        print("PAGINA", s, e); continue
    for p in pagine:
        print("PAGINA", p.get("url"), p.get("description", "")[:200])
        if "banco2d" not in p.get("url", ""): continue
        w = websocket.create_connection(p["webSocketDebuggerUrl"], timeout=60, suppress_origin=True)
        js = """(async()=>{const c=document.querySelector('#pv canvas'),o={vis:document.visibilityState,dpr:devicePixelRatio,win:[innerWidth,innerHeight]};
          let n=0;const t0=performance.now();await new Promise(r=>{const f=()=>{n++;performance.now()-t0<2000?requestAnimationFrame(f):r();};requestAnimationFrame(f);setTimeout(r,4000);});o.fotogrammi2s=n;
          o.canvas=[...document.querySelectorAll('#pv canvas')].map(q=>[q.id,q.width,q.height,q.clientWidth,q.clientHeight]);
          const g=c&&(c.getContext('webgl2')||c.getContext('webgl'));if(g){const x=g.getExtension('WEBGL_debug_renderer_info');o.gl=[g.getParameter(g.VERSION),x&&g.getParameter(x.UNMASKED_RENDERER_WEBGL),'errore '+g.getError(),'perso '+g.isContextLost()];}
          o.info=document.getElementById('pvInfo').textContent;o.avvisi=[...document.querySelectorAll('.toast,#toast')].map(e=>e.textContent);return JSON.stringify(o);})()"""
        w.send(json.dumps({"id": 1, "method": "Runtime.evaluate", "params": {"expression": js, "awaitPromise": True}}))
        while True:
            m = json.loads(w.recv())
            if m.get("id") == 1: print("PAGINA stato", json.dumps(m["result"], ensure_ascii=False)[:1500]); break
        w.close()
