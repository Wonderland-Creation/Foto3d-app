"""Memoria e tempi veri di un motore: opzioni dell'app contro varianti. uso: S file variante [thread]"""
import sys, time, json, threading, os
S, f, var = sys.argv[1:4]; pass
import numpy as np, onnxruntime as ort
def anon(): return int([l for l in open('/proc/self/status') if l.startswith('RssAnon')][0].split()[1]) // 1024
pk = [0]; stop = [False]
def g():
    while not stop[0]: pk[0] = max(pk[0], anon()); time.sleep(.02)
threading.Thread(target=g, daemon=True).start()
o = ort.SessionOptions(); o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL; o.intra_op_num_threads = 4
if 'np' in var: o.add_session_config_entry('session.disable_prepacking', '1')
if 'na' in var: o.enable_cpu_mem_arena = False
if 'nm' in var: o.enable_mem_pattern = False
if 'dev' in var: o.add_session_config_entry('session.use_device_allocator_for_initializers', '1')
t = time.time(); s = ort.InferenceSession(f, o, providers=['CPUExecutionProvider']); tl = time.time() - t; pl = pk[0]; dopo = anon()
sh = {}
T = {'tensor(float)': np.float32, 'tensor(int64)': np.int64, 'tensor(int32)': np.int32, 'tensor(float16)': np.float16}
dim = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
rng = np.random.default_rng(0); feed = {}
for i in s.get_inputs():
    d = dim.get(i.name) or [x if isinstance(x, int) else dim.get(x, 1) for x in i.shape]
    feed[i.name] = (rng.random(d) if 'float' in i.type else np.full(d, dim.get('int', 1))).astype(T[i.type]) if d else np.array(dim.get('int', 1), T[i.type])
pk[0] = 0; t = time.time(); out = s.run(None, feed); tr = time.time() - t; pr = pk[0]
t = time.time(); s.run(None, feed); tr2 = time.time() - t
stop[0] = True
h = float(np.abs(out[0]).mean())
print(f"{os.path.basename(f):28s} {var:12s} file {os.path.getsize(f)//10**6:5d} MB | apre {tl:5.1f}s picco {pl:5d} poi {dopo:5d} | gira {tr:6.1f}s/{tr2:5.1f}s picco {pr:5d} | {out[0].shape} {h:.6f}", flush=True)
