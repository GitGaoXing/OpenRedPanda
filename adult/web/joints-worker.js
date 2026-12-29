// Runs rig.py in the browser, so that the skin on the page is the skin of the films. One question at a time; the page asks the next one when it has the answer.
let py, bench;
const say = (text, part) => postMessage({say: text, part});

const got = async (k, how) => { const r = await fetch(k); if (!r.ok) throw Error(`${k}: ${r.status}`); return r[how](); };
const EMPTY = new Uint8Array(22); EMPTY.set([80, 75, 5, 6]);               // Python wants its library in an archive; here it lies in the folder beside that, file by file

async function load(home) {
  say('正在取 Python 和计算用的库（约 55 MB，浏览器会存下来）', .02);
  const [{text, code, size}, programs, arrays] = await Promise.all(['python.json', 'programs.json', 'arrays.json'].map(k => got(home + k, 'json')));
  let done = 0; const wasm = async k => { const a = new Uint8Array(await got(home + 'python/' + k, 'arrayBuffer')); done += a.length; say('正在取 Python 和计算用的库', .1 + .6*done/size); return a; };
  const parts = Promise.all(Object.entries(code).map(async ([k, file]) => [k, await wasm(file)]));
  importScripts(home + 'python/pyodide.js');
  py = await loadPyodide({indexURL: home + 'python/', stdLibURL: URL.createObjectURL(new Blob([EMPTY])), lockFileContents: {info: {arch: 'wasm32', platform: 'emscripten_4_0_9', version: '0.28.3', python: '3.13.2', abi_version: '2025_0'}, packages: {}},
    async fsInit(F) {
      const put = (k, a) => { F.mkdirTree(k.slice(0, k.lastIndexOf('/'))); F.writeFile(k, a); };
      for (const [k, a] of [...Object.entries(text), ...await parts]) put(k, a);
      for (const [k, a] of Object.entries(programs)) put('/panda/' + k, a);
      put('/panda/arrays.json', JSON.stringify(arrays));
    }});
  say('正在搭骨架和皮肤', .8);
  bench = await py.runPythonAsync(`
import sys, types
sys.path[:0] = ['/panda/adult', '/panda/docs/turnaround']
class Absent(types.ModuleType):              # what only draws pictures is not needed here
    def __getattr__(self, k): return None
for k in ('resvg_py', 'PIL', 'PIL.Image', 'PIL.ImageDraw'): sys.modules[k] = Absent(k)
import ctypes
ctypes.CDLL('/usr/lib/libopenblas.so', ctypes.RTLD_GLOBAL)
import base64, json, os
import numpy as np
for k, d in json.load(open('/panda/arrays.json')).items():
    os.makedirs(os.path.dirname('/panda/' + k), exist_ok=True)
    np.savez('/panda/' + k, **{n: np.frombuffer(base64.b64decode(x), kind).reshape(shape) for n, (kind, shape, x) in d.items()})
import scipy.spatial
class Tree(scipy.spatial.cKDTree):           # there are no threads in here
    def query(self, *a, workers=1, **k): return super().query(*a, **k)
scipy.spatial.cKDTree = Tree
import jointed
from lips import Lips
jointed.Bench(dict(np.load('/panda/rig.npz')), Lips())
`);
}

const plain = o => { const x = o.toJs({dict_converter: Object.fromEntries}); o.destroy(); return x; };
const floats = o => { if (!o) return null; const b = o.getBuffer('f32'), x = b.data.slice(); b.release(); o.destroy(); return x; };

onmessage = async ({data: {id, ask, ...a}}) => {
  try {
    let out = {};
    if (ask === 'load') await load(a.home);
    if (ask === 'start') out = plain(bench.start(a.clip || undefined, a.at || 0));
    if (ask === 'lay') {
      const s = py.toPy(a.state), r = bench.lay(a.clip || undefined, a.at || 0, s, !!a.flesh); s.destroy();
      out = {skin: floats(r.get(0)), flesh: floats(r.get(1))}; r.destroy();
    }
    if (ask === 'faults') out = plain(bench.faults());
    postMessage({id, out}, [out.skin, out.flesh].filter(Boolean).map(x => x.buffer));
  } catch (e) { postMessage({id, error: String(e.message || e)}); }
};
