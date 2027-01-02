"""The page for checking joints: the bare skin with squares on it, and a slider for every way in which a joint can turn.

    jointpage.py [OUT]           writes the page and its data to OUT (out/joints if left out), about 2 minutes: most of it goes into moving every joint once through its whole range
    jointpage.py [OUT] page      only the page and the programs again, a few seconds

Then `python -m http.server 8794 --bind 127.0.0.1 --directory out/joints` and open http://localhost:8794/ .

The page lays the skin with rig.py itself, which runs in the browser: Pyodide, with numpy, scipy and shapely, 30 MB fetched once from the net and written beside the page. While a slider is dragged it shows the bones' share of the movement at once and the last known share
of the flesh; a second after the slider stops comes the skin as in the films.
"""
import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
import numpy as np
import animal
import audit
import digits
import jointed as J
import mesh
import motion
import muscles
import poses as P
import rig
import unwrap

HERE = Path(__file__).resolve().parent
WORKERS = min(4, os.cpu_count() or 1)
STEPS = 11                                              # places at which a slider is tried
MOST = 8                                                # bones for a point while a slider is dragged
PROGRAMS = 'audit animal fur coat shape panda skin surface mouth muscles poses sheet earmove rear oblique lips mesh grid topo paint unwrap motion bamboo sitting sleeping glancing food device made rig digits face posed jointed laid fat bones skull anatomy gloves'.split()
CLIPS = dict(walk_side='走路', idle='站定', yawn='打哈欠', eat='坐着吃苹果', leaves='坐着吃竹叶', sleep='抱着尾巴睡觉', tilt='歪头', glance='回头看', threat='站起来恐吓')

# ---------------------------------------------------------------- the sliders
# How far a joint goes: `cat` is measured on cats, `book` is taken from writings or footage, `guess` is an estimate of ours that nothing supports yet.
# Cats, passive: goniometry, means of 20 adults. Jaeger et al. 2007, doi 10.2460/ajvr.68.8.822; the numbers as in table 1 of https://academy.royalcanin.com/en/veterinary/early-diagnosis-of-feline-osteoarthritis
CAT = dict(shoulder=(32, 165), elbow=(22, 164), wrist=(22, 198), hip=(33, 165), knee=(24, 164), ankle=(21.5, 167.5))
# Forearm of cats, inwards 40 to 50 and outwards 90 to 128 degrees: cited in doi 10.1186/s12917-021-02767-3; the middle of both is taken.
FOREARM = -45, 110


def straight(kind):
    """The angle of a joint in the standing pose as a goniometer counts it: 180 is straight, the wrist beyond that is bent back."""
    g = P.standing().legs['foreL' if kind in ('shoulder', 'elbow', 'wrist') else 'hindL']
    if kind == 'wrist':
        d = J.unit(P.FORE[3]-P.FORE[2])
        return 180+90-float(np.degrees(np.arctan2(d[0], -d[2])))
    return g.angles[kind]


def table():
    """The sliders: groups of joints, each with its ways to turn. A way: name, what its two ends mean, which number of the pose, limits, where they come from; `angle`: the angle of the joint at 0."""
    def cat(kind):
        a, (low, high) = straight(kind), CAT[kind]
        return dict(limit=[round(a-high), round(a-low)], source='cat', angle=round(a, 1))
    way = lambda name, low, high, i, limit=None, source='guess', **more: dict(name=name, ends=[low, high], i=i, limit=limit and list(limit), source=source, **more)
    side_ = lambda what: dict(hinge=True, note=f'{what}像门的合页，真实的几乎不能往侧面折。这里不是 0，多半是上一段骨头该自转而没有转。')
    shoulder = cat('shoulder'); shoulder['limit'] = [-shoulder['limit'][1], -shoulder['limit'][0]]; shoulder['back'] = True      # here a positive turn opens the joint
    fore = [('blade', '肩胛', [way('前后摆', '下端向后', '下端向前', 0, (-25, 35)), way('前后滑', '向后', '向前', 3, (-3, 3), unit='cm')]),
            ('upperarm', '肩', [way('前后摆', '肘向后', '肘向前', 0, **shoulder), way('外展', '贴身', '张开', 1, (-20, 60)), way('上臂自转', '小臂朝里', '小臂朝外', 2, (-40, 40))]),
            ('forearm', '肘', [way('弯曲', '伸直', '弯', 0, **cat('elbow')), way('小臂旋转', '掌心朝外下', '掌心朝里上', 2, FOREARM, 'book'), way('侧弯', '向里折', '向外折', 1, (-5, 5), **side_('肘'))]),
            ('hand', '腕', [way('弯曲', '往手背翘', '往掌心弯', 0, **cat('wrist'), note='站立时手腕承着体重，比猫放松时能背屈的还多，所以 0 在范围外。'), way('侧偏', '指尖朝里', '指尖朝外', 1, (-25, 25)), way('手掌翻转', '里侧朝下', '里侧朝上', 2, (-20, 20))]),
            ('fingers', '掌指', [way('弯曲', '翘', '往掌心弯', 0, (-40, 90))])]
    hind = [('thigh', '髋', [way('前后摆', '膝向后', '膝向前', 0, **cat('hip')), way('外展', '并拢', '张开', 1, (-15, 50)), way('大腿自转', '脚尖朝里', '脚尖朝外', 2, (-30, 30))]),
            ('shin', '膝', [way('弯曲', '伸直', '弯', 0, **cat('knee')), way('小腿自转', '脚尖朝里', '脚尖朝外', 2, (-15, 15)), way('侧弯', '向里折', '向外折', 1, (-5, 5), **side_('膝'))]),
            ('foot', '踝', [way('弯曲', '脚尖往下', '脚尖往上', 0, **cat('ankle')), way('侧偏', '脚尖朝里', '脚尖朝外', 1, (-15, 15)), way('脚掌翻转', '里侧朝下', '里侧朝上', 2, (-20, 40))]),
            ('toes', '跖趾', [way('弯曲', '翘', '往脚心弯', 0, (-60, 60))])]
    back = lambda k, name, a, b, c: (k, name, [way('俯仰', '前端朝下', '前端朝上', 0, (-a, a)), way('左右弯', '朝右', '朝左', 1, (-b, b)), way('扭转', '左侧朝下', '左侧朝上', 2, (-c, c))])
    out = [dict(id='head', name='头颈', joints=[back('neck1', '颈下段', 45, 35, 20), back('neck2', '颈上段', 45, 35, 20), ('head', '头', [way('点头', '低头', '抬头', 0, (-60, 45)), way('转头', '朝右', '朝左', 1, (-60, 60)), way('歪头', '左耳朝下', '左耳朝上', 2, (-40, 40))]),
                                                ('mouth', '下颌', [way('张嘴', '闭', '张', 0, (0, 26), 'book')])]),
           dict(id='back', name='脊柱', joints=[back('loin1', '腰后段', 25, 15, 12), back('loin2', '腰前段', 25, 15, 12), back('chest1', '胸后段', 20, 15, 12), back('chest', '胸前段', 20, 15, 12)])]
    fingers = [('digit', '手指', [w for k in range(5) for w in (way(f'第{k+1}指弯', '直', '弯', 2*k, (0, 75)), way(f'第{k+1}指张开', '朝里', '朝外', 2*k+1, (-15, 15)))]+[way('伪拇指', '放松', '顶出', 10, (0, 1), unit='')])]
    ear = lambda: ('ear', '耳', [way('外转', '朝前', '朝外', 0, (0, 55), 'book'), way('竖放', '放平', '竖起', 1, (-1, 1), 'book', unit=''), way('耳尖前倾', '直', '前倾', 2, (0, 12), 'book')])
    for s, name in (('L', '左'), ('R', '右')):
        out.append(dict(id=f'fore{s}', name=f'{name}前腿', side=s, joints=fore+fingers))
    for s, name in (('L', '左'), ('R', '右')):
        out.append(dict(id=f'hind{s}', name=f'{name}后腿', side=s, joints=hind))
    for s, name in (('L', '左'), ('R', '右')):
        out.append(dict(id=f'ear{s}', name=f'{name}耳', side=s, joints=[ear()]))
    out.append(dict(id='tail', name='尾巴', joints=[(f'tail{i}', k, [way('上下弯', '朝下', '朝上', 0, (-a, a)), way('左右弯', '朝右', '朝左', 1, (-a, a))]+([way('扭转', '一侧', '另一侧', 2, (-25, 25))] if not i else [])) for i, (k, a) in enumerate((('尾根', 60), ('前段', 60), ('中段', 90), ('后段', 90), ('尾尖', 90)))]))
    for g in out:
        g['joints'] = [dict(id=k, name=name, ways=[dict(w, id=f"{k}.{w['i']}"+(f".{g['side']}" if 'side' in g else '')) for w in ways]) for k, name, ways in g['joints']]
    return out


NUMBER = {j.bone: i for i, j in enumerate(J.JOINTS)}


def value(s, id):
    """What a slider says in a pose; web/joints.js has the same."""
    k, i, *side = id.split('.'); i = int(i); j = 'LR'.index(side[0]) if side else 0
    if k == 'digit':
        return s['digits'].reshape(2, 12)[j, i]
    if k == 'mouth':
        return s['face'][0]
    if k == 'ear':
        return s['face'][1+3*j+i]
    if k in J.SECTIONS:
        a, b = J.SECTIONS[k]
        return sum(s['turns'][NUMBER[f'tail{n+1:02}'], i] for n in range(a, b))
    return s['turns'][NUMBER['.'.join([k, *side])], i]


def put(s, id, x):
    k, i, *side = id.split('.'); i = int(i); j = 'LR'.index(side[0]) if side else 0
    if k == 'digit':
        s['digits'].reshape(2, 12)[j, i] = x
    elif k == 'mouth':
        s['face'][0] = x
    elif k == 'ear':
        s['face'][1+3*j+i] = x
    elif k in J.SECTIONS:
        a, b = J.SECTIONS[k]; more = (x-value(s, id))/(b-a)
        for n in range(a, b):
            s['turns'][NUMBER[f'tail{n+1:02}'], i] += more
    else:
        s['turns'][NUMBER['.'.join([k, *side])], i] = x


def numbers(b=None, look=None):
    look = look or rig.Face()
    return dict(J.of(b) if b else J.standing(), face=np.array([look.mouth, *look.ears[0], *look.ears[1]], float))


def used(ids):
    """Least and most of every slider in all motions, left and right together."""
    out = {}
    for name, c in motion.CLIPS.items():
        if name in audit.SAME:
            continue
        for t in np.arange(0, c.long, .1):
            b, look, _ = c.at(t)
            s = numbers(b, look)
            for id in ids:
                x, k = value(s, id), id[:-2] if id[-2:] in ('.L', '.R') else id
                a = out.setdefault(k, [x, x]); a[0], a[1] = min(a[0], x), max(a[1], x)
    return out


def spread(groups):
    """Gives every slider its ends: the limits, what the motions use, and a little more."""
    ways = [w for g in groups for j in g['joints'] for w in j['ways']]
    u = used([w['id'] for w in ways])
    for w in ways:
        a, b = u[w['id'][:-2] if w['id'][-2:] in ('.L', '.R') else w['id']]
        w['used'] = [round(float(a), 2), round(float(b), 2)]
        low, high = min(w['limit'][0], a), max(w['limit'][1], b)
        one = w.get('unit') == ''
        if one or w['id'].startswith('mouth'):
            w['range'] = [round(float(low), 1), round(float(high), 1)]
        elif w.get('unit') == 'cm':
            w['range'] = [float(np.floor(low)), float(np.ceil(high))]
        else:
            w['range'] = [int(5*np.floor((low-(3 if low < 0 else 0))/5)), int(5*np.ceil((high+3)/5))]
    return ways


# ---------------------------------------------------------------- every slider once through its range
def work(part, path, jobs):
    """One share of the places. Lays the skin and counts what is wrong with it."""
    d = dict(np.load(f'{path}/rig.npz'))
    from lips import Lips
    x, out = J.Bench(d, Lips()), []
    for id, at in json.loads(Path(jobs).read_text())[int(part)::WORKERS]:
        s = numbers(); put(s, id, at)
        x.lay(None, 0., s); f = x.faults()
        out.append((id, at, max([q[1] for q in f['through']], default=0.), len(f['folds']), f['stretched'], [q[0]+'>'+q[3] for q in f['through'] if q[1] > .2]))
    Path(f'{path}/{part}.json').write_text(json.dumps(out))


def swept(ways, d):
    """{slider: [[value, cm in one another, folds, stretch, which parts]]} for the left side and the middle; the right side is its mirror image."""
    jobs = [(w['id'], round(float(a), 2)) for w in ways if not w['id'].endswith('.R') for a in np.linspace(*w['range'], 5 if w['id'].startswith('digit') else STEPS)]
    text = b''.join(p.read_bytes() for p in sorted(HERE.glob('*.py')) if p.stem in PROGRAMS)+json.dumps(jobs).encode()
    path = HERE/'out'/f'sweep_{hashlib.sha1(text).hexdigest()[:8]}.json'
    if not path.exists():
        env = {**os.environ, **dict.fromkeys(('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'), '1')}
        with tempfile.TemporaryDirectory() as t:
            np.savez(f'{t}/rig.npz', **d); Path(f'{t}/jobs.json').write_text(json.dumps(jobs))
            ps = [subprocess.Popen([sys.executable, '-W', 'ignore', __file__, 'part', str(i), t, f'{t}/jobs.json'], stdin=subprocess.DEVNULL, cwd=HERE, env=env) for i in range(WORKERS)]
            if any([p.wait() for p in ps]):
                raise RuntimeError('a share of the places failed')
            rows = [r for i in range(WORKERS) for r in json.loads(Path(f'{t}/{i}.json').read_text())]
        for old in path.parent.glob('sweep_????????.json'):
            old.unlink()
        path.write_text(json.dumps(sorted(rows)))
    out = {}
    for id, *row in json.loads(path.read_text()):
        out.setdefault(id, []).append(row)
    return out


# ---------------------------------------------------------------- Python for the browser
PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.28.3/full/'
SUMS = {'pyodide.js': '24a458425dcb4ea9836eb5ce26701d18cb769374e2b79247602ba605bf093278',
        'pyodide.asm.js': 'b22e5831eade9ff10e6fe2c811c68688cd91f10154377b4f80debcf5bafa1e56',
        'pyodide.asm.wasm': '5effb6a1a6cc4a1a85bec4622701aa797c031e1de923cbbaf2ad47abdc4ab325',
        'python_stdlib.zip': '71fee17f88a6260ec8c9c7c063533ee59c021fdc88a1ce76247378d3c4a35f4c',
        'pyodide-lock.json': 'f6e6f42f451f42affbbcddb00e8c9a3278dcbf399f57aab9f3f568839a7ff4a6'}
# What numpy and scipy carry and the page never asks for.
UNUSED = ('/tests/', 'scipy/cluster/', 'scipy/datasets/', 'scipy/fftpack/', 'scipy/integrate/', 'scipy/io/', 'scipy/misc/', 'scipy/odr/', 'scipy/signal/', 'scipy/stats/', 'pydoc_data/', '_pyrepl/', 'turtle')


def fetched(name, sum_):
    """A file of Pyodide, kept in out/pyodide and compared with its known sum."""
    path = HERE/'out'/'pyodide'/name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(PYODIDE+name, timeout=300).read())
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sum_:
        path.unlink()
        raise RuntimeError(f'{name} is not the file it should be')
    return data


def python(out):
    """Python and its libraries as plain files, so that the page also works where it may load nothing from elsewhere: the programs as text in python.json, the compiled parts as .wasm, which is what they are."""
    (out/'python').mkdir(exist_ok=True)
    for old in (out/'python').iterdir():
        old.unlink()
    for name in ('pyodide.js', 'pyodide.asm.js', 'pyodide.asm.wasm'):
        (out/'python'/name).write_bytes(fetched(name, SUMS[name]))
    known = json.loads(fetched('pyodide-lock.json', SUMS['pyodide-lock.json']))['packages']
    text, code = {}, {}
    for name, home in (('python_stdlib.zip', '/lib/python3.13/'), ('libopenblas', '/usr/lib/'), *((k, '/lib/python3.13/site-packages/') for k in ('numpy', 'scipy', 'shapely'))):
        file, sum_ = (known[name]['file_name'], known[name]['sha256']) if name in known else (name, SUMS[name])
        z = zipfile.ZipFile(io.BytesIO(fetched(file, sum_)))
        for k in z.namelist():
            if any(u in k for u in UNUSED):
                continue
            if k.endswith('.so'):
                plain = f"{len(code):03}-{k.split('/')[-1].split('.')[0]}.wasm"
                (out/'python'/plain).write_bytes(z.read(k)); code[home+k] = plain
            elif k.endswith(('.py', 'METADATA')):               # METADATA holds the licence
                text[home+k] = z.read(k).decode()
    (out/'python.json').write_text(json.dumps(dict(text=text, code=code, size=sum(p.stat().st_size for p in (out/'python').iterdir())), ensure_ascii=False), encoding='utf-8')


def arrays(path):
    """A .npz as JSON: for every array its kind, its shape and its bytes."""
    return {k: [a.dtype.str, list(a.shape), base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()] for k, a in np.load(path).items()}


# ---------------------------------------------------------------- files
def squares(v, q):
    """Places of the corners on the unrolled skin in centimetres, so that the squares have one size: the picture gives some pieces more room."""
    uv = unwrap.places(q)
    big, _ = unwrap.stretch(v[q], uv*unwrap.WIDE)[0][:2], None
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    key = np.unique(np.round(uv.reshape(-1, 2)*1e6).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1, 4)
    n = key.max()+1
    lab = connected_components(coo_matrix((np.ones(3*len(key)), (np.repeat(key[:, 0], 3), key[:, 1:].ravel())), (n, n)), directed=False)[1][key[:, 0]]
    much = np.sqrt(big[0]*big[1])
    per = np.array([np.median(much[lab == k]) for k in range(lab.max()+1)])
    return uv*unwrap.WIDE/per[lab][:, None, None]


def model(r, rest, ways):
    """The arrays that the page draws: one file of numbers and where each lies in it."""
    q = r.q.astype('i4'); uv = squares(rest, q)
    # A point on a cut of the unrolled skin is drawn once for each side of the cut.
    key = np.c_[q.ravel(), np.round(uv.reshape(-1, 2)*1e3)].astype(np.int64)
    one, first, of = np.unique(key, axis=0, return_index=True, return_inverse=True)
    led = np.asarray(r.led); order = np.argsort(-led, 1)[:, :MOST]
    share = np.take_along_axis(led, order, 1); lost = 1-share.sum(1); share = share/share.sum(1, keepdims=True)
    print(f'bones while dragging: {MOST} for each point, at most {lost.max():.3f} of a share is left out')
    parts = dict(rest=rest.astype('<f4'), quads=q.astype('<u4'), point=one[:, 0].astype('<u4'), corner=of.reshape(-1, 4).astype('<u4'), uv=uv.reshape(-1, 2)[first].astype('<f4'),
                 bone=order.astype('u1'), share=share.astype('<f4'), region=region(r.w).astype('u1'))
    at, index, raw = 0, {}, []
    for k, a in parts.items():
        a = np.ascontiguousarray(a); gap = -at % 4
        index[k] = dict(at=at+gap, type=a.dtype.str[1:], shape=list(a.shape)); raw += [b'\0'*gap, a.tobytes()]; at += gap+a.nbytes
    return index, b''.join(raw)


def region(w):
    """Which joint a click on the skin means: the number of the bone, in the order of rig.matrices, that has the largest share."""
    return w.argmax(1)


def told(groups, ways, sweep, index):
    """Everything else the page has to know."""
    b = P.standing()
    nets, at = [], 0
    for k in rig.KINDS:
        for name, (m, *_) in muscles.posed(b, k).items():
            nets.append([at, m.shape[0], m.shape[1]//2, name in muscles.BONES[k[:4]]]); at += m.shape[0]*(m.shape[1]//2)
    return dict(groups=groups, sweep=sweep, arrays=index, muscles=nets, sections=J.SECTIONS,
                joints=[dict(bone=j.bone, parent=j.parent, at=j.at.tolist(), axes=j.axes.tolist()) for j in J.JOINTS],
                clips={k: dict(name=CLIPS.get(k) or getattr(c, 'title', k), long=round(c.long, 2)) for k, c in motion.CLIPS.items() if k not in audit.SAME},
                fore=np.array(P.FORE).tolist(), hind=np.array(P.HIND).tolist(), tip=np.array(P.TIP['fore']).tolist(), helped=[list(h) for h in rig.HELPED], slack=P.SLACK,
                digits=dict(root=np.array(digits.ROOT).tolist(), middle=np.array(digits.MIDDLE).tolist(), go=np.array(digits.GO).tolist(), press=digits.PRESS.tolist(), upper=digits.UPPER, closed=digits.CLOSED, first=digits.FIRST, laid=digits.LAID.tolist(), short=digits.SHORT))


def examples(r):
    """Poses on which the page's own reckoning of the bones is compared with this one (`?check`)."""
    rng, out = np.random.default_rng(3), []
    for k in range(6):
        if k < 3:
            s = numbers(); s['turns'][:, :3] = rng.uniform(-50, 50, (len(J.JOINTS), 3)); s['digits'] = rng.uniform(0, 1, (2, 6, 2))*[[[40, 10]]*5+[[1, 0]]]
        else:
            s = numbers(motion.CLIPS[('threat', 'sleep', 'wave')[k-3]].at((4.9, 20.3, 1.2)[k-3])[0])
        s = {a: np.round(x, 5) for a, x in s.items()}
        b = J.posed.Posed(J.bones(s), s['digits'])
        T = rig.matrices(b, r.rest)
        T = np.concatenate([T, rig.helpers(T), digits.bones(b)])
        out.append(dict(state={a: x.ravel().tolist() for a, x in s.items()}, bones=np.round(T, 5).ravel().tolist()))
    return out


def page(out):
    """The page, and the programs that it runs."""
    for k in ('joints.html', 'joints.js', 'joints-worker.js'):
        shutil.copy(HERE/'web'/k, out/('index.html' if k == 'joints.html' else k))
    files = {f'{d}/{k}.py': p.read_text(encoding='utf-8') for k in PROGRAMS for d, p in (('adult', HERE/f'{k}.py'), ('docs/turnaround', HERE.parent/'docs'/'turnaround'/f'{k}.py')) if p.exists()}
    files['docs/turnaround/lines.json'] = (HERE.parent/'docs'/'turnaround'/'lines.json').read_text(encoding='utf-8')
    (out/'programs.json').write_text(json.dumps(files), encoding='utf-8')


def main(a):
    t = time.time()
    short = a[-1:] == ['page']; a = a[:-1] if short else a
    out = Path(a[0]) if a else HERE/'out'/'joints'
    out.mkdir(parents=True, exist_ok=True)
    page(out)
    if short:
        return print(out)
    skin, coat, s, _ = animal.dress(mesh.PLAIN, lean=True)
    r = rig.Rig(skin, coat, s.v, s.q, s.n)
    d = J.packed(r)
    python(out)
    with tempfile.TemporaryDirectory() as t_:
        np.savez(f'{t_}/rig.npz', **d)
        lips = next((HERE/'out').glob('lips_????????.npz'))
        kept = {'rig.npz': f'{t_}/rig.npz', f'adult/out/{lips.name}': lips, **{f'adult/clips/{p.name}': p for p in (HERE/'clips').glob('*.npz')}}
        J.unpacked(d).flesh.over_flesh(np.asarray(r.flesh.v, float), P.standing())           # bones and muscles are kept in out/ then
        kept |= {f'adult/out/{p.name}': p for k in ('bones', 'anatomy') for p in (HERE/'out').glob(f'{k}_????????.npz')}
        (out/'arrays.json').write_text(json.dumps({k: arrays(p) for k, p in kept.items()}), encoding='utf-8')
    rest = r.place(P.standing(), rig.Face())[0]
    groups = table(); ways = spread(groups)
    index, raw = model(r, rest, ways)
    (out/'skin.json').write_text(json.dumps(base64.b64encode(raw).decode()), encoding='utf-8')
    print(len(ways), 'sliders', round(time.time()-t), 's', flush=True)
    sweep = swept(ways, d)
    data = dict(told(groups, ways, sweep, index), check=examples(r))
    (out/'model.json').write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    print(out, round(time.time()-t), 's')


if __name__ == '__main__':
    if sys.argv[1:2] == ['part']:
        work(*sys.argv[2:5])
    else:
        main(sys.argv[1:])
