"""Draws the left forepaw and the left hind foot: from above, from below, from the inner side, and the bones of the hand. Usage: paws.py   writes 7-paws.svg/png beside itself."""
import numpy as np
from shapely.geometry import LineString, Polygon, box
import panda as A
from sheet import BONE, DARK, INK, SOFT, SPOT, TOE, WHITE, WOOL, Sheet, blob, curve, cut, edge, paw, underside, upperside

K = 66


def up(foot, side):
    """Toes to the top of the sheet; from above the inner side of a left paw is on the right, from below on the left."""
    c = paw(foot)[2]
    f = A.FOREFOOT if foot == 'fore' else A.HINDFOOT
    return lambda q: np.c_[-side*(np.asarray(q, float)[:, 1]-c), np.asarray(q, float)[:, 0]-f[0, 0]]


def numbers(s, at, d):
    for k, (x, y) in enumerate(at):
        a, b = s.px((x, y))[0]
        s.out.append(f'<circle cx="{a:.0f}" cy="{b+d:.0f}" r="17" fill="#fdfcf9" fill-opacity=".9" stroke="{BONE}" stroke-width="2"/>')
        s.text(a, b+d+8, str(k+1), 22, BONE, 'middle', True)


def ruler(s, x, y0, y1, words):
    s.raw(x, y0, x, y1, SOFT, 1.6, ''); s.raw(x-9, y0, x+9, y0, SOFT, 1.6, ''); s.raw(x-9, y1, x+9, y1, SOFT, 1.6, '')
    s.text(x-14, (y0+y1)/2+7, words, 22, SOFT, 'end')


def across(s, y, x0, x1, words):
    s.raw(x0, y, x1, y, SOFT, 1.6, ''); s.raw(x0, y-9, x0, y+9, SOFT, 1.6, ''); s.raw(x1, y-9, x1, y+9, SOFT, 1.6, '')
    s.text((x0+x1)/2, y+30, words, 22, SOFT, 'middle')


def inner(s, foot):
    """Seen from the middle line of the animal: the first toe is nearest, the others stand in front of it."""
    table, f = (A.FORE, A.FOREFOOT) if foot == 'fore' else (A.HIND, A.HINDFOOT)
    T = paw(foot)[1]
    g = A.leg(table, f, 'side', 1).intersection(box(-9, 0, 60, 7.6))
    s.fill(g, DARK)
    rim = cut(edge(g), box(-9, -.1, 60, 7.5))
    s.line(rim, INK, 2.6)
    s.hair(cut(rim, box(-9, .5, 60, 7.5)), lambda _: (.25, -1), .55, .22, .22, INK, 1.2, g)
    for k in (3, 2, 1, 0):
        x, _, r = T[k]
        a = x+.55*r
        q = [(a, .22), (a+.14, .8*r), (a-.15, 1.4*r), (a-.8, 1.75*r), (a-1.5, 1.6*r), (a-1.8, .8), (a-1.75, .2)]
        s.fill(Polygon(curve(q, 40)).buffer(0), DARK); s.line(curve(q[:5], 30), INK, 2)
        claw = np.r_[curve([(a-.05, 1.08*r), (a+.52, .98*r), (a+.95, .12)], 16), curve([(a+.95, .12), (a+.5, .66*r), (a, .76*r)], 16)]
        s.fill(Polygon(claw).buffer(0), WHITE); s.line(np.r_[claw, claw[:1]], INK, 1.6)
        if k == 0:
            s.dot((a-.75, .75), 0)
            numbers(s, [(a-.75, .95)], 0)
    if foot == 'fore':
        x, _, r = A.FALSE_THUMB
        s.line(edge(blob((x, 1.15), .85, .6, 20)), BONE, 2.4, '7 5')
    s.raw(*s.px((f[0, 0]-2.5, 0))[0], *s.px((f[-1, 0]+1.6, 0))[0], '#9fb4c9', 2, '')


def hand(s, put):
    """Bones under the fur, a scheme after the scan and the dissection in Anton et al. 2006."""
    whole, T, c = paw('fore')
    from shapely.ops import transform
    move = lambda g: transform(lambda x, y, z=None: tuple(put(np.c_[x, y]).T), g)
    s.fill(move(whole), '#f3eee7'); s.line(edge(move(whole)), SOFT, 1.8)
    wrist = 36.35
    base = [c-1.15, c-.62, c-.02, c+.55, c+1.08]
    for k, ((x, y, r), b) in enumerate(zip(T, base)):
        tip, w = x+.7*r, wrist+(.25 if k == 2 else 0)
        n = [0, .52, .83, 1] if k == 0 else [0, .46, .72, .88, 1]
        q = np.array([(w+(tip-w)*t, b+(y-b)*min(1, t*1.25)) for t in n])
        for i, (a, e) in enumerate(zip(q, q[1:])):
            g = LineString([a+(e-a)*.06, e-(e-a)*.06])
            g = g.buffer(.13).union(blob(a+(e-a)*.09, .2, .2)).union(blob(e-(e-a)*.09, .19, .19))
            s.fill(move(g), '#fffdf8'); s.line(edge(move(g)), INK, 1.5)
        q = put(np.array([(tip-.1, y-.17), (tip+1.0*r, y), (tip-.1, y+.17)]))
        s.fill(Polygon(q), '#e8dcc8'); s.line(np.r_[q, q[:1]], INK, 1.5)
    for x, y, a, b in ((36.0, c-.62, .3, .5), (36.0, c+.55, .3, .55), (35.45, c-.35, .28, .72)):       # wrist
        g = move(blob((x, y), a, b)); s.fill(g, '#fffdf8'); s.line(edge(g), INK, 1.3)
    x, y, _ = A.PISIFORM
    g = move(blob((x+.1, y-.2), .62, .3, 25)); s.fill(g, '#fffdf8'); s.line(edge(g), INK, 1.5)
    for y in (c-.55, c+.6):
        g = LineString([(34.95, y), (33.4, y)]).buffer(.34, cap_style=2); s.fill(move(g), '#fffdf8'); s.line(edge(move(g)), INK, 1.5)
    x, y, _ = A.FALSE_THUMB
    g = move(blob((x+.1, y), .62, .27, -28)); s.fill(g, '#eab59f'); s.line(edge(g), BONE, 2.4)
    return put(np.array([(x+.1, y)]))[0], put(np.array([(A.PISIFORM[0], A.PISIFORM[1])]))[0]


def note(s, at, to, words, anchor='start', colour=BONE):
    a, b = s.px(at)[0]
    s.raw(a, b, *to, colour, 1.8, '')
    s.text(to[0]+(8 if anchor == 'start' else -8), to[1]+8, words, 23, colour, anchor, True)


def sheet():
    s = Sheet(3060, 1990, K)
    s.text(60, 66, '手脚图（左前掌、左后脚）', 36, bold=True)
    s.text(60, 106, '单位厘米，量到毛的外沿，不含爪。前后脚都是五个指头，1 是最里面的一指，5 是最外面的。脚底整片是绒毛，没有肉垫。红色编号和虚线是说明，不是花纹。', 23, SOFT)
    X = (420, 1130, 1880, 2640)
    for row, foot, name in ((900, 'fore', '左前掌'), (1790, 'hind', '左后脚')):
        f = A.FOREFOOT if foot == 'fore' else A.HINDFOOT
        s.view('front', X[0], row)
        g, at = upperside(s, foot, up(foot, 1), 1.7)
        numbers(s, at, 6)
        a, b, c, d = g.bounds
        ruler(s, X[0]-280, row, row-d*K, f'长 {d:.1f}')
        across(s, row+22, X[0]+a*K, X[0]+c*K, f'宽 {c-a:.1f}')
        s.text(X[0], row+96, name+'，从上面看', 26, anchor='middle', bold=True)
        s.text(X[0]+c*K+14, row-d*K*.42, '内侧', 22, SOFT)
        s.view('front', X[1], row)
        g, at, _ = underside(s, foot, up(foot, -1), 1.7, 420)
        numbers(s, at, 4)
        s.text(X[1], row+96, name+'，从下面看', 26, anchor='middle', bold=True)
        s.text(X[1]+g.bounds[0]*K-14, row-d*K*.42, '内侧', 22, SOFT, 'end')
        if foot == 'fore':
            p = up(foot, -1)(np.array([A.FALSE_THUMB[:2]]))[0]
            s.line(edge(blob(p, .5, .85, 0)), BONE, 2.4, '7 5')
        s.view('front', X[2]-(f[0, 0]+f[-1, 0])/2*K, row)
        inner(s, foot)
        s.text(X[2], row+96, name+'，从内侧看', 26, anchor='middle', bold=True)
        if foot == 'fore':
            note(s, (A.FALSE_THUMB[0]-.5, 1.4), (X[2]-330, row-250), '伪拇指的位置', 'end')
            s.view('front', X[3], row)
            thumb, pea = hand(s, up(foot, -1))
            note(s, thumb, (X[3]-190, row+30), '伪拇指', 'end')
            note(s, pea, (X[3]+190, row+30), '豌豆骨', 'start', SOFT)
            s.text(X[3], row+96, '左前掌的骨头，从下面看（示意）', 26, anchor='middle', bold=True)
    x, y = 2290, 1120
    s.text(x, y, '要点', 27, bold=True)
    rows = ['前掌 5 指，后脚 5 趾。没有第六根指头。', '1 指最短，长得靠后、靠内侧，自己有一只爪。', '3、4 指最靠前，2 指稍后，5 指再后一些。',
            '伪拇指是手腕内侧一块加大的小骨头，在 1 指的根部', '后面，没有爪。它被毛盖住，照片里看不出单独的形状，', '建模时不要做成一根指头。',
            '爪是浅米色，弯钩形，平时也露在外面。', '后脚底偏灰，前掌底偏棕；掌心都有一块黄棕色的毛。', '颜色深浅每只不一样，贝果的脚底还没有清楚的画面。']
    for i, t in enumerate(rows):
        s.text(x, y+48+i*42, t, 24)
    for i, (c, t) in enumerate(((WOOL['hind'], '后脚底的灰绒毛'), (WOOL['fore'], '前掌底的灰棕绒毛'), (SPOT['hind'], '掌心的黄棕毛（前掌更暗、更靠后）'), (TOE['hind'], '指头底面的浅色绒毛'), (DARK, '近黑（画浅了，好看清线条）'))):
        s.out.append(f'<rect x="{x}" y="{y+440+i*42}" width="44" height="28" fill="{c}" stroke="{SOFT}" stroke-width="1.2"/>')
        s.text(x+62, y+463+i*42, t, 23)
    s.save('7-paws')


if __name__ == '__main__':
    sheet()
