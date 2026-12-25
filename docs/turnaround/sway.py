"""How the loin, the back and the tail move: a walk from above and from behind, a turn, the range of the tail and the joints a rig needs.
Usage: sway.py   writes 11-sway (svg and png) beside itself. The turns are those of poses.py, the measured points are in sway.json."""
import json
import numpy as np
from scipy.interpolate import PchipInterpolator
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union
import action as C
import panda as A
import earmove
if __name__ == '__main__':                       # the drawings show the ears at rest
    earmove.place()
import poses as P
import sheet as S
from sheet import BLACK, BONE, DARK, INK, PALE, RUST, SOFT, WHITE, Sheet, cut, edge

ABOVE = np.array([[1., 0, 0], [0, -1, 0], [0, 0, -1]])          # seen from above with the nose to the left, the left side of the animal is the lower one
FARBONE, GREEN = C.FARBONE, '#7a8a3a'
MEASURED = json.loads((S.HERE/'sway.json').read_text())


def above(s, b):
    V, w = ABOVE, 2.2*s.k/22+.5
    P2 = V[:2].T
    for n, g in b.legs.items():
        q = b.outline(n, V); s.fill(q, DARK); s.line(edge(q), INK, w*.7)
    C.tail(s, b, V, line=False)
    trunk = P.shadow(b.trunk[C.STUB], V)
    whole = C.soften(unary_union([trunk, P.shadow(b.tail, V)]).buffer(9).buffer(-9), .6)           # the rump runs into the tail without a step
    body = whole
    s.fill(body.difference(P.shadow(b.tail[b.way > 5], V)), RUST)
    s.line(edge(whole), INK, w)
    skull = C.soften(b.outline('head', V), .2)
    s.fill(skull, RUST)
    q = np.array([np.interp(np.linspace(0, len(S.NAPE)-1, 80), np.arange(len(S.NAPE)), S.NAPE[:, i]) for i in range(3)]).T
    q = q[:np.argmax(q[:, 1])+1]                      # pale in front of the line on the nape, as on the turnaround sheet
    at = lambda p: b.head(A.grown(np.asarray(p, float)))@P2
    back = np.r_[at(q*[1, -1, 1])[::-1], at(q)[1:]]
    tip = at([[60, 9, A.HEAD[2]], [60, -9, A.HEAD[2]]])
    s.fill(skull.intersection(Polygon(np.r_[back, at([[q[-1, 0], 12, q[-1, 2]]]), tip, at([[q[-1, 0], -12, q[-1, 2]]])]).buffer(0)), PALE)
    for k in (1, -1):                                # black fur behind the ear
        q = A.LINES['ear_black'][:9]
        x = np.linspace(q[-1, 0], q[0, 0], 40)
        z = np.interp(x, q[::-1, 0], q[::-1, 2])
        near = np.array([max(A.side_of(A.SKULL, a, c, A.HEAD), 4.1+2.4*np.clip((A.HEAD[0]+7.6-a)/5, 0, 1)**1.6) for a, c in zip(x, z)])
        far = np.array([A.side_of(A.SKULL, a, A.HEAD[2]-4.8, A.HEAD) for a in x])+.6
        far = near+(far-near)*np.clip((x-x[0])/2.2, 0, 1)**.6
        s.fill(C.soften(Polygon(np.r_[at(np.c_[x, k*near, z]), at(np.c_[x, k*far, z])[::-1]]).buffer(0), .3).intersection(skull), BLACK)

    def put(g, k, z):
        """A shape of the top view on the nodding head; `z` is its height above the ground in the measure of the head."""
        if g.geom_type != 'Polygon':
            return unary_union([put(h, k, z) for h in g.geoms])
        q = np.array(g.exterior.coords)
        return Polygon(b.head(A.grown(np.c_[q, np.full(len(q), z)]))@P2).buffer(0)
    m = put(S.ahead('top', 'muzzle', A.head('top')), 1, A.HEAD[2]-5.5)
    s.fill(m, WHITE); s.line(cut(edge(m), skull.buffer(-.1)), SOFT, 1)
    s.line(cut(edge(skull), None, trunk), INK, w)
    for k in (1, -1):
        z = A.LINES['ear_band'][:, 2].mean()
        s.fill(put(A.shell('top', k), k, z), BLACK)
        g = unary_union([put(A.band('top', k), k, z), put(S.wisps('top', k), k, A.LINES['ear_tuft'][:, 2].mean())]); s.fill(g, WHITE); s.line(edge(g), INK, w*.6)
    s.fill(put(S.ahead('top', 'nose', A.head('top')), 1, A.HEAD[2]-7.2), INK)


def across(s, b, frame, a, c, colour, wide):
    """A bar from the left to the right joint, longer than the body, to show which way it faces."""
    a, c = a@ABOVE[:2].T, c@ABOVE[:2].T
    d = (c-a)/np.linalg.norm(c-a)*wide
    m = (a+c)/2
    s.line([m-d, m+d], colour, 4.5)


def skeleton(s, b, V, wide=3.4):
    s.line(b.line@V[:2].T, BONE, wide); s.line(b.tailbones()@V[:2].T, BONE, wide)
    for p in b.line[1:-1]:
        s.dot(p@V[:2].T, wide*1.4, hollow=True)
    for w in TAILJOINTS:
        s.dot(np.array([np.interp(w, b.way, b.tail_line[:, i]) for i in range(3)])@V[:2].T, wide*1.4, hollow=True)


TAILJOINTS = (0, 6, 12, 18, 24, 30)


def rear(s, b):
    """The walking animal from behind, painted from the far end to the near one."""
    V, w = P.BACK, 2.2*s.k/22+.5
    P2 = V[:2].T
    shift = -(b.head.new-b.head.old)[1], (b.head.new-b.head.old)[2]
    from shapely import affinity
    for k in (1, -1):
        for g, c in ((A.shell('front', k), BLACK), (A.white('front', k), WHITE)):
            g = affinity.translate(A.resized(g, 'front'), *shift); s.fill(g, c); s.line(edge(g), INK, w*.6)
    q = b.outline('head', V); s.fill(q, PALE); s.line(edge(q), INK, w*.8)
    for n in ('foreR', 'foreL'):
        g = C.soften(b.outline(n, V)); s.fill(g, C.FAR); s.line(edge(g), SOFT, w*.6)
    trunk = P.shadow(b.trunk, V)
    legs = {n: b.outline(n, V) for n in ('hindR', 'hindL')}
    body = C.soften(unary_union([trunk, *legs.values()]).buffer(3).buffer(-3).intersection(box(-99, 14, 99, 99)).union(unary_union([trunk, *legs.values()]).buffer(.7).buffer(-.7)), .5)
    s.fill(body, RUST)
    q = S.curve(S.SEAT, 60)
    seat = np.r_[(q*[-1, 1])[::-1], q[1:]]
    seat = b.pelvis(np.c_[np.full(len(seat), 1.), -seat[:, 0], seat[:, 1]])@P2
    black = body.intersection(Polygon(np.r_[S.curve(np.r_[seat[:1]+[-9, -13], seat[:1]+[-3.2, -3.2], seat[::8], seat[-1:]+[3.2, -3.2], seat[-1:]+[9, -13]], 160), [(24, -1), (-24, -1)]]).buffer(0))
    s.fill(black, DARK)
    s.line(edge(body), INK, w)
    for n in sorted(legs, key=lambda n: -b.legs[n].joints[2][0]):
        s.line(cut(edge(legs[n]), body.buffer(-.3).intersection(box(-99, -1, 99, 13)).intersection(black)), INK, w*.6, opacity=.6)
    C.tail(s, b, V)
    hips = np.array([b.legs[n].joints[0] for n in ('hindL', 'hindR')])@P2
    d = (hips[1]-hips[0])/np.linalg.norm(hips[1]-hips[0])*11.5
    s.line([hips.mean(0)-d, hips.mean(0)+d], '#3d7fc0', 4)
    s.line(b.tailbones()@P2, BONE, 3.2)


def offsets(t):
    """Root and tip of the tail to the right of the middle of the hips, centimetres, taken as in the pictures from behind."""
    b = P.walk(t)
    x0, _, x1, _ = unary_union([b.outline(k, P.BACK) for k in ('trunk', 'hindL', 'hindR')]).intersection(box(-30, 16, 30, 20)).bounds
    return [-np.interp(w, b.way, b.tail_line[:, 1])-(x0+x1)/2 for w in (4, 37)]


def turning():
    """A tight turn to the left, as seen from above: trunk 20 degrees between chest and pelvis, the tail another 30 to 60 further round."""
    yaws = np.array([-10+20*k for k in (0, .6, .95, 1, 1)]+[14, 22])
    make = lambda y: P.Body((P.HIND[0][0], y, P.HIND[0][2]), course=P.WALKTAIL, yaws=yaws, sway=((0, -10), (5, -28), (14, -45), (26, -62), (40, -72)), look=24)
    b = make(-make(0).line[3:6, 1].mean())
    for k, n in ((1, 'L'), (-1, 'R')):
        side = lambda f, p: f(p*[1, k, 1])*[1, 1, 0]+[0, 0, p[2]]
        b.legs['fore'+n], b.legs['hind'+n] = P.fore(b.chest, k, side(b.chest, P.FORE[3])), P.hind(b.pelvis, k, side(b.pelvis, P.HIND[2]))
    return b


def sheet(stem='11-sway'):
    s = Sheet(4240, 3130, 14)
    s.text(60, 66, '腰、背和尾巴怎么动', 36, bold=True)
    s.text(60, 106, '用来定骨骼：从哪里弯、最多弯多少。红线是脊柱和尾巴的骨头，圆点是能转的地方。快慢和毛的甩动留到三维里调。', 23, SOFT)
    y0 = 430
    s.text(60, 170, '从上往下看（头朝左）', 30, bold=True)
    for i, (b, name, say) in enumerate(((P.walk(0.), '左后脚落地', '骨盆左侧往前转 13°，尾根偏左，尾尖偏右'), (P.walk(.5), '右后脚落地', '正好反过来'), (turning(), '急转弯（往左）', '胸口到骨盆弯 20°，尾巴再弯 30–60°：这是视频里见过的较大弯度'))):
        x = 880+i*1390
        s.view('top', x, y0)
        above(s, b)
        s.line([(57, 0), (-37, 0)], INK, 1.5, '12 8')
        skeleton(s, b, ABOVE)
        g = b.legs
        across(s, b, b.pelvis, g['hindL'].joints[0], g['hindR'].joints[0], '#3d7fc0', 11.5)
        m = P.FORE[1]
        across(s, b, b.chest, b.chest(m), b.chest(m*[1, -1, 1]), GREEN, 11.5)
        s.text(x-820, y0+270, name, 26, bold=True); s.text(x-820, y0+306, say, 21, SOFT)
    s.raw(3000, 172, 3060, 172, '#3d7fc0', 5, ''); s.text(3072, 179, '骨盆朝向', 21); s.raw(3230, 172, 3290, 172, GREEN, 5, ''); s.text(3302, 179, '胸口朝向', 21); s.raw(3460, 172, 3520, 172, INK, 1.5, '12 8'); s.text(3532, 179, '行进的中线', 21)

    y1 = 1330
    s.text(60, 830, '走路时从后面看', 30, bold=True); s.text(330, 830, '蓝线连着左右髋关节。尾巴几乎整根一起摆，转折在尾根。', 21, SOFT)
    for i, say in enumerate(('左后脚落地', '右后脚在半空，右边低 3°', '右后脚落地', '左后脚在半空，左边低 3°')):
        x = 330+i*520
        s.k = 14; s.view('front', x, y1)
        rear(s, P.walk((0, .33, .5, .83)[i]))
        s.raw(x-225, y1, x+225, y1, INK, 2, ''); s.raw(x, y1-6, x, y1+22, INK, 2, '')
        s.text(x, y1+50, say, 22, anchor='middle')

    # sideways places of the tail, drawing against pictures
    X, Y, W, H = 2400, 900, 760, 400
    s.text(X-60, 830, '尾巴左右偏多少：图上的曲线和视频里量的点', 27, bold=True)
    ts = np.linspace(0, 1, 33)
    D = np.array([offsets(t) for t in ts])
    at = lambda t, v: (X+t*W, Y+H/2-v/8*H/2)
    for v in (-6, -3, 0, 3, 6):
        s.raw(X, at(0, v)[1], X+W, at(0, v)[1]); s.text(X-10, at(0, v)[1]+6, f'{abs(v)}', 18, SOFT, 'end')
    s.text(X+8, Y+24, '偏右（厘米）', 18, SOFT); s.text(X+8, Y+H-10, '偏左', 18, SOFT)
    for j, (key, c, n) in enumerate((('root', '#3d7fc0', '尾根'), ('tip', BONE, '尾尖'))):
        for t, v in MEASURED[key]:
            if abs(v) < 8:
                p = at(t, v); s.out.append(f'<circle cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="6" fill="{c}" fill-opacity=".45"/>')
        s.out.append('<path d="M'+'L'.join('%.1f %.1f' % at(t, v) for t, v in zip(ts, D[:, j]))+f'" fill="none" stroke="{c}" stroke-width="4"/>')
        s.text(X+W+14, at(1, D[-1, j])[1]+7, n, 22, c, bold=True)
    for t, n in ((0, '左后脚落地'), (.5, '右后脚落地'), (1, '左后脚落地')):
        s.raw(X+t*W, Y, X+t*W, Y+H); s.text(X+t*W, Y+H+28, n, 19, SOFT, 'middle')
    # turns over a stride
    X = 3400
    s.text(X-60, 830, '一步里各段左右转多少度', 27, bold=True)
    T = [P.sideways(t) for t in ts]
    at = lambda t, v: (X+t*W*.88, Y+H/2-v/19*H/2)
    for v in (-15, 0, 15):
        s.raw(X, at(0, v)[1], X+W*.88, at(0, v)[1]); s.text(X-10, at(0, v)[1]+6, f'{abs(v)}°', 18, SOFT, 'end')
    s.text(X+8, Y+H-6, '前端朝右', 18, SOFT); s.text(X+8, Y+16, '前端朝左', 18, SOFT)
    last = []
    for n, c, v in (('骨盆', '#3d7fc0', [k[0][0] for k in T]), ('胸口', GREEN, [k[0][4] for k in T]), ('尾巴', BONE, [k[2][4][1] for k in T])):
        s.out.append('<path d="M'+'L'.join('%.1f %.1f' % at(t, a) for t, a in zip(ts, v))+f'" fill="none" stroke="{c}" stroke-width="4"/>')
        y = at(1, v[-1])[1]
        while any(abs(y-z) < 24 for z in last):
            y += 6
        last.append(y); s.text(X+W*.88+12, y+7, n, 22, c, bold=True)
    for t, n in ((0, '左后脚落地'), (.5, '右后脚落地'), (1, '左后脚落地')):
        s.raw(X+t*W*.88, Y, X+t*W*.88, Y+H); s.text(X+t*W*.88, Y+H+28, n, 19, SOFT, 'middle')

    # up and down
    y2 = 2060
    s.text(60, 1490, '尾巴上下的范围（侧面）', 30, bold=True)
    s.k = 13; s.view('side', 760, y2)
    b = P.idle(); w = 1.8
    b.way, b.tail_line, b.tail = P.tail(b.pelvis, P.WALKTAIL)
    for course in (((0, 188), (8, 180), (24, 180), (40, 184)), ((0, 200), (7, 217), (24, 217), (40, 196))):
        _, line, solid = P.tail(b.pelvis, course)
        g = P.shadow(solid, P.SIDE); s.fill(g, '#efe6da'); s.line(edge(g), SOFT, 1.6, '9 6'); s.line(line@P.SIDE[:2].T, BONE, 2, '9 6')
    C.paint(s, b, 'side')
    skeleton(s, b, P.SIDE)
    s.raw(30, y2, 1420, y2, INK, 2, '')
    s.text(60, y2+46, f'实线是走路图用的：接着背线直着往后，中段比水平线低约 13°，只有尾尖往下垂；最低处离地 {b.tail[..., 2].min():.0f} 厘米。贝果走路时整条低 2–17°。', 21, SOFT)
    s.text(60, y2+78, '虚线：走路时见过的最高和最低。最高是贝果，几乎水平；最低是别的个体慢走，低约 37°。平地上没见到走路时尾巴翘过背的。', 21, SOFT)

    # what a rig needs
    X, Y = 1560, 1490
    s.text(X, Y, '建模时这些地方要能弯', 30, bold=True)
    x = np.array([0, 420, 830, 1210, 1640])+X
    for a, n in zip(x, ('位置', '在哪里（站着，离鼻尖 / 离地）', '走路时左右', '转弯时左右', '依据')):
        s.text(a, Y+48, n, 21, SOFT)
    Y0 = np.array([P.sideways(t)[0] for t in np.linspace(0, 1, 97)])
    R = np.abs(np.diff(Y0, axis=1)).max(0)
    turn_ = np.abs(np.diff([-10+20*k for k in (0, .6, .95, 1, 1)]+[14, 22]))
    way, ax = A.axis()
    root = np.array([P.sideways(t)[2][1][1]-P.sideways(t)[2][0][1] for t in np.linspace(0, 1, 97)])
    place = lambda p: f'{A.NOSE-p[0]:.0f} / {p[2]:.0f} 厘米'
    rows = [('脖子根', place(A.SPINE[6]), f'{R[4]+R[5]:.0f}°', '没有量', '算出来的：让头留在中线上'),
            ('胸和腰交界', place(A.SPINE[4]), f'{R[2]:.0f}°', f'{turn_[2]:.0f}°', '很小；俯拍里肩到背中间基本是直的'),
            ('腰中间', place(A.SPINE[3]), f'{R[1]:.0f}°', f'{turn_[1]:.0f}°', '俯拍：弯集中在后半截'),
            ('腰和骨盆交界', place(A.SPINE[2]), f'{R[0]:.0f}°', f'{turn_[0]:.0f}°', '同上，弯得最多的一节'),
            ('尾巴关节', place(A.ROOT), f'{np.abs(root).max():.0f}°', '18–28°', '走路时最主要的转折；上下 0–40° 也在这里'),
            ('尾巴里面 5 处', '从尾巴关节起每 6 厘米一处', '每处 1–2°', '每处约 8–12°', '走路时几乎不弯，转弯、趴下、抱尾巴时才弯')]
    for i, row in enumerate(rows):
        z = Y+94+i*50
        for j, (a, v) in enumerate(zip(x, row)):
            s.text(a, z, v, 23 if j < 4 else 21, INK if j < 4 else SOFT, bold=j in (0, 2))
        s.raw(X, z+16, 4180, z+16, '#ddd5ca', 1, '')
    z = Y+94+len(rows)*50+30
    s.text(X, z, '骨盆自己：左右转 13°，左右倾斜 3°（悬空的那边低）。所以骨盆要有一根自己的骨头，不能跟腰并成一根。', 23, bold=True)

    # sources
    z += 70
    s.text(X, z, '怎么量的，有多可靠', 27, bold=True)
    for q in ('尾巴左右摆（把握大）：BV1JV411n76R 48.8–50.6 秒，正后方，连着三步，36 帧里 30 帧能量全。量尾根、尾尖离胯部中心多远，按每步 0.54 秒叠起来，三步重复得很好；镜头没有完全对正，平均偏移已扣掉。',
              '骨盆转 13°（把握较大）：两条线索对得上。狗的动作捕捉是 11°；在图纸上试 0、8、12、16°，只有 12–13° 时，从后面看尾根的偏移和视频一样（图上 ±2.5，视频 ±3.1 厘米）。',
              '骨盆倾斜 3°（把握不大）：从后腿黑毛的上沿估，毛会跟着腿动，误差和它本身差不多大；“悬空的那边低”是按一般走路的规律定的。',
              '胸口转 6°（借来的）：小熊猫的画面看不出来，用狗的数值，时间上跟着前腿。',
              '转弯的弯度：BV1DiUazmE3D 13.0–14.1 秒和 27.5–28.7 秒，俯拍，走着转弯。镜头不是正上方，误差约 5°；不是极限，趴着抱尾巴时弯得更多。',
              '尾巴上下：贝果 BV1i4oHBYEip 2、26、29.5、53 秒，BV1h9bz66ERo 47.4 秒；别的个体 BV1JV411n76R 17–18、43–46、58–61 秒。都只用接近正侧面的几帧。左右摆量自的那只不是贝果，走得比图上快（每步 0.54 秒，图上 1.1 秒），慢走时可能摆得小一点。'):
        z += 40
        s.text(X, z, q, 21, SOFT)
    s.h = z+70
    s.save(stem)


if __name__ == '__main__':
    sheet()
