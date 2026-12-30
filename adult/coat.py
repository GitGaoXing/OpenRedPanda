"""What grows where: height, length, direction and colour of the hair at every point of the skin.

The height comes from the size table: hair fills the room between the skin and the outer edge of the coat. The edges between colours are the lines of the
turnaround drawings, looked up at the place where the outer half of a hair is seen. Units are centimetres; on the head `h` is the measure of the head.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
import shape                                           # noqa: F401  (finds the drawings)
import poses as P
import rear
import sheet as D
from shape import A, H, M, Coat, inside, own, step, unit

COLOURS = 'rust', 'maroon', 'black', 'white', 'cream', 'orange', 'pale', 'ring', 'tear', 'sand', 'grey', 'smoke', 'gold', 'russet', 'strand'
WIDER = .25                                             # centimetres added to each side of a dark ring in the hair: seen aslant, bright hairs cover the edges of the dark ones
# The skin under each colour, as shown on a screen.
SHADES_SKIN = [(48, 34, 31), (40, 30, 29), (26, 22, 23), (234, 229, 225), (206, 182, 162), (78, 52, 42), (100, 72, 58), (50, 34, 31), (40, 28, 27), (110, 80, 64), (120, 110, 106), (52, 45, 43), (88, 58, 42), (58, 34, 26), (236, 233, 231)]
# Degrees the hair turns from straight back towards the belly, by the place along the trunk (x). Measured on photograph cq16.
TURN = (0, 8, 14, 21, 34, 44), (8, 20, 39, 46, 50, 46)
# White hairs lie backwards over the black: their roots end this far (cm) in front of the drawn edge.
LAP = .35
M_REAR = np.array([(10.0, -8.40), (9.84, -8.85), (9.52, -9.35), (9.22, -9.95), (9.06, -10.6), (9.0, -11.8)])      # rear edge of the roots of the white of the chin in the open mouth, side view (x, z): the expression sheet, moved forward by the lap
soft = lambda x, width: 1/(1+np.exp(-np.clip(x/width, -30, 30)))


def shadowed(h):
    """How dark the pale fur is below the hollow of the ear: the dark of the hollow runs down along the border with the brown fur and fades out at the waist."""
    y, z = np.abs(h[..., 1]), h[..., 2]
    border = np.interp(z, H['ear_lock'][[9, 10, 11, 12], 2], H['ear_lock'][[9, 10, 11, 12], 1])-.75*np.maximum(z, 0)
    wide = np.interp(z, (-1.35, -.9, 0, .5), (.1, .75, 1.7, 1.95))
    return step((wide+.35-(y-border))/1.5)*np.interp(z, (-1.35, -.75, 0), (0, .55, 1))*step((.9-z)/.5)*step((h[..., 0]-6.3)/.5)


def tangent(a, n):
    return unit(a-np.einsum('ij,ij->i', a, n)[:, None]*n)


def outline(q, n=160):
    """A closed line with `n` even points."""
    q = np.asarray(q, float)
    q = np.r_[q, q[:1]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, q[:, k]) for k in range(q.shape[1])], 1)


def far(p, line):
    """Signed distance to a closed line in the plane for many points: exact near it, 9 elsewhere."""
    lo, hi = line.min(0)-1.5, line.max(0)+1.5
    out = np.full(len(p), 9.)
    i = np.flatnonzero(((p > lo) & (p < hi)).all(1))
    for part in np.array_split(i, max(len(i)//20000, 1)):
        out[part] = inside(p[part], line)
    return out


def hidden(skin, p):
    """How far below the base of the outer coat the skin lies: this much longer is the hair than the part of it that is seen. Points with y >= 0. Not on the head, whose skin lies where that base is."""
    q, h = skin.coat.parts(p, 3.), own(p)
    head = np.minimum(q['skull'][0], q['jaw'][0])+1.
    d = -skin.body(p, True)[0]-.05
    throat = step((1.5-h[:, 0])/2)*step((19-p[:, 2])/2)
    return np.clip(.5*(d+np.sqrt(d*d+.01)), 0, 3.5)*np.where(p[:, 0] > 33, np.maximum(step(head/2.), throat), 1)


class Map:
    """Hair at each vertex of the skin: `depth`, `length`, direction `way`, share of each colour, and `bare` skin."""
    def __init__(self, skin, v, n):
        self.skin, self.v, self.n = skin, v, n
        self.side = s = np.where(v[:, 1] < 0, -1., 1.)
        p, m = v*np.c_[s*0+1, s, s*0+1], n*np.c_[s*0+1, s, s*0+1]         # everything is worked out on the left side
        # The hair of trunk and legs is longer than what one sees of it. All that follows is worked out for the outer coat, whose base lies `deep` above the skin.
        self.deep = hidden(skin, p)
        p = p+self.deep[:, None]*m
        self.p, self.m = p, m
        h = own(p)
        self.h = h
        full = np.clip(-Coat()(p), 0, 4)
        x, y, z = h.T
        E, Y = skin.ear, skin.eye
        # Shares of the parts.
        q = skin.coat.parts(p, 3.)
        near = {k: q[k][0]+t for k, t in dict(trunk=1.8, tail=2.3, fore=1.5, hind=1.5, forefoot=.5, hindfoot=.5).items()}
        near['fore'], near['hind'] = np.minimum(near['fore'], near.pop('forefoot')), np.minimum(near['hind'], near.pop('hindfoot'))
        near['head'] = np.minimum(q['skull'][0], q['jaw'][0])+1.1
        nape = np.interp(z, D.NAPE[::-1, 2]-A.HEAD[2], D.NAPE[::-1, 0]-A.HEAD[0])
        near['head'] = near['head']+.9*np.clip(nape-1.-x, 0, 3)
        for k in ('fore', 'hind'):
            near[k] = near[k]+.5*np.clip(p[:, 2]-14, 0, 9)
        least = np.minimum.reduce(list(near.values()))
        w = {k: np.exp(-(d-least)/.7) for k, d in near.items()}
        total = sum(w.values())
        w = {k: a/total for k, a in w.items()}
        # The ear: every point of the skin on its cup, its rim or in its hollow.
        i = np.flatnonzero(np.linalg.norm(h-E.c, axis=1) < 5.)
        ear, front, rho, deep = np.zeros(len(p)), np.zeros(len(p)), np.full(len(p), 9.), np.zeros(len(p))
        off = np.full(len(p), 9.)                                       # how far a point of the ear lies from its rim
        cup, _ = E.cup(h[i]); hol, _ = E.hollow(h[i]); rim, _ = E.rim(h[i], 9.)
        ear[i] = np.maximum(soft(.10-np.minimum(np.abs(cup), np.abs(hol)), .03), soft(.10-np.abs(rim), .03))
        d_, r_, _ = E.place(h[i])
        off[i] = np.maximum(rim, 0)
        head = np.minimum(q['skull'][0][i], q['jaw'][0][i])/A.SIZE+skin.head_fur(h[i])/A.SIZE
        ear[i] *= soft(head-.10, .05)
        within = soft(-.16-cup, .03)*soft(.5-hol, .05)*soft(d_-.25, .08)                # the floor of the funnel, down to where it is cut into the head
        within = np.maximum(within, soft(m[i]@E.front-.12, .04)*soft(.12-cup, .03)*soft(.85-hol, .05)*soft(d_-.25, .06)*soft(.97-r_, .02))
        ear[i] = np.maximum(ear[i], within)
        front[i], rho[i], deep[i] = np.maximum(soft(.16-hol, .05), within), r_, d_      # inside: on the funnel, or well within the cup
        rimmed = np.zeros(len(p)); rimmed[i] = soft(.13-rim, .04)
        self.rho = rho
        self.ear, self.front, self.rimmed = ear, front*(1-rimmed), rimmed
        gap = np.full(len(p), 9.)                                       # how far a point of the head lies from the ear
        gap[i] = np.minimum(np.abs(cup), rim)
        for k in w:
            w[k] = w[k]*(1-ear)
        self.part = w
        # Over the nape the short, fine, golden fur of the head turns into the long red fur of the back little by little.
        self.nape = step((nape+4.2-x)/5.4)*soft(z+4.5, .8)
        only = w['head']*(1-self.nape)
        self.off = off
        # Directions.
        way = w['trunk'][:, None]*self._trunk(p, m)+w['tail'][:, None]*self._tail(p)+(w['fore']+w['hind'])[:, None]*self._limb(p)+w['head'][:, None]*self._head(h, gap)
        way += ear[:, None]*self._ear(h, m)
        # Where the ear widens into the head below the hollow its foot stands out as far as the fur beside it, so that no depth is left there: the root of the white lock has short hair of its own, which runs out under the lock.
        lock = H['ear_lock'][:7][::-1]
        self.heel = np.interp(z, lock[:, 2], lock[:, 0])-.26-x            # how far a point lies behind the rear edge of the white lock
        round_ = np.exp(-(gap/1.05)**4)*soft(y-5.3, .3)*soft(z+1.7, .3)*soft(.4-z, .3)
        self.foot = foot = round_*soft(-self.heel, .12)
        edge_ = np.interp(z, *H['ear_lock'][[9, 10, 11, 12]][:, [2, 1]].T)
        self.sill = sill = np.exp(-(gap/1.5)**4)*soft(y-edge_+.18*soft(-.55-z, .2), .12)*soft(z+1.75, .3)*soft(.45-z, .3)*soft(.40*soft(6.2-y, .15)-self.heel, .07)*(1-self.rimmed)
        k = np.maximum(foot*(1-ear), sill)[:, None]
        way = way*(1-k)+k*tangent(np.array([[-.05, .80, -.55]]), m)
        # Heights and lengths.
        depth = full.copy()
        length = np.minimum(.5+1.13*depth, .34+3.1*depth)
        depth, length = depth*(1-ear)+ear*(.32*rimmed+(1-rimmed)*(front*.32+(1-front)*.42)), length*(1-ear)+ear*((.72+.12*step((rho-.86)/.14))*rimmed+(1-rimmed)*(front*.95+(1-front)*.75))
        # On the back of the ear the hair gets longer from the rim to the head: together they make the black wedge of the drawing.
        behind = ear*(1-front)*(1-rimmed)*np.clip((off-.5)/1.6, 0, 1)
        depth, length = depth+.45*behind, length+1.35*behind
        # Close behind the rim, and on the rear half of the lower arm, it is short and lies back, so that no black shows from the front.
        near = ear*(1-front)*np.maximum((1-rimmed)*(1-step((off-.8)/1.6)), self._half(h))
        depth, length = depth*(1-.64*near), length*(1-.36*near)
        # The hair of the head is short where it meets the front of an ear, so that the rim stands free.
        trim = w['head']*np.exp(-(np.clip(gap, 0, 9)/.8)**2)*soft(x-7.6, .25)
        depth, length = depth*(1-.72*trim), length*(1-.62*trim)
        depth, length = np.maximum(depth, .34*round_), np.maximum(np.maximum(length, .95*round_), (.85+.45*soft(-self.heel-.45, .2))*sill)
        # Short velvet round the eyes, behind the nose and at the lips.
        lid = np.full(len(p), 9.)
        k = np.flatnonzero(np.linalg.norm(h-Y.mid, axis=1) < 2.)
        lid[k] = Y.edge(h[k])
        self.lid = lid
        k = np.flatnonzero((x > 13) & (z < -5))
        out = np.full(len(p), 9.); out[k] = skin.nose.bare(h[k])
        pad = np.maximum(out, 0)
        self.pad, self.beyond = pad, out-.035                            # hair begins where `beyond` is above 0
        up = np.full(len(p), 9.)
        k = np.flatnonzero((x > 9.) & (z < -6) & (z > -11))
        up[k] = M.above(h[k])
        mouthy = soft(x-10.6, .12)*soft(4.-y, .1)
        lip = np.abs(up)+9*(1-mouthy)
        self.up, self.lip = up, lip
        length = np.minimum(length, .10+.62*np.maximum(lid-.05, 0)+1.1*np.maximum(lid-.35, 0))
        length = np.minimum(length, .10+.55*pad)
        # The hair of the upper lip hangs over the line of the mouth; that of the lower lip is short at its edge.
        beside = step((y-.35)/1.1)
        length = np.minimum(length, np.where(up > 0, .26+.26*beside, .16)+.8*np.maximum(lip-.12, 0))
        muzzle = soft(x-11.4, .3)*soft(-4.6-z, .2)
        length = np.where(muzzle > .5, np.minimum(length, .46+.42*step((y-1.0)/1.2)+1.0*np.maximum(13.6-x, 0)), length)
        depth = np.minimum(depth, .62*length)
        self.over = (up >= 0)*np.exp(-(np.clip(up, 0, 8)/.45)**2)*mouthy          # hair that falls over the mouth
        # The fur lies close on the toes.
        self.toes = np.zeros(len(p))
        for kind, paw_ in skin.paws.items():
            j = np.flatnonzero((p[:, 2] < 4) & (np.abs(p[:, 0]-paw_.b[2][0]) < 5))
            e, _ = paw_(p[j])
            f0 = min(a_[0] for a_ in paw_.a)
            self.toes[j] = np.maximum(self.toes[j], soft(.22-e, .05)*soft(p[j, 0]-f0+.2, .2))
        depth, length = depth*(1-.35*self.toes), length*(1-.52*self.toes)
        # Cheeks and jaw: the ruff is long and stands off.
        depth, length = depth*(1-.30*w['head']*self.nape), length*(1+.10*w['head']*self.nape)
        ruff = w['head']*step((y-3.6)/2)*step((1-z)/3)*step((11.5-x)/2)
        length = length*(1+.35*ruff)
        # Longer hair under the belly, on the lower flank and on the upper arm down to the elbow, so that the arm has no visible root.
        low = np.clip(w['trunk']+.8*w['fore'], 0, 1)*step((22-p[:, 2])/7)*step((p[:, 0]-7)/5)*step((43-p[:, 0])/4)*step((p[:, 2]-7)/4)
        length, depth = length*(1+.45*low), depth*(1+.12*low)
        # The hair of the tail stands off all round like a bottle brush: its dense part, not only its longest tips, fills the drawn outline.
        # It gets so little by little from the hips on, or the tail would look as if it were plugged in.
        brush = (w['trunk']+w['tail'])*step((8-p[:, 0])/17)
        length, depth = length*(1+.22*brush), depth*(1+.26*brush)
        self.length, self.depth = length, np.maximum(depth, .05)
        self.way = tangent(way, m)
        self.free = np.clip(ear*(1-.6*(1-front)), 0, 1)                  # hair that stands straight off the skin instead of following it
        self.calm = np.clip(1-.35*ear-.35*only-.40*w['head'], .2, 1)
        self.gather = 1-.35*ear*front-.15*ear*rimmed-.22*only
        self.fine = 1+1.1*only+2*ear*np.maximum(front, rimmed)
        self.mixed = 1-.6*ear-.3*only
        self.uneven = 1+.2*only
        self.ragged = 1-.35*only-.2*ear*(1-rimmed)+.9*ear*rimmed-.10*brush
        # Bare skin: nose, edges of the lids, lips, lining of the mouth.
        pit = np.zeros(len(p)); k = np.flatnonzero((x > 13) & (z < -5)); pit[k] = np.clip(-(skin.nose(h[k])+.012)/.03, 0, 1)
        hole = np.full(len(p), 9.)                                       # around the nostrils no sheen
        for u_, w_ in zip(skin.nostril, skin.nostril[1:]):
            g_ = w_[:3]-u_[:3]; j = np.flatnonzero((x > 13) & (z < -5))
            t_ = np.clip((h[j]-u_[:3])@g_/(g_@g_), 0, 1)
            hole[j] = np.minimum(hole[j], np.linalg.norm(h[j]-u_[:3]-t_[:, None]*g_, axis=1)-1.3*(u_[3]+(w_[3]-u_[3])*t_))
        pit = np.maximum(pit, soft(.12-hole, .02))
        self.nose = soft(.05-pad, .012)*(1-pit)*(1-soft(.11-np.abs(h[:, 1]), .025)*soft(-6.8-z, .06))
        self.dark = np.maximum.reduce([soft(.07-pad, .012), soft(.13-lid, .03), soft(.09-lip, .02)*(.9-.25*step((y-.5)/1.2))])
        inner = (np.abs(up) < .30) & (x > 8.) & (np.maximum(-q['skull'][0], -q['jaw'][0]) > skin.head_fur(h)+.10)        # the skin that turns in between the lips
        self.bare = (lid < .06) | ((lip < .06) & (up < 9)) | inner
        q_ = (h-Y.mid)@Y.m.T
        round_ = np.arctan2(q_[:, 2], q_[:, 1])                           # 0 at the outer corner, -90 degrees below
        self.wet = np.exp(-((lid-.015)/.045)**2)*np.exp(-((round_+1.05)/.85)**2)*(q_[:, 0] > -.5)*(lid < 5)
        self.rings = w['tail'] > .5                                      # here the colour goes by the place along the tail, not by the hair
        shown = p+.55*length[:, None]*self.way+.7*self.depth[:, None]*m
        self.colour = self._colours(shown, p, m)
        # The white of cheek and brow: longer, coarser hairs in locks, each with its own point over the red.
        coarse = self.colour[:, COLOURS.index('strand')]
        self.length, self.depth = self.length*(1+.22*coarse*soft(y-3.4, .3)), self.depth*(1+.12*coarse)
        self.length, self.depth = self.length*(1-.3*self.flat)+.48*self.hang, self.depth*(1-.6*self.flat)+.46*self.hang
        self.gather, self.uneven, self.fine = self.gather+.18*coarse, self.uneven+.5*coarse, self.fine-.35*coarse
        over = w['head']*np.exp(-((y-2.7)/.9)**2-((z+3.74)/.36)**2)*(x > 9)
        self.length, self.depth = self.length*(1+.45*over), self.depth*(1+.10*over)
        self.fine = self.fine+.2*w['head']*self.colour[:, COLOURS.index('white')]
        self.way = self.way*np.c_[s*0+1, s, s*0+1]                      # back to the side it belongs to

    # ------------------------------------------------------------ directions
    @staticmethod
    def _trunk(p, n):
        """Back from the head and down the flank."""
        x, y = p[:, 0], p[:, 1]
        t = A.dense(A.TRUNK)
        slope = np.gradient((t[:, 1]+t[:, 2])/2, t[:, 0])
        k = np.interp(x, t[:, 0], slope)
        axis = unit(np.c_[-np.ones(len(x)), 0*x, -k])
        back_ = tangent(axis, n)
        down = np.cross(n, back_)
        down *= np.where(down[:, 2]-.6*down[:, 1]*np.maximum(n[:, 2], 0) > 0, -1, 1)[:, None]
        a = np.radians(np.interp(x, *TURN))*np.tanh(y/1.8)*np.clip(1.5+1.5*n[:, 2], 0, 1)
        a = a*(1-.85*step((x-25)/11)*np.exp(-(y/7.5)**2))                  # behind the nape the hair of the back still runs straight on from the head and fans out little by little
        return np.cos(a)[:, None]*back_+np.sin(a)[:, None]*down

    @staticmethod
    def _tail(p):
        s, a = A.axis()
        i = np.array([np.abs(a[:, 0]-v).argmin() for v in np.linspace(-34, 6, 401)])
        d = unit(np.gradient(a, axis=0))
        return d[i[np.clip(((p[:, 0]+34)/.1).astype(int), 0, 400)]]

    @staticmethod
    def _limb(p):
        out = np.zeros_like(p)
        for chain in (P.FORE, P.HIND):
            q = np.asarray(chain, float)
            total, way = np.zeros(len(p)), np.zeros_like(p)
            for a, b in zip(q, q[1:]):
                d = b-a
                t = np.clip((p-a)@d/(d@d), 0, 1)[:, None]
                r = np.linalg.norm(p-a-t*d, axis=1)
                k = np.exp(-r/.7)
                way += k[:, None]*unit(d); total += k
            out += way
        return unit(out+[-.12, 0, -.25])

    def _head(self, h, gap):
        """Away from the nose, down over the cheeks and round the eyes; before an ear it parts and runs past it."""
        x, y, z = h.T
        way = unit(h-[13.2, 0, -6.6])
        low = np.clip((y-2.5)/2, 0, 1)*np.clip((0-z)/2, 0, 1)
        way = way-.32*low[:, None]*[0, 0, 1.]
        # The white fur on the lips runs back and down.
        lips = soft(x-11.2, .3)*soft(-5.6-z, .3)
        way = way+lips[:, None]*[-.5, .15, -.35]
        up = np.full(len(h), 9.); k = np.flatnonzero((x > 9.) & (z < -6) & (z > -11)); up[k] = M.above(h[k])
        way = way+(1.6*lips*np.exp(-(np.clip(up, 0, 8)/.5)**2)*(up >= 0))[:, None]*[-.05, .12, -1.]
        r = h-self.skin.eye.c
        d = np.linalg.norm(r, axis=1)
        way = way+(3.*np.exp(-np.maximum(d-.8, 0)/.35))[:, None]*r/d[:, None]
        # From the ear to the temple one sweep: out and down along the lower edge of the ear, as the arrows of the review show.
        k = np.exp(-(np.clip(gap, 0, 9)/1.6)**2)*soft(y-5., .4)*soft(1.0-z, .4)*soft(x-6., .5)
        a = np.radians(D.fall(z+A.HEAD[2])*(1-.65*shadowed(h)))
        way = way*(1-.8*k[:, None])+.8*k[:, None]*np.c_[-.55*np.ones(len(x)), np.cos(a), -np.sin(a)]
        # The black strip behind the lock lies back under the black of the neck.
        k = soft(-.12-(h-self.skin.ear.c)@self.skin.ear.front, .14)*soft(y-5.3, .2)*soft(z+1.8, .35)*soft(2.-z, .4)
        way = way*(1-k[:, None])+k[:, None]*[-1., -.10, -.30]
        k = np.exp(-((y-2.85)/1.15)**2-((z+3.72)/.46)**2)*soft(x-8., .5)
        k = np.clip(1.5*k, 0, 1)[:, None]
        way = unit(way)*(1-k)+k*unit(np.array([-.50, 1., -.24]))
        return unit(way)

    def _half(self, h):
        """Rear half of the lower arm of the ear."""
        p = self.skin.ear.p[30:]
        o = np.argsort(p[:, 2])
        return soft(np.interp(h[:, 2], p[o, 2], p[o, 0])-.32-h[:, 0], .06)*step((2.4-h[:, 2])/1.2)*(h[:, 1] > 5.8)

    def _ear(self, h, n):
        E = self.skin.ear
        i = np.flatnonzero(self.ear > .003)
        out = np.zeros_like(h)
        q = (h[i]-E.c)@E.m.T
        r = unit(np.c_[0*q[:, 0], q[:, 1:]])@E.m
        # Rim: out over the edge. Hollow, and the side of the rim towards it: from the crown across and nearly level, so that it leans in over the
        # hollow beside the crown and out over the rim on the far side. Back: from the head up to the rim.
        s = step((self.rho[i]-.80)/.16)[:, None]
        a = np.radians(6.)
        across = np.cos(a)*E.m[1]+np.sin(a)*E.m[2]+.45*E.front+.18*(r-np.minimum(r@E.m[2], 0)[:, None]*E.m[2])
        rim = s*(r+.25*E.front)+(1-s)*unit(across)
        rise = -E.front+.10*r-[0, 0, .30]
        lies = 1-step((self.off[i]-.8)/2.)[:, None]
        rise = rise-lies*[0, 0, .60]
        f, m = self.front[i][:, None], self.rimmed[i][:, None]
        fall_ = np.radians(D.fall(h[i, 2]+A.HEAD[2])*(1-.65*shadowed(h[i])))
        arm = step((1.9-h[i, 2])/1.6)[:, None]*(h[i, 1] > 5.8)[:, None]            # down the long arm the hair turns into that of the lock
        rim = unit(rim)*(1-arm)+arm*np.c_[.15+0*fall_, np.cos(fall_), -np.sin(fall_)]
        half = self._half(h[i])[:, None]*(1-f)
        rim = rim*(1-half)+half*(-E.front-[0, .30, .30])
        out[i] = unit(m*rim+(1-m)*(f*across+(1-f)*rise))
        return out

    # ------------------------------------------------------------ colours
    def _colours(self, p, root, n):
        w = self.part
        c = {k: np.zeros(len(p)) for k in COLOURS}
        self._body(c, p, root, n, w['trunk']+w['fore']+w['hind'])
        self._ring(c, p, w['tail'])
        self._face(c, p, root, w['head'])
        E, i = self.skin.ear, self.ear > .003
        # Ear: a cream rim, the hollow dark towards its middle, black behind.
        h = own(root)
        s, r, _ = E.place(h)
        k = self.ear
        f, m = self.front, self.rimmed
        q = (h-E.c)@E.m.T
        low = E.p[0][2]+(E.p[-1][2]-E.p[0][2])*np.clip((h[:, 1]-E.p[0][1])/(E.p[-1][1]-E.p[0][1]), 0, 1)     # height of the lower lip of the ear
        under = soft(low+.25-h[:, 2], .08)*soft(q[:, 0]+1.5, .15)
        notch = under*(1-f)*soft(6.35-h[:, 1], .25)*soft(q[:, 0]+.45, .15)       # at the inner corner the fur is brown, in front only: behind, the ear is black
        # The hollow is darkest low on its inner side and turns by way of grey brown and beige into the rim.
        u = q[:, 1:]/(np.linalg.norm(q[:, 1:], axis=1)[:, None]+1e-9)*np.clip(r, 0, 1.2)[:, None]
        d = np.hypot(u[:, 0]+.26, (u[:, 1]-.06)*np.where(u[:, 1] > .06, 1, .42))/1.02
        shade = lambda *v: f*np.interp(d, (0, .34, .62, .86, 1), v)
        far_ = 1-.85*under
        hollow = dict(smoke=shade(.38, .40, .34, .12, 0), black=shade(.08, .06, .02, 0, 0), grey=shade(.54, .52, .54, .40, .14), cream=shade(0, .01, .04, .18, .30))
        # Where its floor climbs out to the brown fur between the feet of the ear it stays dark, with a few pale hairs.
        foot = soft(-.05-u[:, 1], .25)*soft(.30-u[:, 0], .25)
        for name, share in (('grey', .60), ('smoke', .80), ('cream', .30)):
            less = hollow[name]*(1-share)*foot
            hollow[name], hollow['black'] = hollow[name]-less, hollow['black']+less
        less = foot*np.clip(f-sum(hollow.values()), 0, 1)*.8
        hollow['smoke'] = hollow['smoke']+less
        pale = np.clip(m+f-sum(hollow.values()), 0, 1)
        # From behind, the pale rim is a band about a centimetre wide; below the hollow it runs on into the white lock.
        band = np.clip(1-m-f, 0, 1)*soft(.22+.22*step((h[:, 2]-2.2)/.8)-self.off, .08)
        black = np.clip(1-m-f, 0, 1)-band
        notch = notch*(1-m)
        black, band = np.minimum(black, np.clip(1-m-f, 0, 1)-band), band*(1-notch)
        c['russet'] += k*notch*.6; c['gold'] += k*notch*.4
        pale = pale+band
        # Seen from the side the lower arm is no wider than the lock that goes on from it: its rear half belongs to the black back.
        rear_ = (1-f)*self._half(h)
        black, pale = black+pale*rear_, pale*(1-rear_)
        lee = pale*m*(1-step((self.rho-.78)/.26))                          # the inner side of the rim is creamy: it passes into the hollow without an edge
        # Below the hollow its dark goes on down the inner side of the lower arm.
        low_ = shadowed(h)*(1-f)*pale*.85
        pale, lee, black = pale-low_, lee*(1-.92*shadowed(h)), black+.14*low_
        c['grey'] += k*.52*low_; c['smoke'] += k*.34*low_
        for name, share in (*hollow.items(), ('black', black), ('cream', .24*pale+.18*lee), ('grey', .30*lee), ('smoke', .08*lee), ('white', .76*pale-.56*lee)):
            c[name] += k*share
        out = np.maximum(np.stack([c[k] for k in COLOURS], 1), 0)
        out = out/np.maximum(out.sum(1), 1e-9)[:, None]
        dark = np.clip(np.maximum(1.25*shadowed(self.h), step((self.heel+.35)/.5)), 0, 1)*step((self.h[:, 2]+1.45)/.75); mid = 4*dark*(1-dark)            # the same dark as in the lock, next to the brown fur
        own_ = np.zeros_like(out)
        for k, share in (('smoke', dark*(1-.5*mid)), ('grey', .5*mid*dark+.35*mid*(1-dark)), ('white', (1-dark)*(1-.35*mid)*.75), ('cream', (1-dark)*(1-.35*mid)*.25)):
            own_[:, COLOURS.index(k)] += share
        return out*(1-self.sill[:, None])+own_*self.sill[:, None]

    @staticmethod
    def border(p):
        """Height above the line between red and black on trunk and rump."""
        x, y, z = p.T
        b = np.array(D.curve(D.BORDER, 120))[::-1]
        line = np.interp(x, b[:, 0], b[:, 1])
        seat = np.interp(y, *np.array(D.SEAT).T)
        k = step((5.5-x)/5)
        line = line*(1-k)+np.minimum(seat, line+.4)*k
        return z-line

    def _body(self, c, p, root, n, w):
        x, y, z = p.T
        above = self.border(p+(.30*self.depth*step((-n[:, 2]-.1)/.5))[:, None]*n)              # under the belly the border is counted at the very edge of the coat
        red = np.maximum(soft(above, .30), soft(1.2-x, .3)*soft(z-15.4, .3))         # the tail is red from below as well
        # The legs are black up to the border; the inner side of the legs and the belly too.
        dusk = np.clip(.75*np.exp(-np.maximum(above, 0)/1.1)+.35*soft(x-38.5, 1.2)*soft(24-z, 1.), 0, 1)
        back_ = (.16*soft(z-28, 1.)+.42*np.exp(-(y/2.6)**2)*soft(n[:, 2]-.3, .15))*soft(40-x, 1.5)*soft(x-2, 1.5)       # dark tips along the spine: photograph bgspine
        foot = {}
        sole = np.zeros(len(p))
        for kind in ('fore', 'hind'):
            f = A.FOREFOOT if kind == 'fore' else A.HINDFOOT
            on = soft(root[:, 0]-f[0, 0]+.5, .2)*soft(f[-1, 0]+1.6-root[:, 0], .2)*soft(-n[:, 2]-.55, .08)*soft(1.1-root[:, 2], .1)
            sole = np.maximum(sole, on)
            foot[kind] = on
        body = w*(1-sole)
        c['black'] += body*(1-red)
        c['maroon'] += body*red*np.clip(dusk+back_*.5, 0, 1)
        rest = body*red*(1-np.clip(dusk+back_*.5, 0, 1))
        c['rust'] += rest*.65
        c['orange'] += rest*.21
        c['russet'] += rest*.14
        # Tops of the toes: short hair with a brown shine, so that the grooves between them show.
        on = w*(1-sole)*self.toes*soft(root[:, 2]-.9, .15)
        for k in c:
            c[k] *= 1-.45*on
        c['smoke'] += .25*on; c['maroon'] += .20*on
        # Soles: wool without pads, grey behind and brown in front, a tan spot behind the toes, paler toes.
        for kind, wool, tips in (('fore', dict(smoke=.42, sand=.28, grey=.18, russet=.12), dict(sand=.45, cream=.25, smoke=.30)), ('hind', dict(grey=.45, cream=.38, smoke=.17), dict(cream=.60, sand=.20, grey=.20))):
            f = A.FOREFOOT if kind == 'fore' else A.HINDFOOT
            x0, y0 = f[-1, 0]-(5.4 if kind == 'fore' else 4.25), f[-3, 2]
            spot = soft(1-np.hypot((root[:, 0]-x0)/1.2, (root[:, 1]-y0)/1.35), .12)
            mid, half = ((37.2, 4.35), (2.75, 2.45)) if kind == 'fore' else ((7.4, 4.25), (3.35, 2.3))
            edge = soft((((root[:, :2]-mid)/half)**4).sum(1)**.25-1, .06)
            toe = np.zeros(len(p))                      # below each toe a paler spot, with dark wool between
            for a_, b_, r_ in zip(self.skin.paws[kind].a, self.skin.paws[kind].b, self.skin.paws[kind].r):
                g_ = unit((b_-a_)*[1, 1, 0])
                e = root-(b_-.35*r_*g_)
                toe = np.maximum(toe, soft(1-np.hypot(e@g_/(1.25*r_), e@np.cross([0, 0, 1], g_)/(.85*r_)), .12))
            a = w*foot[kind]
            c['black'] += a*edge*(1-toe)
            for k, share in tips.items():
                c[k] += a*edge*toe*share
            for k, share in wool.items():
                c[k] += a*(1-edge)*(1-spot)*share
            c['sand'] += a*(1-edge)*spot*.75; c['orange'] += a*(1-edge)*spot*.25

    @staticmethod
    def along(p):
        """Way along the tail from the place where its axis begins."""
        s, a = A.axis()
        d = unit(a[-1]-a[-9])
        a = np.vstack([a, a[-1]+d*np.linspace(.1, 5, 40)[:, None]]); s = np.r_[s, s[-1]+np.linspace(.1, 5, 40)]
        from scipy.spatial import cKDTree
        return s[cKDTree(a[:, [0, 2]]).query(p[:, [0, 2]], workers=8)[1]]

    @staticmethod
    def banded(t):
        """Share of a dark ring and of the dark tip at places along the tail."""
        ring = np.zeros(np.shape(t))
        for at, much in D.TAILRINGS:
            ring = np.maximum(ring, much**.5*soft(D.RINGWIDE/2+WIDER-np.abs(t-at), .13))
        tip = step((t-D.DUSK[0]+.6)/(D.DUSK[1]-D.DUSK[0]+1.2))
        return ring*(1-tip), tip

    def _ring(self, c, p, w):
        t = self.along(p)
        ring = np.zeros(len(p))
        for at, much in D.TAILRINGS:
            ring = np.maximum(ring, much**.6*soft(D.RINGWIDE/2-np.abs(t-at), .16))
        tip = step((t-D.DUSK[0]+.6)/(D.DUSK[1]-D.DUSK[0]+1.2))
        root_ = 1-step((t-2.)/4.5)
        light = np.maximum((1-ring)*(1-tip), .02)
        for k, share in (('ring', ring*(1-tip)*.62), ('maroon', ring*(1-tip)*.38), ('black', tip**1.3*.72), ('maroon', tip-tip**1.3*.72),
                         ('rust', light*root_*.85), ('orange', light*(root_*.15+(1-root_)*.42)), ('pale', light*(1-root_)*.44), ('sand', light*(1-root_)*.14)):
            c[k] += w*share

    def _face(self, c, p, root, w):
        h, r = own(p), own(root)
        x, y, z = h.T
        front = np.c_[y, z]
        some = w > .003
        def zone(key, width=.08, more=0.):
            d = np.full(len(p), 9.)
            d[some] = far(front[some], outline(H[key][:, 1:]))
            return soft(more-d, width)
        up = self.up
        q = np.r_[H['cheek'][:, [0, 2]]]
        ragged = .10+.24*step((y-4.2)/2.)                                 # towards the ruff the white frays into the red
        cheek = zone('cheek', ragged, .12+.10*step((y-4.6)/1.6))*soft(12.6-x, .2)
        side = np.full(len(p), 9.); side[some] = far(np.c_[x, z][some], outline(q))
        cheek = np.maximum(cheek, soft(-side, .22)*soft(y-4.4, .15))
        cheek = np.minimum(cheek, soft(.6-side, .15))
        lipz = np.where(np.abs(up) < 8, r[:, 2]-up, -8.4)
        muzzle = zone('muzzle', .07+.07*step((-5.6-z)/.9), .05)*soft(x-9.6, .2)
        muzzle = np.maximum(muzzle, soft(r[:, 0]-13.2, .1)*soft(-5.2-r[:, 2], .15))
        # Chin: white in front and at the sides, a V of near black between the branches of the jaw; its thin edge is rust.
        t = np.array(D.THROAT)
        t[:, 0] -= A.HEAD[0]
        o = np.argsort(t[:, 1])
        v = r[:, 0]-np.interp(r[:, 1], t[o, 1], t[o, 0])
        below = soft(-7.9-r[:, 2], .15)
        V = np.vstack([D.UNDERCHIN[:, ::-1]-[0, A.HEAD[0]-LAP], [(2.4, 9.8), (3.2, 9.6)]])          # how far back the white of the chin runs, by the distance from the middle: the V of the view from below
        chin = soft(r[:, 0]-np.interp(r[:, 1], *V.T), .15)*soft(lipz-r[:, 2]+.05, .08)*soft(3.3-r[:, 1], .2)
        # Beside the lip it begins in the corner of the mouth, and its rear edge runs down from there close behind the lip: the expression sheet, mouth shut and open.
        j_ = np.flatnonzero((r[:, 0] > 7) & (r[:, 1] > .9) & (np.abs(up) < 8) & (up < .3))
        far_ = M.follow(r[j_], M.FULL)
        side_ = np.zeros(len(p)); side_[j_] = soft(far_[:, 0]-np.interp(-far_[:, 2], -M_REAR[:, 1], M_REAR[:, 0]), .10)*soft(-up[j_]+.02, .06)*soft(-7.7-r[j_, 2], .15)*soft(r[j_, 0]-np.interp(r[j_, 1], *V.T), .15)
        beside = soft(r[:, 1]-1.55, .12)*(np.abs(up) < 8)
        chin = chin*(1-beside)+side_*beside
        edge = np.exp(-((r[:, 0]-np.interp(r[:, 1], *V.T)+.25)/.22)**2)*below*soft(3.-r[:, 1], .2)*(1-chin)
        brow = zone('brow', .055, .06)*soft(self.lid-.205, .03)              # between eye and brow a strip of brown fur, the lid when the eye shuts
        tear = np.maximum(zone('tear', .08, .06)*soft(x-8.4, .2), 0)*(1-muzzle)
        cheek = cheek*(1-tear*.9)*(1-.10*step((y-4.4)/1.8))
        lid = zone('lid', .10, .04)
        # Over the outer half of the eye a straight patch, brown inside and white outside, with brown fur between it and the eye, the brow and the cheek.
        fawn = zone('fawn', .10)*(1-brow)*soft(self.lid-.24, .05)*np.interp(y, (1.8, 2.3, 2.75, 3.4), (.12, .48, .90, .80))
        socket = np.exp(-(np.maximum(self.lid, 0)/(.185-.03*step((z+3.6)/.6)))**3)          # the dark rim of the eye is narrow above and wide below
        # Under the head everything behind the edge of the jaw is black.
        throat = below*soft(-v, .18)*(1-chin)
        throat = np.maximum(throat, below*soft(np.interp(r[:, 1], *V.T)-.26-r[:, 0], .10)*soft(2.3-r[:, 1], .2)*(1-chin))         # and between the white sides of the chin, up to the point of the V
        g = np.array(D.curve(D.BORDER, 120))[::-1]
        low = soft(np.interp(p[:, 0], g[:, 0], g[:, 1])-p[:, 2], .25)*soft(46.5-p[:, 0], .5)
        throat = np.maximum(throat, low)
        ear = rear.black(r*1.).astype(float)
        E = self.skin.ear
        ear = np.maximum(ear, 0)*soft(-(r-E.c)@E.front-.75, .12)         # only behind the ear
        off = (r-E.c)@E.front
        within = np.interp(z, *H['ear_lock'][[9, 10, 11, 12]][:, [2, 1]].T)            # the border of the lock with the brown fur: nothing black on the side of the face
        ear = np.maximum(ear, soft(y-np.maximum(within, 5.3)-.12, .10)*soft(z+1.5, .35)*soft(.7-z, .3)*soft(-.12-off, .14)*soft(off+1.3, .3))         # and behind the front edge of the white lock: a narrow strip of it shows from the side once the ear turns outwards
        heel = self.heel                                                 # that edge is where the black begins, no brown between them
        ear = np.maximum(ear, soft(heel, .06)*soft(z+1.35, .2)*soft(.7-z, .3)*soft(y-np.maximum(within, 5.3)+.10, .10)*soft(off+1.3, .3))
        ear = np.maximum(ear, step(self.ear/.3)*(1-self.front)*soft(-.15-off, .12)*soft(y-5.7, .25))           # where the ear passes into the head behind the rim: black on both sides of the seam, or it shows brown there
        self.behind = ear
        ends = 1-soft(9.35-r[:, 0], .10)*soft(-7.6-r[:, 2], .10)            # behind the corner of the mouth the white of the muzzle ends: no patch of it on the black of the throat
        white = np.maximum.reduce([muzzle*ends, chin*ends, brow, cheek])*(1-socket)
        d_ = np.full(len(p), 9.); d_[some] = far(np.c_[r[:, 1], r[:, 2]][some], outline(H['underlip'][:, 1:]))
        lip = np.maximum(soft(.0-d_, .03), .95*soft(.36-r[:, 1], .10)*soft(.17+.17*np.exp(-(r[:, 1]/.20)**2)+up, .06))*soft(.03-up, .05)*soft(x-10.5, .2)*soft(up+.24+.15*np.exp(-(r[:, 1]/.20)**2), .05)               # the dark edge of the lower lip
        lip = lip*(1-.95*step((r[:, 1]-.12)/.75))                        # dark only below the nose: towards the corners it fades into the white
        seam = np.exp(-(r[:, 1]/.07)**2)*soft(-7.6-r[:, 2], .08)*soft(up-.02, .05)*soft(r[:, 0]-13.4, .1)
        rows = np.exp(-(((r[:, 2]+6.95+.10*(13.4-r[:, 0]))/.38+.5) % 1-.5)**2/.03)*np.exp(-((((13.5-r[:, 0])/.42) % 1)-.5)**2/.035)
        rows = rows*soft(r[:, 1]-1.1, .1)*soft(-6.7-r[:, 2], .1)*soft(r[:, 2]+8.3, .1)*soft(r[:, 0]-11.8, .1)*(up > .1)
        lip = np.maximum(lip, .8*seam)
        white = white*(1-.9*lip)
        # Under the ear the head itself is white too, so that ear and lock are one strip.
        strip = zone('ear_lock', .10, -.30)*soft(x-7.05, .15)*soft(z+1.7, .25)
        strip = np.maximum(strip, self.foot*soft(self.h[:, 1]-np.interp(self.h[:, 2], *H['ear_lock'][[9, 10, 11, 12]][:, [2, 1]].T)-.42+.62*soft(-.25-self.h[:, 2], .2), .08)*soft(self.h[:, 2]+1.35, .1))*soft(-heel, .06)          # no farther back than the rim above it: the sheet of the front alone would paint the rear of the foot of the ear as well
        strip = step((strip-.2)/.6)                                     # no faint fringe: a lock takes one colour, and would stand white in the black
        white = np.maximum(white, .95*strip*(1-shadowed(np.c_[r[:, 0], y, z])))
        above_nose = .50*np.exp(-(self.pad/.24)**2)*soft(r[:, 2]+6.3, .12)*np.exp(-(r[:, 1]/.75)**4)       # short dark hair runs up from the nose into the white
        white = white*(1-above_nose)
        # The white at the sides of the chin hangs lower than the black between them.
        self.hang, self.flat = chin*soft(-8.5-r[:, 2], .15)*soft(r[:, 0]-11.7, .5)*soft(2.5-r[:, 1], .3), (1-chin)*below*soft(1.5-r[:, 1], .3)*soft(r[:, 0]-10.2, .8)
        coarse = white*soft(np.maximum(cheek, brow)-np.maximum.reduce([muzzle, chin, strip]), .08)
        rest = 1-white
        black = rest*np.maximum.reduce([throat, .75*socket, ear*.97, np.minimum(2.*lip, .90)*(lip > .04), .45*above_nose])
        ashy = np.minimum(rest-black, .55*above_nose)
        rest = rest-black-ashy
        a_, b_ = .93*(y-2.0)-.37*(z+5.12), .37*(y-2.0)+.93*(z+5.12)
        inner = np.maximum(np.exp(-((a_/1.0)**2+(b_/.40)**2)**1.3), np.exp(-(((y-1.52)/.34)**2+((z+4.72)/.42)**2)**1.3))*soft(x-9, .3)
        dusk = .72*rest*(1-tear)*inner          # darkest below the inner corner of the eye
        streak = rest*np.maximum(tear, .8*socket)
        black = black+streak*.60*inner+.8*dusk; dim = streak*.26*inner+.2*dusk; rest = rest-dusk*(1-np.maximum(tear, .8*socket)); streak = streak*(1-.86*inner)
        rest = rest-streak
        fold = rest*lid; rest = rest-fold
        light = rest*fawn; rest = rest-light
        # The mask, by the colours measured on photograph bg31: golden brown on forehead and temples, dark on the crown and at the sides of the cheeks.
        back_ = rest*self.nape; rest = rest-back_                        # towards the back the colours of the trunk
        crown = soft(z-2.3+.55*np.sin(1.15*y+.7)+.45*np.sin(2.3*x+1.7*y), 1.9)          # so wide and uneven that no line shows across the head
        side = np.maximum(soft(y-5.5, .6)*soft(-.6-z, .8), soft(6.6-x, .9)*soft(1.-z, 1.))*(1-crown)
        nose = np.exp(-(y/.9)**2)*soft(-1.6-z, .7)
        gold = np.clip((1-crown)*(1-side), 0, 1)
        pale = np.exp(-(y/3.4)**2)*soft(z+4.2, .4)*soft(3.-z, .8)          # the middle of the forehead is the lightest part of the red
        for k, share in (('strand', coarse), ('white', (white-coarse)*(.93-.14*rows)), ('cream', (white-coarse)*.07), ('smoke', white*.09*rows+.35*ashy+dim), ('grey', white*.05*rows+.65*ashy), ('black', black),
                         ('tear', .22*streak+.1*edge*rest), ('russet', .38*streak), ('rust', .30*streak), ('gold', .10*streak),
                         ('orange', .4*fold), ('russet', .6*fold), ('strand', .80*light), ('sand', .20*light),
                         ('rust', back_*.68), ('orange', back_*.13), ('russet', back_*.13), ('maroon', back_*.06),
                         ('gold', rest*gold*(.46+.16*nose)*(1+.45*pale)), ('orange', rest*gold*.10*pale), ('rust', rest*gold*(.34-.12*nose)*(1-.55*pale)), ('russet', rest*gold*(.20-.04*nose)*(1-.75*pale)),
                         ('russet', rest*crown*.50), ('rust', rest*crown*.24), ('gold', rest*crown*.16), ('maroon', rest*crown*.10),
                         ('maroon', rest*side*.48), ('russet', rest*side*.32), ('rust', rest*side*.16), ('gold', rest*side*.04)):
            c[k] += w*share
