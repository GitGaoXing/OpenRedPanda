"""A closed quad mesh on the zero level of a distance function, by surface nets. Fine cells are evaluated only near the surface."""
import numpy as np

CORNERS = np.array([(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def mixed(d):
    """Cells, as the flat index of their first node, whose corners lie on both sides of the surface."""
    inside = d < 0
    count = sum(inside[i:d.shape[0]-1+i, j:d.shape[1]-1+j, k:d.shape[2]-1+k].view('i1') for i, j, k in CORNERS)
    cells = np.argwhere((count > 0) & (count < 8))
    return cells@np.array([d.shape[1]*d.shape[2], d.shape[2], 1])


def untangle(d, fill, cells):
    """Fill grid nodes until no cell holds two separate sheets, which one vertex per cell would glue together.

    Returns `cells` with the ones added that the filling has brought to the surface.
    """
    strides = np.array([d.shape[1]*d.shape[2], d.shape[2], 1])
    offset = CORNERS@strides
    flat = d.reshape(-1)
    name = {tuple(c): n for n, c in enumerate(CORNERS)}
    todo, seen = cells, [cells]
    for _ in range(40):
        value = flat[todo[:, None]+offset]
        inside = value < 0
        filled = []
        for axis in range(3):
            for side in (0, 1):
                a, b, c, e = (name[tuple(np.insert(uv, axis, side))] for uv in ((0, 0), (1, 1), (0, 1), (1, 0)))
                for one, two, r, s in ((a, b, c, e), (c, e, a, b)):
                    at = np.flatnonzero(inside[:, one] & inside[:, two] & ~inside[:, r] & ~inside[:, s])
                    filled.append(todo[at]+np.where(value[at, r] < value[at, s], offset[r], offset[s]))
        # Two nodes of one kind at opposite corners of a cell, all others of the other kind.
        count = inside.sum(1)
        for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
            a, b = name[0, i, j], name[1, 1-i, 1-j]
            filled.append(todo[(count == 2) & inside[:, a] & inside[:, b]]+offset[name[1, i, j]])
            filled.append(todo[(count == 6) & ~inside[:, a] & ~inside[:, b]]+offset[a])
        filled = np.unique(np.concatenate(filled))
        if not len(filled):
            cells = np.unique(np.concatenate(seen))
            # A single node of air with skin on all sides is a bubble at the bottom of a crease narrower than a cell.
            air = np.unique((cells[:, None]+offset)[flat[cells[:, None]+offset] >= 0])
            place = np.column_stack(np.unravel_index(air, d.shape))
            air = air[((place > 0) & (place < np.array(d.shape)-1)).all(1)]
            flat[air[(flat[air[:, None]+np.r_[strides, -strides]] < 0).all(1)]] = -fill
            return cells
        flat[filled] = -fill
        todo = np.unique(filled[:, None]-offset)
        # A model cut off by the box has no cells beyond the last node.
        todo = todo[(np.column_stack(np.unravel_index(np.maximum(todo, 0), d.shape)) < np.array(d.shape)-1).all(1) & (todo >= 0)]
        seen.append(todo)
    raise RuntimeError('the surface could not be untangled')


def lines(lo, hi, step, ratio, fine=None):
    """Grid lines along one axis, closer together between the limits of `fine` = (lo, hi, step)."""
    x = np.linspace(lo, hi, 4000)
    size = np.full(len(x), float(step))
    if fine:
        away = np.clip(np.maximum(fine[0]-x, x-fine[1])/2, 0, 1)
        size = fine[2]+(step-fine[2])*away
    count = np.r_[0, np.cumsum((1/size[1:]+1/size[:-1])/2*np.diff(x))]
    n = int(np.ceil(count[-1]/ratio))*ratio
    return np.interp(np.linspace(0, count[-1], n+1), count, x)


def surface(f, lo, hi, step, fine=None):
    """Quads on the zero level by surface nets; fine cells are evaluated only near the surface.

    `fine` = (lo, hi, step) is a box with a closer grid. The grid lines run through the whole model, so the skin stays closed.
    """
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    ratio = max(1, int(round(.8/step)))
    grid_at = [lines(lo[a], hi[a], step, ratio, fine and (fine[0][a], fine[1][a], fine[2])) for a in range(3)]
    shape = np.array([len(g) for g in grid_at])
    coarse = [g[::ratio] for g in grid_at]
    # The largest block next to each coarse node decides how close the surface may be to matter there.
    reach = [np.maximum(np.r_[0, np.diff(c)], np.r_[np.diff(c), 0]) for c in coarse]
    reach = np.maximum(np.maximum(reach[0][:, None, None], reach[1][None, :, None]), reach[2][None, None, :])
    grid = np.stack(np.meshgrid(*coarse, indexing='ij'), -1).reshape(-1, 3)
    rough = f(grid).reshape([len(c) for c in coarse])
    blocks = np.array(rough.shape)-1
    near = np.abs(rough) < reach*1.3
    todo = np.zeros(blocks, bool)
    for i, j, k in CORNERS:
        todo |= near[i:blocks[0]+i, j:blocks[1]+j, k:blocks[2]+k]
    d = np.repeat(np.repeat(np.repeat(np.sign(rough), ratio, 0), ratio, 1), ratio, 2)[:shape[0], :shape[1], :shape[2]].astype('f')
    known, done = np.zeros(shape, bool), np.zeros(blocks, bool)
    while todo.any():
        done |= todo
        hot = np.zeros(shape, bool)
        for i, j, k in np.argwhere(todo):
            hot[i*ratio:(i+1)*ratio+1, j*ratio:(j+1)*ratio+1, k*ratio:(k+1)*ratio+1] = True
        hot &= ~known
        known |= hot
        where = np.argwhere(hot)
        d[hot] = f(np.column_stack([grid_at[a][where[:, a]] for a in range(3)]))
        # The surface may not leave the blocks that were evaluated: take in every block it runs on into.
        cells = mixed(d)
        home = np.column_stack(np.unravel_index(cells, shape))//ratio
        todo = np.zeros(blocks, bool)
        todo[tuple(home.T)] = True
        todo &= ~done
    cells = untangle(d, .02*step, cells)
    corners = [tuple(c) for c in CORNERS.tolist()]
    cells = np.column_stack(np.unravel_index(cells, shape))
    count = sum((d[tuple((cells+c).T)] < 0).astype('i1') for c in corners)
    cells = cells[(count > 0) & (count < 8)]
    index = np.full(np.array(shape)-1, -1, 'i4')
    index[tuple(cells.T)] = np.arange(len(cells))
    value = {c: d[tuple((cells+c).T)] for c in corners}
    total, hits = np.zeros((len(cells), 3)), np.zeros(len(cells))
    for axis in range(3):
        for c in corners:
            if c[axis]:
                continue
            e = list(c); e[axis] = 1; e = tuple(e)
            a, b = value[c], value[e]
            cross = (a < 0) != (b < 0)
            t = np.where(cross, a/np.where(cross, a-b, 1), 0)
            point = np.tile(np.array(c, float), (len(cells), 1))
            point[:, axis] += t
            total += point*cross[:, None]
            hits += cross
    place = cells+total/hits[:, None]
    vertices = np.column_stack([np.interp(place[:, a], np.arange(shape[a]), grid_at[a]) for a in range(3)])
    quads = []
    first = value[0, 0, 0] < 0
    for axis in range(3):
        u, v = (axis+1) % 3, (axis+2) % 3
        other = value[tuple(int(a == axis) for a in range(3))] < 0
        for flip, mask in ((False, first & ~other), (True, other & ~first)):
            # A model cut off by the box ends in an open rim there.
            e = cells[mask & (cells[:, u] > 0) & (cells[:, v] > 0)]
            ring = []
            for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                q = e.copy(); q[:, u] -= 1-du; q[:, v] -= 1-dv
                ring.append(index[tuple(q.T)])
            q = np.stack(ring, 1)
            q = q[(q >= 0).all(1)]
            quads.append(q[:, ::-1] if flip else q)
    return vertices, np.concatenate(quads)


def relax(v, q, steps, keep=None):
    """Smooth a mesh without shrinking it. Vertices move less where `keep` is near 1."""
    from scipy.sparse import coo_matrix
    n = len(v)
    i = np.concatenate([q[:, k] for k in range(4)]*2)
    j = np.concatenate([np.roll(q, -1, 1)[:, k] for k in range(4)]+[np.roll(q, 1, 1)[:, k] for k in range(4)])
    m = coo_matrix((np.ones(len(i), 'f'), (i, j)), (n, n)).tocsr()
    d = np.asarray(m.sum(1)).ravel()
    w = 1 if keep is None else (1-keep)[:, None]
    for k in range(steps):
        for a in (.5, -.53):
            v = v+a*w*(m@v/d[:, None]-v)
    return v
