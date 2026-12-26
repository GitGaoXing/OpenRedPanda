// Pictures that add up, for hairs thinner than a pixel. Each picture is drawn with four samples a pixel, as before, and a little beside the last one; the sum of the earlier ones follows what moves.
// Unlike TRAANode of three.js it needs no picture of depth, which has no single value where a pixel has samples: distance and movement come out of the drawing together.
// All of it works in the root of the light, near to what the eye sees: a bright hair before the dark would grow thick otherwise.
import {HalfFloatType, NearestFilter, Matrix4, NodeMaterial, QuadMesh, RenderTarget, Vector2} from 'three/webgpu';
import {Fn, float, floor, max, min, mix, mrt, output, outputStruct, positionView, select, smoothstep, struct, texture, uniform, uv, vec2, vec4, velocity} from 'three/tsl';

const halton = (i, b) => { let f = 1, r = 0; for (; i > 0; i = Math.floor(i/b)) { f /= b; r += f*(i%b); } return r; };
const PLACES = Array.from({length: 32}, (_, i) => [halton(i+1, 2)-.5, halton(i+1, 3)-.5]);

// The sum read between its pixels without growing softer each time (Catmull-Rom in five readings).
function sharp(t, at, size) {
  const p = at.mul(size), c = floor(p.sub(.5)).add(.5).toVar(), f = p.sub(c).toVar(), w0 = f.mul(f.mul(f.mul(-.5).add(1)).sub(.5)).toVar(), w1 = f.mul(f).mul(f.mul(1.5).sub(2.5)).add(1).toVar(), w2 = f.mul(f.mul(f.mul(-1.5).add(2)).add(.5)).toVar(), w3 = f.mul(f).mul(f.mul(.5).sub(.5)).toVar(), w = w1.add(w2).toVar();
  const a = c.sub(1).div(size).toVar(), b = c.add(w2.div(w)).div(size).toVar(), d = c.add(2).div(size).toVar(), parts = [[b.x, a.y, w.x.mul(w0.y)], [a.x, b.y, w0.x.mul(w.y)], [b.x, b.y, w.x.mul(w.y)], [d.x, b.y, w3.x.mul(w.y)], [b.x, d.y, w.x.mul(w3.y)]];
  return parts.map(q => t.sample(vec2(q[0], q[1])).rgb.mul(q[2])).reduce((x, y) => x.add(y)).div(parts.map(q => q[2]).reduce((x, y) => x.add(y))).max(0);
}

const Both = struct({sum: 'vec4', hair: 'vec4'});

// For a ground that only takes shadows: it counts as nothing, or the whiskers before it would seem to stand still.
export const ground = mrt({velocity: vec4(0, 0, 0, 1)});

export class Steady {
  constructor(r) {
    const plain = {depthBuffer: false, type: HalfFloatType}; this.r = r; this.count = 0; this.own = new Matrix4(); this.move = new Matrix4(); this.size = new Vector2();
    // slow, fast: pixels a picture below which a place counts as resting and above which as moving; resting, moving: share of the new picture there; tight: how far the sum may lie outside what is seen now, where things move
    Object.assign(this, {slow: uniform(.03), fast: uniform(.35), resting: uniform(.05), moving: uniform(.2), tight: uniform(1.1)});
    this.both = [0, 1].map(() => { const t = new RenderTarget(1, 1, {type: HalfFloatType, samples: 4, count: 2}); t.textures[0].name = 'output'; t.textures[1].name = 'velocity'; t.textures[1].minFilter = t.textures[1].magFilter = NearestFilter; return t; });          // this picture and the last one
    [this.now, this.way, this.was] = [this.both[1].textures[0], this.both[1].textures[1], this.both[0].textures[1]].map(t => texture(t));
    this.sums = [0, 1].map(() => new RenderTarget(1, 1, {...plain, count: 2})); this.before = texture(this.sums[0].textures[0]); this.hairs = texture(this.sums[0].textures[1]); this.after = texture(this.sums[1].texture);          // hairs: where something other than ground was seen of late
    // Its last number is 0 where something is and 1 where nothing is: a whisker fills a corner of a pixel, and the movement is shared out over what it fills.
    // Under this very name three.js works out where the bones and the face were one picture ago.
    this.out = mrt({output: vec4(output.rgb.max(0).sqrt(), output.a), velocity: vec4(velocity, positionView.z.negate(), 0)});
    const add = new NodeMaterial(), show = new NodeMaterial(); const both = this.add(); add.fragmentNode = outputStruct(both.get('sum'), both.get('hair')); show.fragmentNode = this.show(); this.adding = new QuadMesh(add); this.showing = new QuadMesh(show);
  }
  add() {
    const {before, now, way, was, hairs} = this;
    return Fn(() => {
      const at = uv(), size = vec2(now.size()).toVar(), step = vec2(1).div(size).toVar(), near = (t, x, y, from = at) => t.sample(from.add(vec2(x, y).mul(step)).clamp(step.mul(.5), step.mul(.5).oneMinus()));
      const of = w => { const full = float(1).sub(w.w).toVar(); return vec4(w.xyz.div(max(full, .01)), full); }, here = of(way.sample(at)).toVar(), front = here.toVar(), fast = select(here.w.lessThan(.5), this.turned, 0).toVar(), back = float(0).toVar(), c = now.sample(at).rgb.toVar(), one = vec4(c, 0).rgb.toVar(), two = c.mul(c).toVar(), far = v => select(v.greaterThan(.001), v, 1e3);
      const most = here.w.toVar();
      for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) if (x || y) {
        const w = of(near(way, x, y)).toVar(), q = near(now, x, y).rgb.toVar(); one.addAssign(q); most.assign(max(most, w.w)); two.addAssign(q.mul(q)); back.assign(max(back, far(w.z))); front.assign(select(far(w.z).lessThan(far(front.z)), w, front)); fast.assign(max(fast, w.xy.mul(size).length()));
      }
      const v = select(back.sub(far(front.z)).greaterThan(.03), front, here).xy.mul(vec2(.5, -.5)).toVar(), old = at.sub(v).toVar();        // at an outline the movement of what is in front; within the coat every place goes its own way
      // What has jumped away, all at once, leaves a place that never moved: something solid was near, and now there is nothing or only what lies behind.
      const solid = (t, p) => { let z = float(1e3).toVar(); for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) { const w = near(t, x, y, p).toVar(); z.assign(min(z, select(w.w.lessThan(.1), w.z.div(max(float(1).sub(w.w), .01)), 1e3))); } return z; };
      const left = select(solid(was, old).add(.03).lessThan(solid(way, at)), 2, 0);
      const lately = min(64, max(max(fast.mul(.5), left), before.sample(old).a.mul(.85))).toVar(), rest = smoothstep(this.slow, this.fast, lately).oneMinus().toVar(), sum = sharp(before, old, size).toVar();
      const mean = one.div(9).toVar(), wide = two.div(9).sub(mean.mul(mean)).max(0).sqrt().mul(this.tight).add(1e-4).toVar(), over = sum.sub(mean).div(wide).abs().toVar(), held = mean.add(sum.sub(mean).div(max(1, max(over.x, max(over.y, over.z)))));
      const empty = select(most.lessThan(.1).and(sum.sub(c).abs().dot(vec4(1).rgb).lessThan(.006)), 1, 0);          // bare ground close to its sum: adding it up again would only show the steps of the numbers
      // The ground stands still while the shadow on it moves: where no hair rested for some pictures, the sum is held to what is seen now, or old shadow would trail behind.
      const hair = max(select(most.lessThan(.01), 0, 1), hairs.sample(old).r.mul(rest).mul(.93)).toVar(), bare = select(hair.lessThan(.1), 1, 0).toVar(), keep = rest.mul(bare.oneMinus()).toVar();
      // A resting place keeps its sum, so that the tips of hairs which only a few pictures show are not taken for traces. Where something moves or has just gone, the sum is held to what is seen now.
      const inside = old.x.greaterThan(0).and(old.y.greaterThan(0)).and(old.x.lessThan(1)).and(old.y.lessThan(1)).and(this.fresh.lessThan(.5));
      return Both(vec4(mix(mix(held, sum, keep), c, select(inside, mix(this.moving, this.resting, rest.mul(bare.mul(.6).oneMinus())).max(empty), 1)).max(0), lately), vec4(hair, 0, 0, 1));
    })();
  }
  // What moves has been read between pixels again and again: a little of the difference to its neighbours gives it back its edge, never beyond what the neighbours show.
  show() {
    return Fn(() => {
      const t = this.after, at = uv(), step = vec2(1).div(vec2(t.size())), c = t.sample(at).toVar(), q = [[1, 0], [-1, 0], [0, 1], [0, -1]].map(([x, y]) => t.sample(at.add(vec2(x, y).mul(step))).rgb.toVar());
      const low = min(c.rgb, min(min(q[0], q[1]), min(q[2], q[3]))), high = max(c.rgb, max(max(q[0], q[1]), max(q[2], q[3]))), mean = q[0].add(q[1]).add(q[2]).add(q[3]).mul(.25), more = smoothstep(this.slow, this.fast, c.a).mul(this.edge);
      const s = c.rgb.add(c.rgb.sub(mean).mul(more)).clamp(low, high).toVar(); return vec4(s.mul(s), 1);
    })();
  }
  fresh = uniform(1); turned = uniform(0); last = new Matrix4(); edge = uniform(.6);
  render(scene, camera) {
    const {r, both, sums, size, own} = this; both.reverse(); const seen = both[1]; this.now.value = seen.textures[0]; this.way.value = seen.textures[1]; this.was.value = both[0].textures[1]; r.getDrawingBufferSize(size); this.fresh.value = 0; if (seen.width !== size.x || seen.height !== size.y || this.camera !== camera) { for (const t of [...both, ...sums]) t.setSize(size.x, size.y); this.fresh.value = 1; this.camera = camera; }
    this.turned.value = this.last.equals(camera.matrixWorld) ? 0 : 8; this.last.copy(camera.matrixWorld);          // soft shadows on the ground have no movement of their own
    if (camera.coordinateSystem !== r.coordinateSystem) { camera.coordinateSystem = r.coordinateSystem; camera.updateProjectionMatrix(); }          // WebGPU counts depth from 0, WebGL from -1: three.js would only see to it while it draws, after the matrix is kept here
    const [x, y] = PLACES[this.count++%PLACES.length], target = r.getRenderTarget(); own.copy(camera.projectionMatrix); velocity.setProjectionMatrix(own);
    camera.projectionMatrix.premultiply(this.move.makeTranslation(-2*x/size.x, 2*y/size.y, 0)); camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
    r.setMRT(this.out); r.setRenderTarget(seen); r.render(scene, camera); r.setMRT(null);
    camera.projectionMatrix.copy(own); camera.projectionMatrixInverse.copy(own).invert(); velocity.setProjectionMatrix(null);
    sums.reverse(); this.before.value = sums[0].textures[0]; this.hairs.value = sums[0].textures[1]; this.after.value = sums[1].texture; r.setRenderTarget(sums[1]); this.adding.render(r); r.setRenderTarget(target); this.showing.render(r);
  }
}
