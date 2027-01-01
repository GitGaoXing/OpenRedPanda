// The page for checking joints. The bones are reckoned here, so that they follow a slider at once; the skin comes from rig.py in joints-worker.js.
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';

const $ = id => document.getElementById(id), rad = Math.PI/180;

// ---------------------------------------------------------------- matrices (3, 4), row by row
const mul = (a, b) => { const o = new Float64Array(12); for (let i = 0; i < 3; i++) for (let j = 0; j < 4; j++) o[4*i+j] = a[4*i]*b[j]+a[4*i+1]*b[4+j]+a[4*i+2]*b[8+j]+(j === 3 ? a[4*i+3] : 0); return o; };
const go = (m, p) => [0, 1, 2].map(i => m[4*i]*p[0]+m[4*i+1]*p[1]+m[4*i+2]*p[2]+m[4*i+3]);
const way = (m, p) => [0, 1, 2].map(i => m[4*i]*p[0]+m[4*i+1]*p[1]+m[4*i+2]*p[2]);
const back = (m, p) => [0, 1, 2].map(j => m[j]*p[0]+m[4+j]*p[1]+m[8+j]*p[2]);           // by the turn alone, the other way round
const still = m => { const o = Float64Array.from(m); o[3] = o[7] = o[11] = 0; return o; };
const flip = m => { const o = new Float64Array(12); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) o[4*i+j] = m[4*j+i]; return o; };       // the turn alone, undone
const about = (R, p) => { const o = still(R), q = way(R, p); for (let i = 0; i < 3; i++) o[4*i+3] = p[i]-q[i]; return o; };
const sum = (a, b, k = 1) => a.map((x, i) => x+k*b[i]), dot = (a, b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
function turned(n, a) {                                  // right-handed, `a` in radians
  const [x, y, z] = n, c = Math.cos(a), s = Math.sin(a), k = 1-c;
  return Float64Array.of(c+k*x*x, k*x*y-s*z, k*x*z+s*y, 0, k*x*y+s*z, c+k*y*y, k*y*z-s*x, 0, k*x*z-s*y, k*y*z+s*x, c+k*z*z, 0);
}
function axis(R) {                                       // axis times angle of a turn
  const v = [R[9]-R[6], R[2]-R[8], R[4]-R[1]], l = Math.hypot(...v), a = Math.atan2(l, R[0]+R[5]+R[10]-1);
  return l < 1e-9 ? [0, 0, 0] : v.map(x => x/l*a);
}
const nose = a => turned([0, -1, 0], a), left = a => turned([0, 0, 1], a);               // poses.turn about y and about z
const by = v => { const a = Math.hypot(...v); return a < 1e-9 ? turned([1, 0, 0], 0) : turned(v.map(x => x/a), a); };

// ---------------------------------------------------------------- the bones: jointed.bones, rig.matrices, rig.helpers, digits.bones
class Bones {
  constructor(M) {
    this.M = M; this.of = Object.fromEntries(M.joints.map((j, i) => [j.bone, i]));
  }

  named(s) {
    const T = {pelvis: Float64Array.from(s.pelvis)};
    this.M.joints.forEach((j, i) => {
      const x = s.turns.slice(6*i, 6*i+6), up = T[j.parent];
      let R = still(up); for (let k = 0; k < 3; k++) if (x[k]) R = mul(R, turned(j.axes[k], x[k]*rad));
      const at = go(up, sum(j.at, x.slice(3))), q = way(R, j.at);
      for (let k = 0; k < 3; k++) R[4*k+3] = at[k]-q[k];
      T[j.bone] = R;
    });
    return T;
  }

  // The turns of one joint from its matrix against its parent, as jointed.read has them.
  read(i, R) {
    const a = this.M.joints[i].axes, r = (p, q) => dot(a[p], way(R, a[q]));
    const c = [a[0][1]*a[1][2]-a[0][2]*a[1][1], a[0][2]*a[1][0]-a[0][0]*a[1][2], a[0][0]*a[1][1]-a[0][1]*a[1][0]], hand = Math.sign(dot(c, a[2]));
    return [Math.atan2(-r(1, 2), r(2, 2)), Math.asin(Math.min(1, Math.max(-1, r(0, 2)))), Math.atan2(-r(0, 1), r(0, 0))].map(x => hand*x/rad);
  }

  // poses.slack: the skin over upper arm and thigh stays behind when the bone turns a little about its own length, and takes a share of a large turn.
  slack(B, U, sho, elb, [share, late]) {
    const l = sum(elb, sho, -1), a = way(B, l), b = way(U, l), n = Math.sqrt(dot(a, a)*dot(b, b)), x = b.map(v => v/Math.sqrt(dot(b, b)));
    const c = [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]].map(v => v/n), s = Math.hypot(...c), swung = mul(by(c.map(v => s < 1e-9 ? 0 : v/s*Math.atan2(s, dot(a, b)/n))), still(B));
    const a1 = dot(axis(mul(still(U), flip(swung))), x), much = share*a1**3/(a1*a1+(late*rad)**2);
    const R = mul(by(x.map(v => v*much)), swung), at = go(U, sho), p = way(R, sho);
    for (let i = 0; i < 3; i++) R[4*i+3] = at[i]-p[i];
    return R;
  }

  palette(s, T = this.named(s)) {
    const M = this.M, out = ['pelvis', 'loin1', 'loin2', 'chest1', 'chest', 'neck1', 'neck2', 'head'].map(k => T[k]), sides = [[1, 'L'], [-1, 'R']], m = (p, k) => [p[0], k*p[1], p[2]];
    for (const [k, n] of sides) {
      const C = T.chest, B = T['blade.'+n], sho = m(M.fore[1], k), q = mul(flip(C), still(B)), half = Math.atan2(q[8], q[0])/2, on = go(C, sho);
      const rise = back(C, sum(go(B, sho), on, -1)); if (rise[2] > 0) rise[2] *= .3;
      const R = mul(still(C), nose(half)), at = sum(on, way(C, rise)), p = way(R, sho); for (let i = 0; i < 3; i++) R[4*i+3] = at[i]-p[i];
      out.push(R, this.slack(B, T['upperarm.'+n], sho, m(M.fore[2], k), M.slack.fore), ...['forearm', 'hand', 'fingers'].map(b => T[`${b}.${n}`]));
    }
    for (const [k, n] of sides) out.push(T.pelvis, this.slack(T.pelvis, T['thigh.'+n], m(M.hind[0], k), m(M.hind[1], k), M.slack.hind), ...['shin', 'foot', 'toes'].map(b => T[`${b}.${n}`]));
    for (let i = 1; i <= 18; i++) out.push(T['tail'+String(i).padStart(2, '0')]);
    sides.forEach(([k], j) => M.helped.forEach(([a, b, p]) => {
      const A = out[8+5*j+a], B = out[8+5*j+b], v = axis(mul(flip(A), still(B))), H = mul(still(A), by(v.map(x => x/2))), at = m(M.fore[p], k), o = sum(go(A, at), go(B, at)).map(x => x/2), q = way(H, at);
      for (let i = 0; i < 3; i++) H[4*i+3] = o[i]-q[i];
      out.push(H);
    }));
    const D = M.digits;
    sides.forEach(([k, n], j) => {
      const hand = T['hand.'+n], v = axis(mul(flip(hand), still(T['fingers.'+n]))), a = Math.hypot(...v), up = v[1] < 0, first = D.first*Math.max(a-D.closed*rad, 0)/(a+1e-9), base = D.laid.map(u => by(v.map(x => x*(up ? u : first)))), rest = by(v.map(x => up ? 0 : x*(1-first)));
      const mirrored = R => { const o = Float64Array.from(R), g = [1, k, 1, 1]; for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) o[4*r+c] *= g[r]*g[c]; return o; };
      for (let i = 0; i < 5; i++) {
        const [bend, spread] = [s.digits[12*j+2*i], s.digits[12*j+2*i+1]].map(x => x*rad), z = left(Math.atan2(D.go[i][1], D.go[i][0])), curl = x => mul(mul(z, nose(-x)), flip(z));
        const mid = D.short.includes(i) ? D.middle[i] : [M.tip[0], 0, M.tip[2]];
        let low = about(base[i], m(D.root[i], k)), up = about(rest, m(mid, k));
        if (bend || spread) { low = mul(low, mirrored(about(mul(left(spread), curl(bend*(1-D.upper))), D.root[i]))); up = mul(up, mirrored(about(curl(bend*D.upper), D.middle[i]))); }
        low = mul(hand, low); out.push(low, mul(low, up));
      }
      const p = m(D.press, k).map(x => x*s.digits[12*j+10]); out.push(mul(hand, Float64Array.of(1, 0, 0, p[0], 0, 1, 0, p[1], 0, 0, 1, p[2])));
    });
    return out;
  }
}

// ---------------------------------------------------------------- the skin
class Skin {
  constructor(A) {
    this.A = A; this.n = A.rest.length/3;
    this.base = Float32Array.from(A.rest); this.over = new Float32Array(3*this.n); this.now = Float32Array.from(A.rest); this.normal = new Float32Array(3*this.n); this.tight = new Float32Array(this.n);
    const seen = new Set(), e = [];
    for (let f = 0; f < A.quads.length; f += 4) for (let k = 0; k < 4; k++) { const a = A.quads[f+k], b = A.quads[f+(k+1)%4], key = Math.min(a, b)*this.n+Math.max(a, b); if (!seen.has(key)) { seen.add(key); e.push(a, b); } }
    this.edge = Uint32Array.from(e); this.long = new Float32Array(e.length/2);
    for (let i = 0; i < this.long.length; i++) this.long[i] = this.far(A.rest, i);
  }

  far(v, i) { const a = 3*this.edge[2*i], b = 3*this.edge[2*i+1]; return Math.hypot(v[a]-v[b], v[a+1]-v[b+1], v[a+2]-v[b+2]); }

  blended(T) {
    const {bone, share} = this.A, k = share.length/this.n, G = this.G ||= new Float32Array(12*this.n), P = new Float32Array(12*T.length); T.forEach((m, i) => P.set(m, 12*i));
    G.fill(0);
    for (let i = 0, o = 0; i < this.n; i++, o += 12) for (let j = 0; j < k; j++) { const w = share[k*i+j]; if (w > 0) { const b = 12*bone[k*i+j]; for (let q = 0; q < 12; q++) G[o+q] += w*P[b+q]; } }
    return G;
  }

  // The bones carry `from`, by themselves the standing skin; `over` is what no bone can carry.
  carry(T, from = this.base, over = this.over) {
    const G = this.blended(T), v = this.now;
    for (let i = 0, o = 0, g = 0; i < this.n; i++, o += 3, g += 12) { const x = from[o], y = from[o+1], z = from[o+2]; for (let k = 0; k < 3; k++) v[o+k] = G[g+4*k]*x+G[g+4*k+1]*y+G[g+4*k+2]*z+G[g+4*k+3]+(over ? over[o+k] : 0); }
    return v;
  }

  // The reverse: where the points would have to stand for the bones to bring them to `v`. Damped as in rig.unposed, for in the bend of a joint the mean of two bones is nearly flat.
  taken(T, v) {
    const G = this.blended(T), r = this.A.rest, from = new Float32Array(3*this.n), over = new Float32Array(3*this.n), D = .05;
    for (let i = 0, o = 0, g = 0; i < this.n; i++, o += 3, g += 12) {
      const A = [G[g], G[g+1], G[g+2], G[g+4], G[g+5], G[g+6], G[g+8], G[g+9], G[g+10]], x = [r[o], r[o+1], r[o+2]], d = [0, 1, 2].map(k => v[o+k]-G[g+4*k+3]-A[3*k]*x[0]-A[3*k+1]*x[1]-A[3*k+2]*x[2]);
      const b = [0, 1, 2].map(k => A[k]*d[0]+A[3+k]*d[1]+A[6+k]*d[2]), S = (p, q) => A[p]*A[q]+A[3+p]*A[3+q]+A[6+p]*A[6+q]+(p === q ? D : 0);
      const a = S(0, 0), h = S(0, 1), f = S(0, 2), e = S(1, 1), t = S(1, 2), c = S(2, 2), i0 = e*c-t*t, i1 = f*t-h*c, i2 = h*t-e*f, det = a*i0+h*i1+f*i2;
      const s = [(i0*b[0]+i1*b[1]+i2*b[2])/det, (i1*b[0]+(a*c-f*f)*b[1]+(h*f-a*t)*b[2])/det, (i2*b[0]+(h*f-a*t)*b[1]+(a*e-h*h)*b[2])/det];
      for (let k = 0; k < 3; k++) { from[o+k] = x[k]+s[k]; over[o+k] = d[k]-A[3*k]*s[0]-A[3*k+1]*s[1]-A[3*k+2]*s[2]; }
    }
    return {from, over};
  }

  shade() {
    const {quads} = this.A, v = this.now, n = this.normal; n.fill(0);
    for (let f = 0; f < quads.length; f += 4) {
      const a = 3*quads[f], b = 3*quads[f+1], c = 3*quads[f+2], d = 3*quads[f+3], x = v[c]-v[a], y = v[c+1]-v[a+1], z = v[c+2]-v[a+2], p = v[d]-v[b], q = v[d+1]-v[b+1], r = v[d+2]-v[b+2];
      const X = y*r-z*q, Y = z*p-x*r, Z = x*q-y*p; for (const i of [a, b, c, d]) { n[i] += X; n[i+1] += Y; n[i+2] += Z; }
    }
    const t = this.tight; t.fill(0);
    for (let i = 0; i < this.long.length; i++) { const s = Math.log2(Math.max(this.far(v, i), 1e-4)/this.long[i]), a = this.edge[2*i], b = this.edge[2*i+1]; if (Math.abs(s) > Math.abs(t[a])) t[a] = s; if (Math.abs(s) > Math.abs(t[b])) t[b] = s; }
  }
}

// ---------------------------------------------------------------- the picture
const LOOKS = {squares: 0, strain: 1, plain: 2};
class Stage {
  constructor(canvas, A, M) {
    this.skin = new Skin(A); this.A = A; this.M = M;
    const r = this.renderer = new THREE.WebGLRenderer({canvas, antialias: true, preserveDrawingBuffer: true}); r.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.scene = new THREE.Scene(); this.scene.background = new THREE.Color('#8f938f');
    this.camera = new THREE.PerspectiveCamera(24, 1, 5, 1500); this.camera.up.set(0, 0, 1);
    this.orbit = new OrbitControls(this.camera, canvas); this.orbit.enableDamping = true; this.orbit.dampingFactor = .15; this.orbit.addEventListener('change', () => { this.dirty = true; });
    const g = this.geometry = new THREE.BufferGeometry(), n = A.point.length, at = (k, m) => g.setAttribute(k, new THREE.BufferAttribute(new Float32Array(m*n), m));
    at('position', 3); at('normal', 3); at('tight', 1); at('bad', 1); g.setAttribute('cm', new THREE.BufferAttribute(A.uv, 2));
    const t = new Uint32Array(A.corner.length/4*6); for (let f = 0, o = 0; f < A.corner.length; f += 4) { const [a, b, c, d] = A.corner.subarray(f, f+4); t.set([a, b, c, a, c, d], o); o += 6; }
    g.setIndex(new THREE.BufferAttribute(t, 1));
    this.uniforms = {look: {value: 0}, alpha: {value: 1}, cell: {value: 1}, light: {value: new THREE.Vector3()}};
    this.mesh = new THREE.Mesh(g, new THREE.ShaderMaterial({uniforms: this.uniforms, side: THREE.FrontSide, transparent: true,
      vertexShader: `attribute float tight, bad; attribute vec2 cm; varying vec3 n; varying vec2 u; varying float s, b;
        void main() { n = normalMatrix*normal; u = cm; s = tight; b = bad; gl_Position = projectionMatrix*modelViewMatrix*vec4(position, 1.); }`,
      fragmentShader: `uniform float look, alpha, cell; varying vec3 n; varying vec2 u; varying float s, b;
        void main() {
          vec3 m = normalize(n), c = vec3(.86);
          if (look < .5) {                                 // the edge of a square is as soft as a pixel, and squares smaller than two pixels run into grey
            vec2 p = u/cell, w = fwidth(p)*1.2+1e-5, q = clamp((abs(fract(p*.5)-.5)-.25)/w*2., -.5, .5);
            float k = .5-2.*q.x*q.y; k = mix(k, .5, smoothstep(.35, .9, max(w.x, w.y)));
            c = mix(vec3(.30, .33, .35), vec3(.95), k);
          } else if (look < 1.5) {
            float x = clamp(s/1.6, -1., 1.); c = x > 0. ? mix(vec3(.88), vec3(.80, .24, .08), pow(x, .8)) : mix(vec3(.88), vec3(.08, .33, .70), pow(-x, .8));
          }
          c = mix(c, vec3(.93, .10, .42), b*.85);
          float d = max(dot(m, normalize(vec3(-.45, .65, .75))), 0.), f = max(dot(m, normalize(vec3(.8, .1, .5))), 0.);
          c *= .36+.62*d+.16*f; gl_FragColor = vec4(pow(c, vec3(.92)), alpha);
        }`}));
    this.mesh.frustumCulled = false; this.scene.add(this.mesh);
    // The inside of the skin is red: where it shows, the skin is turned over. It stands a little further back, or it would shine through at every outline.
    this.inside = new THREE.Mesh(g, new THREE.MeshBasicMaterial({color: '#c4271c', side: THREE.BackSide, polygonOffset: true, polygonOffsetFactor: 6, polygonOffsetUnits: 60})); this.inside.frustumCulled = false; this.scene.add(this.inside);
    // What lies hidden in the body shows through as dots.
    this.dots = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({color: '#ff2d74', size: 2.6, sizeAttenuation: false, depthTest: false, transparent: true, opacity: .75})); this.dots.frustumCulled = false; this.dots.renderOrder = 4; this.scene.add(this.dots);
    const floor = new THREE.GridHelper(160, 16, '#767b77', '#7f847f'); floor.rotation.x = Math.PI/2; this.scene.add(floor);
    this.bones = new THREE.Group(); this.bones.visible = false; this.scene.add(this.bones); this.sticks = {};
    const thin = new THREE.OctahedronGeometry(1, 0), line = new THREE.MeshBasicMaterial({color: '#ffd23f', depthTest: false, transparent: true, opacity: .9}), ball = new THREE.MeshBasicMaterial({color: '#20262a', depthTest: false, transparent: true});
    this.stick = k => this.sticks[k] ||= (m => { m.renderOrder = 5; this.bones.add(m); return m; })(new THREE.Mesh(thin, line));
    this.knob = k => this.sticks[k] ||= (m => { m.renderOrder = 6; m.scale.setScalar(.38); this.bones.add(m); return m; })(new THREE.Mesh(new THREE.SphereGeometry(1, 12, 8), ball));
    this.mark = new THREE.Mesh(new THREE.TorusGeometry(1.9, .09, 8, 48), new THREE.MeshBasicMaterial({color: '#ff3d7f', depthTest: false, transparent: true})); this.mark.renderOrder = 7; this.mark.visible = false; this.scene.add(this.mark);
    this.pin = new THREE.Mesh(new THREE.CylinderGeometry(.09, .09, 11, 8), this.mark.material); this.pin.renderOrder = 7; this.pin.visible = false; this.scene.add(this.pin);
    this.muscles();
    new ResizeObserver(() => this.size()).observe(canvas.parentElement); this.size();
    this.view('three');
  }

  muscles() {
    const t = [], c = []; let n = 0;
    for (const [at, long, round, bone] of this.M.muscles) {
      for (let i = 0; i < long; i++) for (let j = 0; j < round; j++) { c.push(...(bone ? [.93, .89, .78] : [.62, .13, .10])); if (i+1 < long) { const a = at+i*round+j, b = at+i*round+(j+1)%round; t.push(a, b, b+round, a, b+round, a+round); } }
      n = at+long*round;
    }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3*n), 3)); g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(c), 3)); g.setIndex(t);
    this.flesh = new THREE.Mesh(g, new THREE.MeshLambertMaterial({vertexColors: true, side: THREE.DoubleSide})); this.flesh.frustumCulled = false; this.flesh.visible = false; this.scene.add(this.flesh, new THREE.HemisphereLight('#ffffff', '#777777', 2.6));
  }

  size() { const b = this.renderer.domElement.parentElement.getBoundingClientRect(); if (!b.width || !b.height) return; this.renderer.setSize(b.width, b.height, false); this.camera.aspect = b.width/b.height; this.camera.updateProjectionMatrix(); this.dirty = true; }

  view(k, about) {
    const [turn, lift] = {three: [50, 14], left: [0, 3], right: [180, 3], front: [90, 3], back: [-90, 8], top: [0, 88], under: [0, -86]}[k].map(x => x*rad), c = about || this.middle(), wide = this.camera.aspect < 1 ? 1.15/this.camera.aspect : 1.15;
    const far = about ? 95 : 128*wide*(['front', 'back'].includes(k) ? .7 : 1);
    this.orbit.target.set(...c); this.camera.position.set(c[0]+far*Math.sin(turn)*Math.cos(lift), c[1]+far*Math.cos(turn)*Math.cos(lift), c[2]+far*Math.sin(lift)); this.orbit.update(); this.dirty = true;
  }

  middle() { const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9], v = this.skin.now; for (let i = 0; i < v.length; i += 3) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], v[i+k]); hi[k] = Math.max(hi[k], v[i+k]); } return lo.map((x, k) => (x+hi[k])/2); }

  // Turns to a place without changing the side from which one looks, unless the body would stand before it.
  look(p, to) {
    const t = this.orbit.target, d = this.camera.position.clone().sub(t), far = Math.min(d.length(), 95);
    if (to && d.clone().normalize().dot(new THREE.Vector3(...to)) < .15) d.set(...to).multiplyScalar(far).add(new THREE.Vector3(.35*far, 0, .15*far));
    d.setLength(far); this.fly = {from: [this.camera.position.clone(), t.clone()], to: [new THREE.Vector3(...p).add(d), new THREE.Vector3(...p)], at: performance.now()}; this.dirty = true;
  }

  show(bad) {
    this.skin.shade(); const {point} = this.A, a = this.geometry.attributes, {now, normal, tight} = this.skin;
    for (let i = 0; i < point.length; i++) { const p = 3*point[i], o = 3*i; for (let k = 0; k < 3; k++) { a.position.array[o+k] = now[p+k]; a.normal.array[o+k] = normal[p+k]; } a.tight.array[i] = tight[point[i]]; a.bad.array[i] = bad ? bad[point[i]] : 0; }
    for (const k of ['position', 'normal', 'tight', 'bad']) a[k].needsUpdate = true;
    const spots = []; if (bad) for (let i = 0; i < bad.length; i++) if (bad[i] > .3) spots.push(now[3*i], now[3*i+1], now[3*i+2]);
    this.dots.visible = spots.length > 0; if (spots.length) this.dots.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(spots), 3));
    this.geometry.boundingSphere = null; this.dirty = true;
  }

  skeleton(T) {
    const J = Object.fromEntries(this.M.joints.map(j => [j.bone, go(T[j.bone], j.at)])), M = this.M, m = (p, k) => [p[0], k*p[1], p[2]];
    const rod = (name, a, b, r = .55) => { const s = this.stick(name), d = new THREE.Vector3(...b).sub(new THREE.Vector3(...a)), l = d.length() || 1e-3; s.scale.set(r, l/2, r); s.position.set(...a).addScaledVector(d, .5); s.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.multiplyScalar(1/l)); };
    const chain = ['loin1', 'loin2', 'chest1', 'chest', 'neck1', 'neck2']; rod('pelvis', go(T.pelvis, [4.2, 0, 23.3]), J.loin1, .9); chain.forEach((k, i) => rod(k, J[k], i < 5 ? J[chain[i+1]] : J.head, .7)); rod('head', J.head, go(T.head, [M.joints.find(j => j.bone === 'head').at[0]+9, 0, M.joints.find(j => j.bone === 'head').at[2]-1]), 1);
    for (const [k, n] of [[1, 'L'], [-1, 'R']]) {
      rod('blade.'+n, go(T['blade.'+n], m(M.fore[0], k)), J['upperarm.'+n], .8); rod('upperarm.'+n, J['upperarm.'+n], J['forearm.'+n]); rod('forearm.'+n, J['forearm.'+n], J['hand.'+n]); rod('hand.'+n, J['hand.'+n], go(T['fingers.'+n], m(M.fore[4], k)), .4);
      rod('hip.'+n, go(T.pelvis, [8, 0, 24]), J['thigh.'+n], .5); rod('thigh.'+n, J['thigh.'+n], J['shin.'+n]); rod('shin.'+n, J['shin.'+n], J['foot.'+n]); rod('foot.'+n, J['foot.'+n], go(T['toes.'+n], m(M.hind[4], k)), .4);
    }
    for (let i = 1; i < 18; i++) { const k = String(i).padStart(2, '0'); rod('tail'+k, J['tail'+k], J['tail'+String(i+1).padStart(2, '0')], .4); }
    for (const [k, p] of Object.entries(J)) if (!/fingers|toes|tail/.test(k)) this.knob('o'+k).position.set(...p);
    this.dirty = true;
  }

  frame() {
    if (this.fly) { const k = Math.min((performance.now()-this.fly.at)/260, 1), e = k*k*(3-2*k), {from, to} = this.fly; this.camera.position.lerpVectors(from[0], to[0], e); this.orbit.target.lerpVectors(from[1], to[1], e); if (k === 1) this.fly = null; this.dirty = true; }
    this.orbit.update();
    if (!this.dirty) return; this.dirty = false;
    this.mark.quaternion.copy(this.camera.quaternion); this.renderer.render(this.scene, this.camera);
  }
}

export {Bones, Skin, Stage, LOOKS, mul, go, way, back, still, flip, turned, dot, sum, rad};
