// The files of game.py in a common engine (three.js) with the light in fur of pelt.js. `?material=plain` shows them without it, as an engine does that only knows the file.
// It draws with WebGPU, and with WebGL 2 where a browser has none (`?webgl` asks for that).
import * as T from 'three/webgpu';
import {normalViewGeometry} from 'three/tsl';
import {GLTFLoader} from './lib/GLTFLoader.js';
import {OrbitControls} from './lib/OrbitControls.js';
import {pelt, soft, tick} from './pelt.js';
import {Steady, ground} from './steady.js';

const TITLES = {idle: '站着', walk: '走路', yawn: '打哈欠', threat: '站起来', eat: '吃苹果', leaves: '吃竹叶', sleep: '睡觉', tilt: '歪头', glance: '回头', wave: '招手'};
const root = Math.sqrt;                                 // steady.js works in the root of the light
const NEED = [20, 14, 6];                               // pixels of the screen for each centimetre of the animal below which the next lighter level takes over; levels 1 and 2 look alike long before
const HOLD = 1.1;                                       // so far past that place a level stays, so that it does not flicker between two
const FADE = .45;                                       // seconds from one clip to the next
const back = new T.Color().setRGB(...[.412, .405, .378].map(root), T.LinearSRGBColorSpace), dusk = new T.Color().setRGB(...[.075, .085, .10].map(root), T.LinearSRGBColorSpace);

function sky() {                                        // overcast, as in the studio of the stills
  const w = 64, h = 32, d = new Float32Array(w*h*4), mix = (a, b, t) => a.map((x, i) => x+(b[i]-x)*t), low = [.24, .225, .205], mid = [.70, .695, .68], high = [1.62, 1.57, 1.50];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const t = Math.sin(((y+.5)/h-.5)*Math.PI)*.5+.5;
    d.set([...(t < .55 ? mix(low, mid, Math.min(1, Math.max(0, (t-.45)/.1))) : mix(mid, high, (t-.55)/.45)), 1], (y*w+x)*4);
  }
  const t = new T.DataTexture(d, w, h, T.RGBAFormat, T.FloatType); t.mapping = T.EquirectangularReflectionMapping; t.colorSpace = T.LinearSRGBColorSpace; t.needsUpdate = true; return t;
}

// Both sides of a hair are lit like the skin below: engines call this two-sided normals that are not turned round.
function evenly(m) { m.normalNode = normalViewGeometry; }

export class Game {
  constructor(canvas, folder, plain = false) {
    Object.assign(this, {canvas, folder, plain, levels: {}, level: -1, choice: 'auto', clip: null, time: 0, speed: 1, fur: true, shown: null});
    const r = this.r = new T.WebGPURenderer({canvas, antialias: true, alpha: false, forceWebGL: new URLSearchParams(location.search).has('webgl')}); r.setPixelRatio(Math.min(devicePixelRatio, 2)); r.shadowMap.enabled = true; r.shadowMap.type = T.PCFShadowMap;
    const s = this.scene = new T.Scene(); s.background = back; s.environment = sky(); s.environmentIntensity = .88;
    this.suns = [[-1, -1], [-1, 1], [1, -1], [1, 1]].map(at => {                       // one broad lamp, as four small ones: soft shadows
      const l = new T.DirectionalLight(0xffffff, .2); l.at = at; l.castShadow = true; l.shadow.mapSize.set(512, 512); Object.assign(l.shadow.camera, {left: -.55, right: .55, top: .55, bottom: -.55, near: .1, far: 4}); l.shadow.bias = -.0004; l.shadow.normalBias = .004; l.shadow.radius = 8; s.add(l, l.target); l.shadow.filterNode = soft; return l; });
    const floor = new T.Mesh(new T.PlaneGeometry(40, 40), Object.assign(new T.ShadowNodeMaterial(), {opacity: 1-root((1-.24)**2.2), transparent: true, mrtNode: ground})); floor.rotation.x = -Math.PI/2; floor.receiveShadow = true; s.add(floor);
    this.camera = new T.PerspectiveCamera(24, 1, .02, 60); this.camera.position.set(1.15, .42, .95);
    this.orbit = new OrbitControls(this.camera, canvas); Object.assign(this.orbit, {enableDamping: true, minDistance: .25, maxDistance: 14, maxPolarAngle: 1.62}); this.orbit.target.set(.08, .11, 0);
  }

  async load(level) {
    if (!this.levels[level]) this.levels[level] = (async () => {
      const g = await new GLTFLoader().loadAsync(`${this.folder}red-panda-lod${level}.glb`), mixer = new T.AnimationMixer(g.scene), actions = {}; let triangles = 0;
      const parts = []; g.scene.traverse(o => { if (o.isMesh) parts.push(o); }); const coat = parts.find(o => o.material.name === 'skin').material.map;
      for (const o of parts) {
        const kind = {fur: 'card', hair: 'hair', skin: 'skin', shell: 'shell'}[o.material.name]; o.frustumCulled = false; o.receiveShadow = true; triangles += o.geometry.index.count/3; if (o.material.map) o.material.map.anisotropy = 8;
        o.castShadow = kind === undefined || kind === 'skin';          // light goes through hair: what other hairs take away is in the attribute _SH, not in the shadow
        if (kind && !this.plain) o.material = pelt(o.material, kind, coat, o); else if (kind && kind !== 'skin') evenly(o.material);
      }
      for (const c of g.animations) { actions[c.name] = mixer.clipAction(c); actions[c.name].setEffectiveWeight(0).play(); }
      g.scene.visible = false; this.scene.add(g.scene);
      return {root: g.scene, mixer, actions, triangles, walk: g.scene.userData.walk_metres_per_second};
    })();
    return this.levels[level];
  }

  async food() {
    const g = await new GLTFLoader().loadAsync(`${this.folder}red-panda-food.glb`); this.dish = {root: g.scene, mixer: new T.AnimationMixer(g.scene), actions: {}};
    for (const c of g.animations) { this.dish.actions[c.name] = this.dish.mixer.clipAction(c); this.dish.actions[c.name].play(); }
    g.scene.traverse(o => { if (o.isMesh) { o.castShadow = o.receiveShadow = true; o.frustumCulled = false; } }); this.scene.add(g.scene);
  }

  play(name, fade = FADE) { if (name === this.clip) return; this.before = this.clip ? {clip: this.clip, time: this.time} : null; this.clip = name; this.time = 0; this.left = this.before ? fade : 0; this.fade = fade; }

  // One moment: every level takes the pose from the same clock, so nothing jumps when the level changes.
  pose(m) {
    const w = this.left > 0 ? 1-this.left/this.fade : 1, k = w*w*(3-2*w);
    for (const [n, a] of Object.entries(m.actions)) {
      const now = n === this.clip, was = this.before && this.left > 0 && n === this.before.clip;
      a.setEffectiveWeight(now ? k : was ? 1-k : 0); if (now) a.time = this.time % a.getClip().duration; else if (was) a.time = this.before.time % a.getClip().duration;
    }
    m.mixer.update(0);
    for (const o of m.root.children) if (/^(fur|hair|shell)/.test(o.name)) o.visible = this.fur;
  }

  async set(level) {
    if (this.wanted === level) return; this.wanted = level; const m = await this.load(level); if (this.wanted !== level) return;
    if (this.shown) this.shown.root.visible = false; this.shown = m; this.level = level; m.root.visible = true; this.onlevel?.(level, m);
  }

  // The level for the size of the animal on the screen, counted in the pixels really drawn: the same distance is much on a large screen and little on a phone.
  fitting() {
    const px = this.canvas.height/(200*Math.tan(this.camera.fov*Math.PI/360)*this.camera.position.distanceTo(this.orbit.target)), at = much => NEED.filter(n => px*much < n).length;
    this.fits = this.fits === undefined ? at(1) : Math.min(Math.max(this.fits, at(HOLD)), at(1/HOLD)); return Math.max(this.least || 0, this.fits);
  }

  frame(dt) {
    this.time += dt*this.speed; if (this.before) this.before.time += dt*this.speed; this.left = Math.max(0, (this.left || 0)-dt);
    this.set(this.choice === 'auto' ? this.fitting() : this.choice);
    this.orbit.update(); if (!this.shown) return;
    this.pose(this.shown);
    if (this.dish) { const on = this.dish.actions[this.clip] ? this.clip : null; this.dish.root.visible = !!on; for (const o of this.dish.root.children) o.visible = !!on && o.name.startsWith(on); if (on) { this.dish.actions[on].time = this.time % this.dish.actions[on].getClip().duration; for (const [n, a] of Object.entries(this.dish.actions)) a.setEffectiveWeight(n === on ? 1 : 0); this.dish.mixer.update(0); } }
    this.draw(this.camera);
  }

  draw(camera) {
    if (this.back) return this.against(camera);
    const e = camera.matrixWorld.elements, d = new T.Vector3(-.3*e[0]+.6*e[4]+.9*e[8], -.3*e[1]+.6*e[5]+.9*e[9], -.3*e[2]+.6*e[6]+.9*e[10]); d.y += Math.max(0, .85-d.y);      // the sun stands behind the one who looks, as in the stills
    this.shine(d.normalize(), .10);
    this.out(camera);
  }

  // The way to the screen: through the sum of the last pictures.
  out(camera) {
    tick.value = (tick.value+1)%1024; (this.steady ??= new Steady(this.r)).render(this.scene, camera);
  }

  against(camera) {                                      // a low sun behind the animal, a little to one side: what shines through the fur
    const e = camera.matrixWorld.elements, d = new T.Vector3(.45*e[0]-.9*e[8], 0, .45*e[2]-.9*e[10]).normalize().setY(.55), s = this.scene; this.shine(d.normalize(), .04);
    for (const l of this.suns) { l.intensity = 1.5; l.color.setRGB(1, .86, .66); } s.background = dusk; s.environmentIntensity = .30; this.out(camera);
    for (const l of this.suns) { l.intensity = .2; l.color.setRGB(1, 1, 1); } s.background = back; s.environmentIntensity = .88;
  }

  shine(d, wide) {                                         // the lamp from the direction d
    const c = new T.Vector3(.12, .15, 0), side = new T.Vector3(0, 1, 0).cross(d).normalize(), up = d.clone().cross(side);
    for (const l of this.suns) { l.position.copy(d).addScaledVector(side, wide*l.at[0]).addScaledVector(up, wide*l.at[1]).normalize().multiplyScalar(2).add(c); l.target.position.copy(c); l.target.updateMatrixWorld(); }
  }

  // A still of a moment for comparisons: view in degrees, centre in centimetres of the model (z up), size in centimetres.
  async shot(level, clip, time, az, el, c, wide, high, px, file = null) {
    const m = await this.load(level); if (this.shown) this.shown.root.visible = false; this.shown = m; m.root.visible = true; this.wanted = this.level = level; this.clip = clip; this.time = time; this.left = 0; this.pose(m);
    if (this.dish) { this.dish.root.visible = clip in this.dish.actions; for (const o of this.dish.root.children) o.visible = o.name.startsWith(clip); const a = this.dish.actions[clip]; if (a) { a.time = time; for (const [n, b] of Object.entries(this.dish.actions)) b.setEffectiveWeight(n === clip ? 1 : 0); this.dish.mixer.update(0); } }
    const a = az*Math.PI/180, e = el*Math.PI/180, Y = p => new T.Vector3(p[0], p[2], -p[1]), mid = Y(c).multiplyScalar(.01), cam = new T.OrthographicCamera(-wide/200, wide/200, high/200, -high/200, .01, 6);
    cam.position.copy(mid).addScaledVector(Y([Math.sin(a)*Math.cos(e), Math.cos(a)*Math.cos(e), Math.sin(e)]), 3); cam.lookAt(mid); cam.updateMatrixWorld();
    const ratio = this.r.getPixelRatio(), size = this.r.getSize(new T.Vector2()); this.r.setPixelRatio(1); this.r.setSize(Math.round(wide*px), Math.round(high*px), false);
    for (let i = 0; i < 40; i++) { this.r._nodes.nodeFrame.update(); this.draw(cam); }          // pictures to add up; without the first call three.js takes them all for one moment, in which nothing can come to rest
    const b = await new Promise(k => this.canvas.toBlob(k, 'image/png')); this.r.setPixelRatio(ratio); this.r.setSize(size.x, size.y, false);
    if (file) await fetch(file, {method: 'POST', body: b}); return b;
  }
}

export async function start(canvas, folder) {
  const g = new Game(canvas, folder, new URLSearchParams(location.search).get('material') === 'plain'), at = id => document.getElementById(id), note = at('note'), press = (box, b) => { for (const k of box.children) k.setAttribute('aria-pressed', k === b); };
  await g.r.init(); window.game = g;
  const button = (box, text, go, on) => { const b = document.createElement('button'); b.textContent = text; b.setAttribute('aria-pressed', !!on); b.onclick = () => { press(box, b); go(); }; box.append(b); };
  const fit = () => { g.r.setSize(innerWidth, innerHeight, false); g.camera.aspect = innerWidth/innerHeight; g.camera.updateProjectionMatrix(); }; addEventListener('resize', fit); fit();
  g.camera.position.copy(new T.Vector3(.77, .20, -.60).normalize().multiplyScalar(Math.max(1.5, 2.05/g.camera.aspect)).add(g.orbit.target)); g.orbit.update();      // the whole animal, its face to the front, however narrow the window
  const ask = new URLSearchParams(location.search), phone = matchMedia('(pointer: coarse)').matches; g.least = phone ? 1 : 0;      // a phone never loads the heaviest level by itself
  g.play(ask.get('clip') || 'idle'); for (const level of [3, 2, 1]) { await g.set(level); g.pose(g.shown); g.draw(g.camera); }      // the lightest is there first; and each once now, or the page stands still for a moment when it is wanted for the first time
  g.food();
  // For the board this page is shown on: what is on the screen, as a picture with its clip and time.
  window.CLIPS = TITLES; window.live = {get act() { return {name: g.clip}; }, get time() { return g.time; }, picture: type => { g.draw(g.camera); return new Promise(k => canvas.toBlob(k, type)); }};
  for (const n of Object.keys((await g.load(1)).actions)) button(at('clips'), TITLES[n] || n, () => g.play(n), n === g.clip);
  button(at('levels'), '自动', () => g.choice = 'auto', true); [0, 1, 2, 3].forEach(i => button(at('levels'), ['近', '中', '远', '最远'][i], () => g.choice = i));
  g.onlevel = level => [...at('levels').children].forEach((b, i) => b.toggleAttribute('data-shown', i === level+1)); g.onlevel(g.level);      // also under "auto" one sees which level it is
  at('fur').onclick = e => { g.fur = !g.fur; e.target.setAttribute('aria-pressed', g.fur); }; at('back').onclick = e => { g.back = !g.back; e.target.setAttribute('aria-pressed', g.back); }; at('turn').onclick = e => { g.orbit.autoRotate = !g.orbit.autoRotate; e.target.setAttribute('aria-pressed', g.orbit.autoRotate); };
  let last = 0, many = 0, since = 0;
  g.r.setAnimationLoop(t => { const dt = Math.min(.1, (t-last)/1000 || 0); last = t; if (g.hold) return; g.frame(dt); many++; if (t-since > 500) { g.rate = many*1000/(t-since); many = 0; since = t; if (g.shown) note.textContent = `第 ${g.level} 档 · ${(g.shown.triangles/1e4).toFixed(1)} 万个三角形 · 每秒 ${g.rate.toFixed(0)} 帧`; } });
}
