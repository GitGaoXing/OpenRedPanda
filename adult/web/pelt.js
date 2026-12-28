// Light in fur, for cards, single hairs and the skin below them alike, on top of the physical material of three.js, in its shading language (TSL), so that it runs on WebGPU and WebGL 2. A hair mirrors light along a cone round its own direction, gives back light that ran inside it in its own colour,
// and lets light through to the far side (after Marschner 2003 and Karis 2016). What the other hairs take away on the way is in two attributes that game.py writes:
//   _SH    how much hair lies around a point: a, b.xyz; a+b.d towards the direction d, divided by 8
//   _HAIR  xyz: way of the hair, as long as the share of fur is great; w: what COLOR_0 was multiplied with for engines without this material, divided by 2.6. 0 on cards that take their colour from the picture of the coat
//   _COAT  place on the picture of the coat
// Picture of the tufts: brightness of the hair and cover (baseColorTexture), light inside the tuft and slant of the hair (occlusionTexture, red and blue).
import {InterleavedBuffer, InterleavedBufferAttribute, MeshPhysicalNodeMaterial, PhysicalLightingModel} from 'three/webgpu';
import {Fn, abs, floor, positionView, asin, attribute, clamp, cross, dFdx, dFdy, diffuseColor, dot, exp, float, fract, interleavedGradientNoise, int, ivec2, length, log2, mat4, max, min, mix, modelViewMatrix, normalView, normalViewGeometry, normalize,
  positionViewDirection, pow, reference, screenCoordinate, select, smoothstep, sqrt, texture, textureSize, uniform, uv, varying, vec2, vec3, vec4, vogelDiskSample} from 'three/tsl';

export const tick = uniform(0);                         // counts pictures: the pattern of the thinned edges changes with it
// Soft edges of shadows. The filter of three.js reads five places round a point, turned by a pattern that stands still: white fur shows it as dots. Here the pattern changes with every picture and the sum takes it out.
export const soft = Fn(({depthTexture, shadowCoord, shadow}) => {
  const phi = fract(interleavedGradientNoise(screenCoordinate.xy).add(tick.mul(.61803399))).mul(2*Math.PI), wide = reference('radius', 'float', shadow).div(reference('mapSize', 'vec2', shadow)); let all = float(0);
  for (let i = 0; i < 8; i++) all = all.add(texture(depthTexture, shadowCoord.xy.add(vogelDiskSample(i, 8, phi).mul(wide))).compare(shadowCoord.z));
  return all.div(8);
});
const THICK = .5, PI1 = 1/Math.PI;
const lobe = (x, at, wide) => { const q = float(x).sub(at).div(wide); return exp(q.mul(q).mul(-.5)).div(float(wide).mul(2.5066)); };
const FUZZ = .72;      // light through the tips of the hairs at the outline
const SHEEN = .075;                                         // of the light of the sky, where black fur is seen along the skin
const grey = c => dot(c, vec3(.21, .72, .07)), bright = c => dot(c, vec3(.3, .6, .1));
const takes = c => { const y = clamp(bright(c), 0, 1), k = float(.84).add(smoothstep(.2, .5, y).mul(.10)); return mix(vec3(float(1).sub(k.mul(sqrt(y)))), vec3(1).sub(sqrt(clamp(c, 0, 1)).mul(k)), .45); };

// A number from 0 to 1, new with every picture and every layer: a share of cover is rounded up or down to whole samples by it, so that the sum of the pictures is the share itself and no pattern shows.
const any = (at, k) => fract(interleavedGradientNoise(at).add(k.mul(.61803399)).add(fract(positionView.z.mul(173.3)).mul(.7)));
// A direction of the resting animal turned with the bones, as seen by the camera.
function turned(v, mesh) {
  if (!mesh.isSkinnedMesh) return modelViewMatrix.mul(vec4(v, 0)).xyz;
  mesh.skeleton.boneTexture ?? mesh.skeleton.computeBoneTexture();
  const t = texture(mesh.skeleton.boneTexture), i = attribute('skinIndex', 'uvec4'), w = attribute('skinWeight', 'vec4'), size = int(textureSize(t).x);
  const bone = k => { const j = int(k).mul(4), y = j.div(size), x = j.sub(y.mul(size)); return mat4(...[0, 1, 2, 3].map(n => t.load(ivec2(x.add(n), y)))); };
  const q = reference('bindMatrix', 'mat4', mesh).mul(vec4(v, 0)), s = ['x', 'y', 'z', 'w'].map(a => bone(i[a]).mul(q).mul(w[a])).reduce((a, b) => a.add(b));
  return modelViewMatrix.mul(vec4(reference('bindMatrixInverse', 'mat4', mesh).mul(s).xyz, 0)).xyz;
}

class Light extends PhysicalLightingModel {
  constructor(own) { super(); this.own = own; }
  start(b) {
    const {hair, around, tone, inside, slant, kind} = this.own, c = diffuseColor.rgb, w = length(hair.xyz).toVar();
    this.fur = min(1, w.div(.55)).toVar(); const way = select(w.greaterThan(1e-3), hair.xyz.div(max(w, 1e-3)), vec3(0, 1, 0)).toVar();
    const within = kind === 'skin' ? mix(1, pow(inside.mul(1.22), mix(3.2, 1.2, smoothstep(.016, .05, c.r))).mul(mix(.62, 1, smoothstep(.016, .05, c.r))), smoothstep(.2, .8, w)) : mix(pow(inside, 2).mul(.67).add(.18), inside, smoothstep(.016, .05, c.r));
    // In black fur the roots are dark and the gloss is faint, but not more than this, or single hairs that lie higher shine alone as grey flecks.
    this.shade = vec3(mix(1, within, float(1).sub(smoothstep(.2, .5, c.g).mul(.7)))).toVar();
    this.way = kind !== 'hair' ? normalize(way.mul(sqrt(max(0, float(1).sub(slant.mul(slant))))).add(normalize(cross(way, positionViewDirection)).mul(slant).mul(.8))).toVar() : way;
    this.around = around.toVar(); this.much = takes(c).toVar(); this.inner = pow(max(c, 1e-4), vec3(.75)).toVar(); this.brown = smoothstep(.01, .08, c.r).toVar();
    // One looks into fur between its hairs, and it is dark there: most where one looks straight down on it or along the hairs from their tips, least against them. White and grey fur lights its own depth and stays as it is. Measured against the stills from all round (match.py).
    const flat = dot(normalView, positionViewDirection), mean = kind === 'hair' ? mix(-.5, .5, smoothstep(.1, .55, flat)) : .5;       // single hairs at the outline shine enough of themselves
    const seen = max(0, flat.sub(.35)).mul(2.1).add(max(0, dot(this.way, positionViewDirection).add(.6)).mul(1.15)).sub(mean), most = max(c.r, max(c.g, c.b)), white = smoothstep(.45, .7, min(c.r, min(c.g, c.b)).div(max(most, 1e-4))).mul(smoothstep(.04, .12, most));
    this.shade.assign(this.shade.mul(exp(pow(this.much, vec3(1.5)).mul(seen).mul(this.fur).mul(float(1).sub(white)).negate())));
    super.start(b);
  }
  // The skin is fur in part, and the whiskers among the cards of the face are no fur: there the plain light of three.js is worked out too.
  both(o, plain, fur) {
    if (!this.own.bare) return fur(o);
    const parts = () => ({directDiffuse: vec3(0).toVar(), directSpecular: vec3(0).toVar(), indirectDiffuse: vec3(0).toVar(), indirectSpecular: vec3(0).toVar()}), a = parts(), b = parts(), on = this.fur.greaterThanEqual(.01); plain(a); fur(b);
    for (const k in a) o[k].addAssign(select(on, b[k], a[k]));
  }
  direct(data, b) { this.both(data.reflectedLight, o => super.direct({...data, reflectedLight: o}, b), o => this.sun(data.lightDirection, data.lightColor, o)); }
  sun(l, colour, o) {
    const {way, around, much, inner, brown, shade} = this, c = diffuseColor.rgb, v = positionViewDirection, n = normalView, day = colour.mul(PI1).mul(shade).toVar();
    const tl = dot(way, l).toVar(), tv = dot(way, v).toVar(), sl = sqrt(max(0, float(1).sub(tl.mul(tl)))).toVar(), sv = sqrt(max(.0025, float(1).sub(tv.mul(tv)))), deep = max(0, around.x.add(dot(around.yzw, l))).mul(THICK).toVar();
    const left = exp(much.mul(deep).mul(-1.5)).toVar(), a = asin(clamp(tl, -1, 1)).add(asin(clamp(tv, -1, 1))).toVar(), past = max(0, dot(l, v).sub(tl.mul(tv)).negate().div(max(sl.mul(sv), .05))).toVar(), nl = dot(n, l).toVar();
    o.directDiffuse.addAssign(day.mul(c).mul(left).mul(mix(sl.mul(.9), max(0, nl.add(.35).div(1.35)), .6)));
    o.directSpecular.addAssign(day.mul(sl).mul(vec3(mix(.057, .1125, brown).mul(lobe(a, .10, mix(.34, .18, brown))).mul(left.g).mul(smoothstep(-.35, .3, nl))).add(inner.mul(lobe(a, -.16, .30)).mul(left).mul(.16))));
    o.directSpecular.addAssign(day.mul(sl).mul(inner).mul(past.mul(past)).mul(2.2).mul(exp(much.mul(deep).mul(-1.1))).mul(lobe(a, 0, .5)));
  }
  indirect(b) {
    const x = b.context, o = x.reflectedLight, {irradiance, radiance} = x;
    this.both(o, p => { x.reflectedLight = p; super.indirect(b); x.reflectedLight = o; }, p => this.sky(irradiance, radiance, p));
  }
  sky(irradiance, radiance, o) {
    const {around, shade} = this, c = diffuseColor.rgb, much = this.much.mul(.85).toVar(), side = length(around.yzw).toVar(); let open = vec3(0), all = 0;
    for (let i = 0; i < 4; i++) { const q = 1-.5*i, w = 1+.6*q; open = open.add(exp(much.mul(max(0, around.x.sub(side.mul(Math.min(.85, Math.max(-.75, q))))).mul(-THICK))).mul(w)); all += w; }
    open = open.div(all).toVar(); const rim = pow(float(1).sub(max(dot(normalView, positionViewDirection), 0)), 3);
    const fuzz = pow(float(1).sub(abs(dot(normalView, positionViewDirection))), 1.6), pale = smoothstep(.12, .35, min(c.r, min(c.g, c.b)));      // seen along the skin the tips of the hairs stand against the light: it comes through them
    o.indirectDiffuse.addAssign(c.mul(2).mul(irradiance).mul(PI1).mul(shade).mul(open).mul(float(1).add(fuzz.mul(float(1).sub(pale)).mul(FUZZ))).add(pow(max(c, 1e-4), vec3(.75)).mul(irradiance).mul(PI1).mul(fuzz).mul(float(1).sub(pale)).mul(.144)));
    // The tips of black hairs shine grey there, or its outline is cut out of the picture. Not where the body stands before the sky: the fur between belly and thigh is black.
    const most = max(c.r, max(c.g, c.b)), aslant = float(1).sub(abs(dot(normalView, positionViewDirection)));
    o.indirectSpecular.addAssign(irradiance.mul(PI1).mul(pow(aslant, 4)).mul(open).mul(open).mul(SHEEN).mul(smoothstep(.05, .015, most)).mul(this.fur).mul(vec3(1, .93, .98)));
    o.indirectSpecular.addAssign(radiance.mul(open).mul(rim.mul(pow(max(c, 1e-4), vec3(.6))).mul(.05).add(.0081)).mul(shade).add(radiance.mul(.0047).mul(open.mul(.45).add(.55)).mul(clamp(dot(c, vec3(.33)).div(.009), .35, 1.6))));
  }
}

class Pelt extends MeshPhysicalNodeMaterial {
  setupLightingModel() { return new Light(this.own); }
  customProgramCacheKey() { return super.customProgramCacheKey()+this.own.key; }
}

// WebGPU promises 8 buffers per corner and a card would need 9: the two attributes of the light share one.
function join(g) {
  const a = g.attributes._hair, b = g.attributes._sh; if (a.isInterleavedBufferAttribute) return;
  const all = new a.array.constructor(8*a.count); for (let i = 0; i < a.count; i++) { all.set(a.array.subarray(4*i, 4*i+4), 8*i); all.set(b.array.subarray(4*i, 4*i+4), 8*i+4); }
  const both = new InterleavedBuffer(all, 8); g.setAttribute('_hair', new InterleavedBufferAttribute(both, 4, 0, a.normalized)); g.setAttribute('_sh', new InterleavedBufferAttribute(both, 4, 4, b.normalized));
}

let count = 0;
// Makes a material of the .glb into fur. `kind`: 'card', 'hair' or 'skin'; `coat`: the picture of the coat, which is that of the skin. The edges of the hairs go to the samples of a pixel and change a little with every picture: steady.js adds the pictures up.
export function pelt(old, kind, coat, mesh) {
  const shell = kind === 'shell'; if (shell) kind = 'skin';
  const m = new Pelt(), card = kind === 'card'; join(mesh.geometry); for (const k in old) if (k !== 'uuid' && k !== 'id') m[k] = old[k];
  Object.assign(m, {sheen: 0, vertexColors: false, alphaTest: 0, transparent: false});
  const painted = attribute('color', 'vec4').rgb, hair = varying(vec4(turned(attribute('_hair', 'vec4').xyz, mesh), attribute('_hair', 'vec4').w)), sh = attribute('_sh', 'vec4'), around = varying(vec4(sh.x.mul(8), turned(sh.yzw.mul(8), mesh)));
  let tone = float(1), inside = float(1), slant = float(0), first = m.map && !card ? texture(m.map, uv()).rgb : vec3(1);
  if (card) {
    const tuft = texture(m.map, uv()).bias(-1), more = texture(m.aoMap, uv()).bias(-1), at = uv().mul(2048);
    tone = tuft.r.mul(select(uv().y.greaterThan(.75), 1.3, 2.6)).toVar(); inside = more.r.toVar(); slant = more.b.mul(2).sub(1).toVar(); first = tuft.rgb;
    const far = max(0, log2(max(dot(dFdx(at), dFdx(at)), dot(dFdy(at), dFdy(at)))).mul(.5)), a = clamp(tuft.a.mul(1.08), 0, 1).toVar();
    const grain = any(screenCoordinate.xy, tick);        // the samples of a pixel know five steps of cover: the pictures that add up fill in what lies between
    m.maskNode = a.greaterThanEqual(.02); m.opacityNode = floor(a.mul(4).add(grain)).div(4).clamp(0, 1); m.alphaToCoverage = true;
    m.aoMap = null;
  }
  if (kind === 'skin' && m.aoMap) { const more = texture(m.aoMap, uv()).bias(-.7); inside = more.r.toVar(); slant = more.b.mul(2).sub(1).mul(1.7).clamp(-.9, .9).toVar(); m.aoMap = null; }
  if (shell) {                                             // cut out where the hair does not reach up to this layer
    const flat = abs(dot(normalize(normalViewGeometry), positionViewDirection)), a = texture(m.map, uv()).bias(-.5).a.mul(attribute('color', 'vec4').a).sub(old.alphaTest).sub(smoothstep(.45, .12, flat).mul(.5)), w = max(length(vec2(dFdx(a), dFdy(a))), .004), c = clamp(a.div(w).add(.5), 0, 1).toVar();
    const grain = any(screenCoordinate.xy, tick);
    m.maskNode = c.greaterThanEqual(.04); m.opacityNode = floor(c.mul(4).add(grain)).div(4).clamp(0, 1); m.alphaToCoverage = true;
  }
  m.colorNode = Fn(() => {
    const own = card ? texture(coat, varying(attribute('_coat', 'vec2'))).bias(2).rgb : first.mul(painted), base = first.mul(vec3(old.color.r, old.color.g, old.color.b));
    const c = select(hair.w.greaterThan(.01), base.mul(painted).div(max(hair.w, .01).mul(2.6)), own).toVar(), y = grey(c).toVar(), lit = mix(pow(tone, 2.2), tone, smoothstep(.012, .04, y)).toVar();      // in black fur only the brightness tells one hair from the next
    c.assign(pow(max(c, 1e-5), vec3(float(1).sub(clamp(lit.sub(1), -1, 1).mul(1.6*.16))))); c.assign(min(c.mul(y).mul(lit).div(max(grey(c), 1e-5)), vec3(.92)));
    c.mulAssign(float(1).sub(smoothstep(.25, .6, c.b).mul(kind === 'hair' ? .24 : .27)));
    return vec4(max(mix(vec3(grey(c)), c, .97), 0), 1);
  })();
  if (kind !== 'skin') m.normalNode = normalViewGeometry;       // both sides are lit like the skin below
  const h = mesh.geometry.attributes._hair; let bare = false; for (let i = 0; i < h.count && !bare; i++) bare = Math.hypot(h.getX(i), h.getY(i), h.getZ(i)) < .0055;
  m.own = {hair, around, tone, inside, slant, kind, bare, key: `pelt ${kind} ${count++}`}; return m;
}
