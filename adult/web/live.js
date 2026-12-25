// The red panda drawn live from the files of web.py: surfaces from patterns of movement, hair carried by the surface. Plain WebGL 2, no libraries.
// Two ways to draw. While it moves, every frame is complete: one sun, and for the light of the sky how deep each point lies in the coat. When it stands still, one frame after another
// is added up, each with the light from one direction of the sky and its own shadows and with the picture shifted by a part of a pixel: the sum comes close to a rendered still.
const WIDE = 1024, SHADOW = 4096, REACH = 419, HAIR = .0032, STILL = 160;       // width of the data textures, of a shadow map; its depth in cm; radius of a common hair; frames that make a still

// ---------------------------------------------------------------- small helpers
const sub = (a, b) => a.map((x, i) => x-b[i]), add = (a, b, k = 1) => a.map((x, i) => x+k*b[i]), dot = (a, b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const unit = a => { const n = Math.hypot(...a) || 1; return a.map(x => x/n); }, cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
function times(a, b) { const o = new Float32Array(16); for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k*4+j]*b[i*4+k]; o[i*4+j] = s; } return o; }
function lookFrom(eye, x, y, z) { return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]); }
function lens(tall, aspect, near, far) { const f = 1/Math.tan(tall/2); return new Float32Array([f/aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far+near)/(near-far), -1, 0, 0, 2*far*near/(near-far), 0]); }
function flat(w, near, far) { return new Float32Array([1/w, 0, 0, 0, 0, 1/w, 0, 0, 0, 0, -2/(far-near), 0, 0, 0, -(far+near)/(far-near), 1]); }

const TYPES = {f4: Float32Array, u4: Uint32Array, i2: Int16Array, u1: Uint8Array};
async function load(url, parts, progress) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const total = +r.headers.get('Content-Length') || 0; let got = 0;
  const count = new TransformStream({transform(c, t) { got += c.byteLength; progress?.(got, total); t.enqueue(c); }});
  const all = await new Response(r.body.pipeThrough(count).pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const out = {};
  for (const [k, p] of Object.entries(parts)) out[k] = new TYPES[p.type](all, p.at, p.shape.reduce((a, b) => a*b, 1));
  return out;
}

// ---------------------------------------------------------------- shaders
const HEAD = `#version 300 es
precision highp float; precision highp int; precision highp isampler2DArray; precision highp usampler2D; precision highp sampler2DShadow;
`;
const FULL = HEAD+`void main() { vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1)*4.-1.; gl_Position = vec4(p, 0, 1); }`;
const SHAPE = HEAD+`
uniform isampler2DArray pattern, pattern2; uniform sampler2D mean, mean2;
uniform float weight[64], weight2[64]; uniform int count, count2; uniform float blend;
out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec3 v = texelFetch(mean, p, 0).xyz;
  for (int k = 0; k < count; k++) v += weight[k]*vec3(texelFetch(pattern, ivec3(p, k), 0).xyz);
  if (blend > 0.) {
    vec3 w = texelFetch(mean2, p, 0).xyz;
    for (int k = 0; k < count2; k++) w += weight2[k]*vec3(texelFetch(pattern2, ivec3(p, k), 0).xyz);
    v = mix(v, w, blend);
  }
  o = vec4(v, 1);
}`;
const FETCH = `
uniform highp sampler2D place, normals;
ivec2 cell(uint i) { return ivec2(int(i) % ${WIDE}, int(i)/${WIDE}); }
vec3 at(uint i) { return texelFetch(place, cell(i), 0).xyz; }
`;
const NORMAL = HEAD+FETCH+`
uniform usampler2D ring;
out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  uvec4 r = texelFetch(ring, p, 0);
  vec3 v = texelFetch(place, p, 0).xyz;
  vec3 n = cross(at(r.x)-v, at(r.y)-v)+cross(at(r.z)-v, at(r.w)-v);
  o = vec4(n/max(length(n), 1e-9), 1);
}`;
const LIGHT = `
uniform vec3 sun, eye, beam; uniform sampler2D shadow, shadow2; uniform mat4 fromSun, fromSky; uniform float soft, salt; uniform bool sum;
vec3 sky(float z) {                               // overcast: bright above, dimmer at the horizon, little light from the ground
  float t = z*.5+.5;
  vec3 low = vec3(.36, .34, .315), mid = vec3(.78, .775, .76), high = vec3(.90, .88, .86);
  return t < .55 ? mix(low, mid, smoothstep(.45, .55, t)) : mix(mid, high, (t-.55)/.45);
}
vec3 around(vec3 n) { return (sky(n.z*.72)*.6+sky(n.z*.2)*.4); }
// Share of the light of a direction that gets through what lies before \`p\`, which weakens it by \`much\` per centimetre.
vec3 through(sampler2D map, mat4 from, vec3 p, vec3 much, float shy, float wide, int n) {
  vec4 q = from*vec4(p, 1); vec3 s = q.xyz*.5+.5, all = vec3(0);
  if (any(lessThan(s.xy, vec2(0))) || any(greaterThan(s, vec3(1, 1, .999)))) return vec3(1);
  float a = fract(sin(dot(gl_FragCoord.xy+salt, vec2(12.9898, 78.233)))*43758.5453)*6.2832;
  for (int i = 0; i < n; i++) {
    float r = wide*sqrt((float(i)+.5)/float(n)), b = a+float(i)*2.39996;
    all += exp(-much*max(0., (s.z-texture(map, s.xy+r*vec2(cos(b), sin(b))).r)*${REACH}.-shy));
  }
  return all/float(n);
}
vec3 shown(vec3 c) { c = max(c, 0.); return mix(12.92*c, 1.055*pow(c, vec3(1./2.4))-.055, step(.0031308, c)); }
vec3 linear(vec3 c) { return mix(c/12.92, pow((c+.055)/1.055, vec3(2.4)), step(.04045, c)); }
`;
const SURFACE_V = HEAD+FETCH+`
layout(location=0) in uint id; layout(location=1) in vec4 tone; layout(location=2) in vec4 extra; layout(location=3) in vec4 more;
uniform mat4 view;
out vec3 p, n, c; out vec4 e, m; out float rough;
void main() {
  p = at(id); n = texelFetch(normals, cell(id), 0).xyz; c = tone.rgb; rough = tone.a; e = extra; m = more;
  gl_Position = view*vec4(p, 1);
}`;
const SURFACE_F = HEAD+LIGHT+`
in vec3 p, n, c; in vec4 e, m; in float rough;
uniform int kind; uniform vec3 plain; uniform float bare, away; uniform vec2 shut; uniform vec3 up, glintA[2], glintB[2];
out vec4 o;
float hash(vec3 q) { q = fract(q*.3183099+.1); q *= 17.; return fract(q.x*q.y*q.z*(q.x+q.y+q.z)); }
float noise(vec3 x) { vec3 i = floor(x), f = fract(x); f = f*f*(3.-2.*f);
  return mix(mix(mix(hash(i), hash(i+vec3(1,0,0)), f.x), mix(hash(i+vec3(0,1,0)), hash(i+vec3(1,1,0)), f.x), f.y), mix(mix(hash(i+vec3(0,0,1)), hash(i+vec3(1,0,1)), f.x), mix(hash(i+vec3(0,1,1)), hash(i+vec3(1,1,1)), f.x), f.y), f.z); }
float cells(vec3 x) { vec3 i = floor(x), f = fract(x); float d = 1.; for (int a = -1; a <= 1; a++) for (int b = -1; b <= 1; b++) for (int g = -1; g <= 1; g++) { vec3 k = vec3(a, b, g), h = k+vec3(hash(i+k), hash(i+k+7.3), hash(i+k+3.1))-f; d = min(d, dot(h, h)); } return sqrt(d); }
void main() {
  gl_FragDepth = away > .5 ? 1. : gl_FragCoord.z;
  if (kind == 3) { o = vec4(.0012, .0004, .0004, 1); return; }          // the open mouth, before its inside is drawn
  vec3 to = normalize(eye-p), N = normalize(n); float wet = 0., nose = 0.;
  if (kind != 1) N = gl_FrontFacing ? N : -N; else if (dot(N, to) < 0.) N = -N;
  vec3 col = linear(c), glow = vec3(0); float shine = .04;
  if (kind == 2) {                                // eye: a pupil that melts into the dark iris; the light gathers low in it
    int s = m.w > .5 ? 1 : 0;
    vec3 d = normalize(m.xyz); float a = acos(clamp(d.x, -1., 1.)), t = atan(d.z, d.y);
    float rays = 1.+.14*sin(23.*t+2.*sin(5.*t))*sin(41.*t+1.)+.07*sin(97.*t), high = clamp(a/.75, 0., 1.)*sin(t);
    vec3 iris = 1.6*vec3(.036, .0165, .0098)*rays*clamp(1.-.62*high, .25, 1.7);
    col = .0012+(iris-.0012)*(.16+.84*clamp((a-.33)/.23, 0., 1.))*(1.-.72*clamp((a-.72)/.2, 0., 1.));
    vec3 r = reflect(-to, N); float g = noise(r*5.);
    float one = dot(r, glintA[s])+.05*(g-.5), two = dot(r, glintB[s])+.34*(g-.5);
    glow = vec3(1.1)*smoothstep(.962, .986, one)+vec3(.23, .245, .29)*(.10*smoothstep(.45, .90, two)+.42*smoothstep(.85, 1.06, two));
    float cover = smoothstep(.55, .92, s == 0 ? shut.x : shut.y); glow *= 1.-cover; col = mix(col, vec3(.004, .003, .003), cover);
  }
  if (kind == 0) {
    wet = e.y*(1.-clamp(1.3*shut.x, 0., 1.))+e.z*(1.-clamp(1.3*shut.y, 0., 1.));
    col = mix(col, vec3(.03, .027, .03), wet);
    nose = clamp(2.*e.x-1., 0., 1.);
    if (nose > .02) {                             // leather of the nose
      vec3 q = vec3(m.zw, m.z*m.w*.3);
      float g = cells(q*24.);
      vec3 r = reflect(-to, normalize(N+.35*vec3(noise(q*26.)-.5, noise(q*26.+9.)-.5, noise(q*26.+5.)-.5)));
      float b = dot(r, up)+.45*(g-.5);
      vec3 sheen = mix(vec3(.003), vec3(.035, .037, .052), smoothstep(.35, .80, b)); sheen = mix(sheen, vec3(.085, .09, .12), smoothstep(.8, 1., b)); sheen = mix(sheen, vec3(.16, .165, .20), smoothstep(1., 1.12, b));
      glow += nose*sheen;
    }
  }
  float s = max(dot(N, sun), 0.), day = through(shadow, fromSun, p, vec3(9), .10, soft, sum ? 4 : 8).x;
  if (kind == 1) shine = .03;
  if (bare < .5 && kind == 0) col *= mix(1., .35+1.1*noise(vec3(m.z*55., m.w*14., 3.)), clamp(1.-3.*max(e.x, max(e.y, e.z)), 0., 1.));        // short down on the skin between the hairs
  if (bare > .5 && kind == 0) col = mix(plain, col, smoothstep(.1, .5, e.x));
  if (kind == 0) shine = bare > .5 ? .03 : .008+.05*max(wet, nose);
  vec3 fall = sum ? 4.*sky(beam.z)*max(dot(N, beam), 0.)*through(shadow2, fromSky, p, vec3(9), .10, soft, 4).x
                  : around(N)*mix(.30, 1., through(shadow2, fromSky, p, vec3(4), .12, .02, 6).x)*(kind == 1 ? .75 : 1.);
  vec3 out_ = col*(kind == 2 ? .55 : 1.)*(1.38*fall+.99*s*day/3.1416)+glow;
  if (kind != 2) { vec3 h = normalize(sun+to); float f = pow(max(dot(N, h), 0.), mix(90., 12., rough)); out_ += shine*f*day*(1.2-rough)*2.; }
  if (!(dot(out_, vec3(1)) < 1e4)) out_ = vec3(0);
  o = vec4(max(out_, 0.), 1);
}`;
const HAIR_V = HEAD+FETCH+`
layout(location=0) in uvec3 corner;
layout(location=1) in vec4 p0; layout(location=2) in vec4 p1; layout(location=3) in vec4 p2; layout(location=4) in vec4 p3; layout(location=5) in vec4 p4;
layout(location=6) in vec4 root; layout(location=7) in vec4 middle; layout(location=8) in vec4 tip; layout(location=9) in vec4 longA; layout(location=10) in vec4 longB;
uniform mat4 view; uniform vec3 eye; uniform float most, thick, mouth, pixel, fine, amount, first, total, seed, copies, deep; uniform bool bySun; uniform int steps;
out vec3 p, t, n, c; out float cover, s, under; flat out float stiff, chance;
float grown() {                                   // length of the hair at this opening of the mouth
  if (mouth <= 0.) return longA.x;
  float a[8] = float[8](0., 1., 3., 6., 10., 15., 20., 26.), l[8] = float[8](longA.x, longA.y, longA.z, longA.w, longB.x, longB.y, longB.z, longB.w);
  for (int i = 1; i < 8; i++) if (mouth <= a[i]) return mix(l[i-1], l[i], (mouth-a[i-1])/(a[i]-a[i-1]));
  return l[7];
}
void main() {
  int k = gl_VertexID >> 1; float side = float(gl_VertexID & 1)*2.-1.;
  stiff = root.a; chance = p4.w; s = float(k)/float(steps); gl_Position = vec4(2, 2, 2, 1);
  float L = grown(), rank = total > 0. ? (float(gl_InstanceID)+first+.5)/total : fract(float(gl_InstanceID)*.61803399);
  if (L < .02) return;
  vec3 a = at(corner.x), b = at(corner.y), d = at(corner.z), x = normalize(b-a), z = normalize(cross(x, d-a));
  mat3 F = mat3(x, cross(z, x), z); vec3 o = (a+b+d)/3.;
  n = texelFetch(normals, cell(corner.x), 0).xyz;
  vec4 q[5] = vec4[5](p0, p1, p2, p3, p4);
  if (seed > 0.) {                                // another hair of the same kind beside it
    vec4 h = fract(vec4(.7548777, .5698403, .8191725, .6710436)*(float(gl_InstanceID)*seed+first+7.*seed)+chance);
    float w = (h.z-.5)*.36, e = .82+.3*h.w; mat2 R = mat2(cos(w), sin(w), -sin(w), cos(w));
    vec3 q0 = q[0].xyz; vec2 off = (h.xy-.5)*.12/most;
    for (int i = 0; i < 5; i++) { vec3 v = q[i].xyz-q0; v.xy = R*v.xy; q[i].xyz = q0+vec3(off, 0)+v*e; }
  }
  vec3 r = o+F*q[0].xyz*most, look = bySun ? eye : normalize(eye-r);
  float one = pixel*(bySun ? 1. : (view*vec4(r, 1)).w);                    // a pixel, in centimetres, at the root
  // Hairs finer than a pixel: draw as many fewer as they are too fine, and those wider. Whiskers stand alone and turn pale instead.
  float some = min(amount, clamp(${HAIR}/(one*fine), .02, 1.));
  if (stiff < .9 && rank > some*1.12) return;
  if (stiff < .4 && dot(n, look) < -.62) return;
  float at4 = s*4.; int i = min(int(at4), 3); float g = at4-float(i);      // a smooth curve through the five points
  vec3 A = q[max(i-1, 0)].xyz, B = q[i].xyz, C = q[i+1].xyz, D = q[min(i+2, 4)].xyz;
  if (i == 0) A = 2.*B-C; if (i == 3) D = 2.*C-B;
  vec3 v = .5*(2.*B+g*(C-A+g*(2.*A-5.*B+4.*C-D+g*(3.*(B-C)+D-A)))), w = .5*(C-A+g*(2.*(2.*A-5.*B+4.*C-D)+g*3.*(3.*(B-C)+D-A)));
  t = normalize(F*w+1e-6*x);
  p = r+F*(v-q[0].xyz)*most*L;
  // The ground bends hair over: what would stand below it lies on it, spread outwards, each hair at a height of its own.
  float lie = .06+.32*fract(chance*7.77), rise = 1./(1.+exp(-(p.z-lie)/.2)), up = rise > .999 ? 0. : lie+.2*log(1.+exp((p.z-lie)/.2))-p.z;
  if (up > 0.) {
    vec2 out2 = t.xy+.8*n.xy+1e-4; out2 /= length(out2);
    p += vec3(.7*up*out2, up); t = normalize(vec3(t.xy+.7*(1.-rise)*max(-t.z, 0.)*out2, t.z*rise)+1e-6*x);
  }
  c = s < .5 ? mix(root.rgb, middle.rgb, s*2.) : mix(middle.rgb, tip.rgb, s*2.-1.);
  under = deep*(s < .5 ? mix(q[1].w, q[2].w, s*2.) : mix(q[2].w, q[3].w, s*2.-1.));
  float form = stiff > .9 ? (s < .3 ? mix(1., .68, s/.3) : mix(.68, .09, (s-.3)/.7)) : s < .5 ? mix(.7, .8, s*2.) : s < .8 ? mix(.8, 1., (s-.5)/.3) : mix(1., .25, (s-.8)/.2);
  float half_ = p0.w*thick*form*(stiff > .9 ? 1. : pow(some*copies, -.7));
  cover = stiff > .9 ? clamp(half_/(one*fine), 0., 1.) : 1.;
  half_ = max(half_, one*fine*(stiff > .9 || s < .99 ? 1. : .4))*(stiff > .9 ? 1. : smoothstep(0., .12, some*1.12-rank));
  vec3 to = bySun ? eye : normalize(eye-p), over = cross(t, to); over /= max(length(over), 1e-4);
  gl_Position = view*vec4(p+over*side*half_, 1);
}`;
const HAIR_F = HEAD+LIGHT+`
in vec3 p, t, n, c; in float cover, s, under; flat in float stiff, chance;
out vec4 o;
float lobe(float x, float at, float wide) { x = (x-at)/wide; return exp(-.5*x*x)/(wide*2.5066); }
void main() {
  vec3 T = normalize(t), N = normalize(n), to = normalize(eye-p), col = linear(c);
  float bright = dot(col, vec3(.3, .6, .1)), pale = stiff > .9 ? 0. : smoothstep(.2, .55, bright);
  // Pale hair lets most light through, the more so towards its tip: over dark fur it fades out instead of standing there white. In a still chance decides anew in every frame, in motion once for each hair.
  float dense = 1.-pale*mix(.55, 1., smoothstep(.35, 1., s));
  if (dense < (sum ? fract(sin(dot(gl_FragCoord.xy+salt*1.37, vec2(12.9898, 78.233))+chance*91.7)*43758.5453) : .7*fract(chance*7.31))) discard;
  // light that goes round in a coat of colour comes out brighter and paler than from a single hair
  col = mix(col, mix(pow(col, vec3(.88))*1.07, col*.95, smoothstep(.30, .60, bright)), smoothstep(.008, .04, bright));
  if (stiff > .9) col = min(linear(c), vec3(.80, .78, .74));         // whiskers are white, the bristles of the brow dark
  if (stiff > .47 && stiff < .9) col = mix(col, vec3(dot(col, vec3(.3, .6, .1))), .5)*.92;           // the lock and the wisps of the ear
  if (stiff > .4 && stiff < .47) col *= .65;                         // the wisps stand in the shade of the hollow
  // A hair weakens the light behind it by its own colour: white fur glows through and through, dark fur is black a little below its surface.
  if (!sum && stiff < .4) col *= 1.+.22*pale;                          // moving, a pale hair is solid and lets no light through to its neighbours
  col *= mix(vec3(1), vec3(1.10, 1.276, 1.122), smoothstep(3., 4.4, col.r/max(col.g, 1e-3))*(1.-step(.9, stiff)));      // light that has gone through many red hairs comes out more orange
  vec3 much = 6.5*(1.-(.84+.16*pale)*sqrt(clamp(col, 0., 1.)));
  float tl = dot(T, sun), tv = dot(T, to), sl = sqrt(max(0., 1.-tl*tl)), sv = sqrt(max(0., 1.-tv*tv));
  vec3 day = stiff > .9 ? vec3(1) : through(shadow, fromSun, p, much, .06, soft, 4);
  vec3 fall, glow; float gleam;
  float dull = smoothstep(.002, .30, dot(col, vec3(.3, .6, .1)));
  if (sum) {
    float bl = dot(T, beam), bs = sqrt(max(0., 1.-bl*bl));
    vec3 way = stiff > .9 ? vec3(.5) : through(shadow2, fromSky, p, much, .06, soft, 4);
    float face = dot(N, beam); fall = 2.5465*sky(beam.z)*mix(bs, .64*(.5+max(face, -.5)), .6*pale)*way;
    float past = -(dot(beam, to)-bl*tv)/max(bs*sv, .05);        // 1: the light comes from behind the hair and shines through it
    glow = sky(beam.z)*bs*pow(way, vec3(.4))*pow(max(past, 0.), 1.5)*(.06+pow(1.-max(dot(N, to), 0.), 2.));
    gleam = 1.6*bs*sky(beam.z).x*way.x*lobe(asin(clamp(bl, -1., 1.))+asin(clamp(tv, -1., 1.)), .07, .30);
  } else {
    vec3 F = normalize(N-T*dot(N, T)*.6+T*.10); if (stiff > .4) F = normalize(to-T*tv+vec3(0, 0, .5));
    float open = stiff > .9 ? 1. : mix(.62, 1., through(shadow2, fromSky, p, vec3(2.2), .25, .012, 3).x);
    fall = mix(.78, .90, pale)*around(F)*exp(-much*(under*.42+.07))*open;
    gleam = .42*around(F).x*exp(-much.x*under*.6)*open;
    glow = .03*pow(1.-max(dot(N, to), 0.), 3.)*sky(.5-.5*dot(N, to))*exp(-much*under*.3)*open;
  }
  float shine = lobe(asin(clamp(tl, -1., 1.))+asin(clamp(tv, -1., 1.)), .07, .28)*sl;
  // from the sky and the sun; light from behind that shines through; gleam
  vec3 out_ = col*(1.0764*fall+.2757*sl*day)+(stiff > .9 ? 0. : mix(10., 26., smoothstep(.45, .80, bright)))*pow(max(col, 0.), vec3(.72))*glow+(.014+.030*dull)*(1.38*gleam+.45*shine*day.x);
  if (!(dot(out_, vec3(1)) < 1e4)) discard;            // no number: it would stay in the sum of a still
  // The floor keeps the light from the hair below the animal, not from the fringe that lies on it in the open.
  if (p.z < 1.3) out_ *= mix(sum ? (beam.z < 0. ? .12 : .55) : mix(.12, .85, through(shadow2, fromSky, p, vec3(1.2), .5, .004, 2).x), 1., smoothstep(0., 1.3, p.z));
  o = vec4(out_*mix(.90, 1.08, chance), cover*(stiff > .9 ? .9 : sum ? 1. : mix(.61, 1., dense)));
}`;
const DARK_V = HEAD+FETCH+`
layout(location=0) in uint id; uniform mat4 view;
void main() { gl_Position = view*vec4(at(id), 1); }`;
const DARK_F = HEAD+`void main() {}`;
const FLOOR_V = HEAD+`uniform mat4 view; uniform vec3 mid; out vec3 p; void main() { vec2 q = vec2(gl_VertexID & 1, gl_VertexID >> 1)*2.-1.; p = vec3(mid.xy+q*600., 0); gl_Position = view*vec4(p, 1); }`;
const FLOOR_F = HEAD+LIGHT+`
in vec3 p; uniform float run, marks, level; uniform vec3 mid, back; out vec4 o;
void main() {
  float r = length(p.xy-mid.xy), dark = 1.;
  if (sum) dark = .84*level*sky(beam.z).x*max(beam.z, 0.)*through(shadow2, fromSky, p, vec3(3), .05, soft, 4).x+.16*through(shadow, fromSun, p, vec3(3), .05, soft, 4).x;
  else if (r < 160.) {
    float near = 0.;
    for (int i = 0; i < 10; i++) { float b = float(i)*2.39996, d = 1.2+11.*sqrt(float(i)/10.); near += 1.-through(shadow2, fromSky, p+vec3(d*cos(b), d*sin(b), .1), vec3(3), .05, .004, 2).x; }
    float touch = 0.;                                 // darkest beside something low that lies on it; the map knows only the topmost point, so a body on its legs does not count
    for (int i = 0; i < 6; i++) {
      float b = float(i)*2.39996+1., d = 2.4*sqrt((float(i)+.5)/6.); vec3 q = (fromSky*vec4(p+vec3(d*cos(b), d*sin(b), 0), 1)).xyz*.5+.5;
      float over = (q.z-texture(shadow2, q.xy).r)*${REACH}.; touch += smoothstep(.2, .8, over)*smoothstep(28., 14., over);
    }
    dark = (1.-.12*(1.-through(shadow, fromSun, p, vec3(3), .05, soft*1.6, 8).x)-.40*pow(near/10., 1.2))*(1.-.42*pow(touch/6., 1.5));
  }
  vec2 g = vec2(p.x+run, p.y)/10.; vec2 f = abs(fract(g)-.5); float dots = smoothstep(.030, .018, length(f))*marks*smoothstep(95., 30., r);
  o = vec4(back*dark*(1.-.22*dots), 1);
}`;
const BACK_F = HEAD+LIGHT+`uniform vec3 back; out vec4 o; void main() { o = vec4(back, 1); }`;
const SHOW_F = HEAD+LIGHT+`uniform sampler2D now, before; uniform float ratio, part, many; out vec4 o;
void main() {                                     // the finished picture: the moving one made smaller to the screen, the sum of the still one over it
  vec2 m = gl_FragCoord.xy*ratio; vec3 a = vec3(0); float all = 0.; ivec2 most = textureSize(now, 0)-1;
  for (int i = -2; i <= 2; i++) for (int j = -2; j <= 2; j++) {
    vec2 q = floor(m)+vec2(i, j)+.5; float w = max(0., 1.-abs(q.x-m.x)/ratio)*max(0., 1.-abs(q.y-m.y)/ratio);
    if (w > 0.) { a += w*min(texelFetch(now, clamp(ivec2(q), ivec2(0), most), 0).rgb, 1.5); all += w; }
  }
  a /= all;
  if (part > 0.) a = mix(a, texelFetch(before, ivec2(gl_FragCoord.xy), 0).rgb/many, part);
  o = vec4(shown(a), 1);
}`;
const ADD_F = HEAD+`uniform sampler2D now; out vec4 o; void main() { o = vec4(min(texelFetch(now, ivec2(gl_FragCoord.xy), 0).rgb, 1.6), 1); }`;
const BONE_V = HEAD+`layout(location=0) in vec3 a; layout(location=1) in vec3 b; uniform mat4 view; uniform vec2 size; out vec2 q; flat out float far;
void main() { vec4 A = view*vec4(a, 1), B = view*vec4(b, 1); vec2 d = (B.xy/B.w-A.xy/A.w)*size; far = length(d); d /= max(far, 1e-3); vec2 n = vec2(-d.y, d.x);
  float e = float(gl_VertexID >> 1), s = float(gl_VertexID & 1)*2.-1.; vec4 P = mix(A, B, e); vec2 off = (d*(e*2.-1.)*7.+n*s*7.)/size; q = vec2((e*2.-1.)*7.+e*far, s*7.);
  gl_Position = vec4(P.xy+off*P.w, -.98*P.w, P.w); }`;
const BONE_F = HEAD+`in vec2 q; flat in float far; out vec4 o; void main() { float a = length(q), b = length(q-vec2(far, 0)), w = abs(q.y);
  if (a < 5.5 || b < 5.5) o = vec4(a < 4. || b < 4. ? vec3(1., .82, .30) : vec3(.15), 1); else if (q.x > 0. && q.x < far && w < 2.6) o = vec4(w < 1.6 ? vec3(1) : vec3(.15), 1); else discard; }`;

// ---------------------------------------------------------------- the picture
export class Live {
  constructor(canvas, folder) {
    this.canvas = canvas; this.folder = folder;
    const gl = this.gl = canvas.getContext('webgl2', {antialias: false, alpha: false, powerPreference: 'high-performance'});
    if (!gl) throw new Error('这个浏览器没有打开 WebGL 2');
    if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('这块显卡不支持浮点贴图');
    this.clips = {}; this.turn = 48; this.lift = 6; this.far = 1; this.off = [0, 0, 0]; this.focus = 'middle';
    this.time = 0; this.speed = 1; this.playing = true; this.fur = true; this.skeleton = false; this.auto = true; this.amount = 1; this.scale = 1.5; this.count = 0; this.exact = true; this.rooms = {}; this.back = [.412, .405, .378]; this.run = 0; this.blend = 0;
    this.program = {shape: [FULL, SHAPE], normal: [FULL, NORMAL], surface: [SURFACE_V, SURFACE_F], hair: [HAIR_V, HAIR_F], dark: [DARK_V, DARK_F], darkhair: [HAIR_V, DARK_F], floor: [FLOOR_V, FLOOR_F], back: [FULL, BACK_F], show: [FULL, SHOW_F], add: [FULL, ADD_F], bone: [BONE_V, BONE_F]};
    for (const [k, v] of Object.entries(this.program)) this.program[k] = this.link(k, ...v);
  }

  link(name, v, f) {
    const gl = this.gl, p = gl.createProgram();
    for (const [type, text] of [[gl.VERTEX_SHADER, v], [gl.FRAGMENT_SHADER, f]]) {
      const s = gl.createShader(type); gl.shaderSource(s, text); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(`${name}: ${gl.getShaderInfoLog(s)}`);
      gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(`${name}: ${gl.getProgramInfoLog(p)}`);
    const u = {};
    for (let i = 0, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i < n; i++) { const a = gl.getActiveUniform(p, i), k = a.name.replace('[0]', ''); u[k] = [gl.getUniformLocation(p, a.name), a.type]; }
    return {p, u};
  }

  use(name, values = {}) { this.now = this.program[name]; this.gl.useProgram(this.now.p); this.set(values); }
  set(values) {
    const gl = this.gl;
    for (const [k, v] of Object.entries(values)) {
      const [l, t] = this.now.u[k] || []; if (!l) continue;
      if (t === gl.FLOAT) v.length === undefined ? gl.uniform1f(l, v) : gl.uniform1fv(l, v);
      else if (t === gl.FLOAT_VEC2) gl.uniform2fv(l, v); else if (t === gl.FLOAT_VEC3) gl.uniform3fv(l, v); else if (t === gl.FLOAT_MAT4) gl.uniformMatrix4fv(l, false, v);
      else gl.uniform1i(l, +v);
    }
  }
  bind(unit_, target, tex) { this.gl.activeTexture(this.gl.TEXTURE0+unit_); this.gl.bindTexture(target, tex); return unit_; }
  texture(target, inner, w, h, format, type, data, layers) {
    const gl = this.gl, t = gl.createTexture(); this.bind(15, target, t);
    for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(target, k, gl.NEAREST);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(target, k, gl.CLAMP_TO_EDGE);
    if (layers) gl.texImage3D(target, 0, inner, w, h, layers, 0, format, type, data); else gl.texImage2D(target, 0, inner, w, h, 0, format, type, data);
    return t;
  }
  buffer(data, target = this.gl.ARRAY_BUFFER) { const b = this.gl.createBuffer(); this.gl.bindBuffer(target, b); this.gl.bufferData(target, data, this.gl.STATIC_DRAW); return b; }

  async open(first, progress) {
    const gl = this.gl;
    this.model = await (await fetch(`${this.folder}/model.json`, {cache: 'no-cache'})).json();
    const m = this.model, d = await load(`${this.folder}/still.bin.gz?v=${m.version}`, m.parts, (a, b) => progress?.('模型', a, b));
    this.high = Math.ceil(m.points/WIDE);
    const target = () => { const t = this.texture(gl.TEXTURE_2D, gl.RGBA32F, WIDE, this.high, gl.RGBA, gl.FLOAT, null), f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); return {t, f}; };
    this.place = target(); this.normals = target();
    const ring = new Uint32Array(WIDE*this.high*4); ring.set(d.ring); this.ring = this.texture(gl.TEXTURE_2D, gl.RGBA32UI, WIDE, this.high, gl.RGBA_INTEGER, gl.UNSIGNED_INT, ring);
    // Surfaces.
    const id = new Uint32Array(m.points).map((_, i) => i);
    const surface = (tone, extra, more, index) => {
      const a = gl.createVertexArray(); gl.bindVertexArray(a);
      const one = (l, data, n, type, norm) => { this.buffer(data); gl.enableVertexAttribArray(l); type === gl.UNSIGNED_INT ? gl.vertexAttribIPointer(l, n, type, 0, 0) : gl.vertexAttribPointer(l, n, type, norm, 0, 0); };
      one(0, id, 1, gl.UNSIGNED_INT); one(1, tone, 4, gl.UNSIGNED_BYTE, true); one(2, extra, 4, gl.UNSIGNED_BYTE, true); one(3, more, 4, gl.FLOAT);
      if (index) this.buffer(index, gl.ELEMENT_ARRAY_BUFFER);
      gl.bindVertexArray(null); return a;
    };
    this.body = surface(d.tone, d.extra, d.more, d.faces);
    this.gap = gl.createVertexArray(); gl.bindVertexArray(this.gap); this.buffer(d.gap); gl.enableVertexAttribArray(0); gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 0, 0); gl.bindVertexArray(null);
    this.gapCount = d.gap.length;
    this.coat = [this.strands(d)];
    this.bones = gl.createVertexArray(); gl.bindVertexArray(this.bones); this.boneData = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, this.boneData);
    for (const l of [0, 1]) { gl.enableVertexAttribArray(l); gl.vertexAttribPointer(l, 3, gl.FLOAT, false, 24, 12*l); gl.vertexAttribDivisor(l, 1); }
    gl.bindVertexArray(null);
    this.none = gl.createVertexArray();
    // Shadows of the sun and of one direction of the sky.
    this.maps = [0, 1].map(() => {
      const t = this.texture(gl.TEXTURE_2D, gl.DEPTH_COMPONENT32F, SHADOW, SHADOW, gl.DEPTH_COMPONENT, gl.FLOAT, null), f = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, t, 0); gl.drawBuffers([gl.NONE]);
      return {t, f};
    });
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    // Directions spread evenly over the whole sky and the ground, in an order in which any first part of them is even too.
    this.beams = Array.from({length: STILL}, (_, i) => { const k = (i*61) % STILL, z = 1-2*(k+.5)/STILL, a = k*2.39996, q = Math.sqrt(1-z*z); return [q*Math.cos(a), q*Math.sin(a), z]; });
    const sky = z => { const t = z*.5+.5; return t < .55 ? .78 : .78+.12*(t-.55)/.45; };
    this.level = STILL/this.beams.reduce((a, b) => a+sky(b[2])*Math.max(b[2], 0), 0);
    await this.choose(first, progress, true);
  }

  // Hair: a strip for each; an array for the hair of no patch and one for each patch, as they begin at different places of the buffers.
  strands(d) {
    const gl = this.gl, h = this.model.hair, late = !d.faces;
    const b = Object.fromEntries(['corner', 'point', 'root', 'middle', 'tip', 'long'].map(k => [k, this.buffer(d['hair_'+k])]));
    const from = first => {
      const a = gl.createVertexArray(); gl.bindVertexArray(a);
      const each = (k, l, n, type, norm, stride, at) => { gl.bindBuffer(gl.ARRAY_BUFFER, b[k]); gl.enableVertexAttribArray(l); at += first*stride; type === gl.UNSIGNED_INT ? gl.vertexAttribIPointer(l, n, type, stride, at) : gl.vertexAttribPointer(l, n, type, norm, stride, at); gl.vertexAttribDivisor(l, 1); };
      each('corner', 0, 3, gl.UNSIGNED_INT, false, 12, 0);
      for (let i = 0; i < 5; i++) each('point', 1+i, 4, gl.SHORT, true, 40, 8*i);
      ['root', 'middle', 'tip'].forEach((k, i) => each(k, 6+i, 4, gl.UNSIGNED_BYTE, true, 4, 0));
      each('long', 9, 4, gl.UNSIGNED_BYTE, true, 8, 0); each('long', 10, 4, gl.UNSIGNED_BYTE, true, 8, 4);
      gl.bindVertexArray(null); return a;
    };
    return {all: late ? null : from(0), patch: h.patches.map(q => from(late ? q[4] : q[2]))};
  }

  // The rest of the hair, loaded while the first part is already seen.
  async more() {
    const m = this.model; if (!m.finer || this.coat.length > 1) return;
    this.coat.push(this.strands(await load(`${this.folder}/fine.bin.gz?v=${m.version}`, m.finer))); this.count = 0;
  }

  // Draws the hair of the patches in the picture, of each as much as can be told apart. `v`: matrix, `size`: width of a pixel in cm at a distance.
  locks(v, size, extra) {
    const gl = this.gl, h = this.model.hair, steps = extra.steps, w = this.now, two = this.coat.length > 1;
    const own = two ? 1 : Math.pow(this.model.hair.count/(h.count+h.more), -.6);
    this.set({...extra, thick: h.thick, first: 0, total: 0, seed: 0, copies: 1});
    gl.bindVertexArray(this.coat[0].all); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 2*steps+2, h.fixed);
    let drawn = h.fixed;
    this.set({thick: h.thick*own});
    const row = i => [v[i], v[4+i], v[8+i], v[12+i]], W = row(3), planes = [0, 1].flatMap(i => [1, -1].map(k => { const q = row(i).map((x, j) => W[j]+k*x), l = Math.hypot(q[0], q[1], q[2]); return q.map(x => x/l); }));
    for (let i = 0; i < h.patches.length; i++) {
      const [, wide, , n0, , n1] = h.patches[i], c = this.seats.subarray(3*i, 3*i+3), r = wide*1.15+3.2;
      if (planes.some(q => q[0]*c[0]+q[1]*c[1]+q[2]*c[2]+q[3] < -r)) continue;
      const near = extra.bySun ? 1 : Math.max(.5, W[0]*c[0]+W[1]*c[1]+W[2]*c[2]+W[3]-r), all = two ? n0+n1 : n0;
      const some = Math.min(extra.amount, HAIR/(size*near*extra.fine))*1.12, n = Math.min(all, Math.ceil(some*all)+1);
      for (let k = 0; k < extra.copies; k++) {
        this.set({first: 0, total: all, seed: k, copies: extra.copies});
        gl.bindVertexArray(this.coat[0].patch[i]); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 2*steps+2, Math.min(n, n0));
        if (n > n0) { this.set({first: n0}); gl.bindVertexArray(this.coat[1].patch[i]); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 2*steps+2, n-n0); }
      }
      drawn += n*extra.copies;
    }
    return drawn;
  }

  // Where the patches are now, worked out here for one point of each.
  settle() {
    const P = this.model.hair.patches, o = this.seats = new Float32Array(3*P.length);
    const one = (c, t, share) => {
      if (!c.seat) c.seat = P.map(([v]) => [c.d.mean.slice(3*v, 3*v+3), Float32Array.from({length: 3*c.patterns}, (_, k) => c.d.pattern[(Math.floor(k/3)*this.model.points+v)*4+k%3])]);
      const w = this.between(c, 'weight', c.patterns, t);
      c.seat.forEach(([m, q], i) => { for (let j = 0; j < 3; j++) { let x = m[j]; for (let k = 0; k < c.patterns; k++) x += w[k]*q[3*k+j]; o[3*i+j] += share*x; } });
    };
    one(this.act, this.time, this.last ? 1-this.ease : 1); if (this.last) one(this.last.act, this.last.time, this.ease);
  }

  async clip(name, progress) {
    if (this.clips[name]) return this.clips[name];
    const gl = this.gl, m = this.model.clips[name], d = await load(`${this.folder}/${name}.bin.gz?v=${this.model.version}`, m.parts, (a, b) => progress?.('动作', a, b));
    const n = this.model.points, mean = new Float32Array(WIDE*this.high*4), all = new Int16Array(WIDE*this.high*4*m.patterns);
    for (let i = 0; i < n; i++) for (let j = 0; j < 3; j++) mean[4*i+j] = d.mean[3*i+j];
    for (let k = 0; k < m.patterns; k++) all.set(d.pattern.subarray(k*n*4, (k+1)*n*4), k*WIDE*this.high*4);
    return this.clips[name] = {...m, name, long: m.frames/m.rate, mean: this.texture(gl.TEXTURE_2D, gl.RGBA32F, WIDE, this.high, gl.RGBA, gl.FLOAT, mean), pattern: this.texture(gl.TEXTURE_2D_ARRAY, gl.RGBA16I, WIDE, this.high, gl.RGBA_INTEGER, gl.SHORT, all, m.patterns), d: {weight: d.weight, look: d.look, eyes: d.eyes, bones: d.bones, middle: d.middle, head: d.head, mean: d.mean, pattern: d.pattern}};
  }

  async choose(name, progress, at0) {
    const c = await this.clip(name, progress);
    if (this.act && this.act !== c) { this.last = {act: this.act, time: this.time}; this.blend = 1; }
    this.act = c; this.time = 0; this.fit();
  }

  // Values between two frames of a clip; clips go round.
  between(c, key, n, time) {
    const x = ((time*c.rate) % c.frames+c.frames) % c.frames, i = Math.floor(x), j = (i+1) % c.frames, f = x-i, a = c.d[key], o = new Float32Array(n);
    for (let k = 0; k < n; k++) o[k] = a[i*n+k]*(1-f)+a[j*n+k]*f;
    return o;
  }
  mixed(key, n) {
    const a = this.between(this.act, key, n, this.time);
    if (this.blend <= 0) return a;
    const b = this.between(this.last.act, key, n, this.last.time), s = this.ease;
    return a.map((x, i) => x*(1-s)+b[i]*s);
  }

  get moving() { return this.playing || this.blend > 0; }

  tick(dt) {
    if (this.playing) { this.time += dt*this.speed; this.run += dt*this.speed*(this.act.speed || 0); }
    if (this.time >= this.act.long) this.time %= this.act.long;
    if (this.blend > 0) { this.blend = Math.max(0, this.blend-dt/.45); if (this.blend === 0) this.last = null; }
    this.ease = this.blend*this.blend*(3-2*this.blend);
  }

  // Room for the tallest moment of the clip.
  get tall() { const c = this.act; if (!c.tall) { let t = 0; for (let i = 2; i < c.d.head.length; i += 3) t = Math.max(t, c.d.head[i]); c.tall = t+10; } return c.tall; }

  // How far away to stand so that the whole animal fits, from where it is seen now.
  fit() {
    const a = this.turn*Math.PI/180, e = this.lift*Math.PI/180, aspect = this.canvas.width/this.canvas.height, long = this.tall > 60 ? 70 : 88, wide = 30;
    const across = Math.abs(Math.cos(a))*long+Math.abs(Math.sin(a))*wide, deep = Math.abs(Math.sin(a))*long+Math.abs(Math.cos(a))*wide;
    this.size = this.focus === 'head' ? 25*Math.max(1, 1/aspect) : Math.max(1.14*across/aspect, 1.2*(this.tall*Math.cos(e)+deep*Math.abs(Math.sin(e))), 52);
  }

  camera() {
    const a = this.turn*Math.PI/180, e = this.lift*Math.PI/180, to = [Math.sin(a)*Math.cos(e), Math.cos(a)*Math.cos(e), Math.sin(e)];
    const x = unit(cross([0, 0, 1], to)), y = cross(to, x), wide = this.canvas.width, high = this.canvas.height, aspect = wide/high, tall = 11*Math.PI/180;
    const mid = add(Array.from(this.mixed(this.focus, 3)), this.off), far = this.size*this.far/2/Math.tan(tall/2);
    let at = add(mid, to, far);
    return {to, x, y, at, mid, far, tall, view: times(lens(tall, aspect, Math.max(1, far-130), far+900), lookFrom(at, x, y, to)), pixel: 2*Math.tan(tall/2)/high};
  }

  glints(axis, c) {
    const side = unit(cross([0, 0, 1], axis)), top = cross(axis, side);
    return [[-.12, .50, .90, .42, -.1, .44], [.04, .42, .90, .34, 0, .40]].map(([r, u, t, wide, low, high]) => {
      let n = unit(add(add(add([0, 0, 0], c.x, r), c.y, u), c.to, t));
      const f = Math.max(dot(n, axis), .05), a = wide*Math.tanh(Math.atan2(dot(n, side), f)/wide), b = clamp(Math.atan2(dot(n, top), f), low, high);
      n = unit(add(add(axis, side, Math.tan(a)), top, Math.tan(b)));
      return unit(add(c.to.map(k => -k), n, 2*dot(n, c.to)));
    });
  }

  // The pictures between: the frame with four samples in each pixel, the same resolved, and the sum of a still.
  room(w, h, still) {
    const gl = this.gl, name = still ? 'fixed' : 'moving', k = `${w} ${h}`, was = this.rooms[name];
    if (was?.k === k) { this.frame = was.frame; this.plain = was.plain; return; }
    for (const f of [was?.frame, was?.plain]) if (f) { gl.deleteFramebuffer(f.f); f.t && gl.deleteTexture(f.t); f.b?.forEach(b => gl.deleteRenderbuffer(b)); }
    const buffer = (inner, at) => { const b = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, b); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, 4, inner, w, h); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, at, gl.RENDERBUFFER, b); return b; };
    const f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f); this.frame = {f, b: [buffer(gl.RGBA16F, gl.COLOR_ATTACHMENT0), buffer(gl.DEPTH24_STENCIL8, gl.DEPTH_STENCIL_ATTACHMENT)]};
    const into = (inner, type) => { const t = this.texture(gl.TEXTURE_2D, inner, w, h, gl.RGBA, type, null), f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); return {t, f}; };
    this.plain = into(gl.RGBA16F, gl.HALF_FLOAT);
    this.rooms[name] = {k, frame: this.frame, plain: this.plain};
  }
  sumRoom(w, h) {
    const gl = this.gl, k = `${w} ${h}`; if (this.summed === k) return; this.summed = k;
    if (this.total) { gl.deleteFramebuffer(this.total.f); gl.deleteTexture(this.total.t); }
    const exact = gl.getExtension('EXT_float_blend'), t = this.texture(gl.TEXTURE_2D, exact ? gl.RGBA32F : gl.RGBA16F, w, h, gl.RGBA, exact ? gl.FLOAT : gl.HALF_FLOAT, null), f = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); this.total = {t, f};
  }

  // One picture into the frame. `still`: number of the frame of a still, or -1.
  scene(still, w, h) {
    const gl = this.gl, m = this.model, act = this.act, sum = still >= 0, {c, body, look, axes, mouth} = this.state;
    // Sun behind the camera, never below the horizon; in a still it is as wide as the bright part of an overcast sky.
    let s = add(add(c.to.map(x => .9*x), c.x, -.3), c.y, .6); s[2] += Math.max(0, .6-s[2]); s = unit(s);
    if (sum) { const r = .34*Math.sqrt((still+.5)/STILL), a = still*2.39996, q = unit(cross([0, 0, 1], s)); s = unit(add(add(s, q, r*Math.cos(a)), cross(s, q), r*Math.sin(a))); }
    const beam = sum ? this.beams[still] : [0, 0, 1];
    const box = Math.min(Math.max(56, .95*this.tall), .72*this.size*this.far*Math.max(1, w/h)+3), from = this.size*this.far < 60 ? c.mid : body;
    const toward = d => { const up = Math.abs(d[2]) > .99 ? [1, 0, 0] : [0, 0, 1], x = unit(cross(up, d)), y = cross(d, x); return times(flat(box, 1, 1+REACH), lookFrom(add(from, d, 200), x, y, d)); };
    const D = m.draws, elements = k => gl.drawElements(gl.TRIANGLES, D[k][1], gl.UNSIGNED_INT, 4*D[k][0]);
    const open = mouth > .6, surfaces = {place: 0, normals: 1, away: 0};
    const body_ = kinds => {
      gl.bindVertexArray(this.body);
      if (kinds) this.set({kind: 0}); elements('skin'); elements('claws');
      if (kinds) { this.set({kind: 2}); elements('eyeL'); elements('eyeR'); this.set({kind: 0}); } else if (open) elements('mouth');
      if (act.food) elements(act.food);
    };
    // The open mouth is a window: a strip from lip to lip spans it. A line of sight that enters by it and does not
    // leave by it again (an odd number of crossings: the second bit of the stencil) ends in the mouth, never on the skin or the coat of the far side.
    const window_ = away => { this.set({kind: 3, away}); gl.bindVertexArray(this.gap); gl.drawArrays(gl.TRIANGLES, 0, this.gapCount); this.set({kind: 0, away: 0}); };
    const hair = {place: 0, normals: 1, most: m.hair.most, deep: m.hair.deep, mouth: mouth > .6 ? mouth : 0};
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
    this.bind(2, gl.TEXTURE_2D, null); this.bind(3, gl.TEXTURE_2D, null);
    this.bind(0, gl.TEXTURE_2D, this.place.t); this.bind(1, gl.TEXTURE_2D, this.normals.t);
    // While it moves the two maps take turns, each as the animal stood one frame before at most.
    const lamps = sum || this.count || !this.lamps ? this.lamps = [] : this.lamps; this.turnOf = 1-(this.turnOf || 0);
    [s, beam].forEach((d, i) => {
      if (lamps[i] && i === this.turnOf) return;
      const view = toward(d); lamps[i] = {view, d};
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.maps[i].f); gl.viewport(0, 0, SHADOW, SHADOW); gl.clear(gl.DEPTH_BUFFER_BIT);
      this.use('dark', {...surfaces, view}); body_(false);
      if (this.fur) { this.use('darkhair', {...hair, view, eye: d, bySun: 1, pixel: 2*box/SHADOW}); this.locks(view, 2*box/SHADOW, {bySun: 1, fine: sum ? .5 : 1.6, amount: sum ? .8 : .45*this.amount, copies: 1, steps: sum ? 4 : 3}); }
    });
    const [{view: fromSun, d: lamp}, {view: fromSky}] = lamps;
    if (sum || !this.moving) this.lamps = null;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.frame.f); gl.viewport(0, 0, w, h); gl.clear(gl.DEPTH_BUFFER_BIT | gl.STENCIL_BUFFER_BIT);
    let view = c.view;
    if (sum) { const j = [((still*.7548777) % 1-.5)*1.3*2/w, ((still*.5698403) % 1-.5)*1.3*2/h]; view = view.slice(); for (let i = 0; i < 4; i++) for (const k of [0, 1]) view[4*i+k] += j[k]*view[4*i+3]; }
    const light = {sun: lamp, beam, eye: c.at, shadow: this.bind(2, gl.TEXTURE_2D, this.maps[0].t), shadow2: this.bind(3, gl.TEXTURE_2D, this.maps[1].t), fromSun, fromSky, soft: sum ? .0006 : Math.min(.012, .5/box), salt: sum ? still*17.3 : 0, sum, view}, back = this.back;
    gl.disable(gl.DEPTH_TEST); gl.bindVertexArray(this.none);
    this.use('back', {back}); gl.drawArrays(gl.TRIANGLES, 0, 3);
    if (c.at[2] > 0) { this.use('floor', {...light, back, mid: body, run: this.run, marks: act.speed ? 1 : .55, level: this.level}); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); }
    gl.enable(gl.DEPTH_TEST);
    const g = axes.map(a => this.glints(a, c));
    if (open) gl.enable(gl.STENCIL_TEST);
    this.use('surface', {...light, ...surfaces, plain: [.42, .36, .31], bare: this.fur ? 0 : 1, shut: [look[1], look[2]], up: unit(add(c.y, c.to, .35)), glintA: [...g[0][0], ...g[1][0]], glintB: [...g[0][1], ...g[1][1]]});
    if (open) {
      gl.stencilFunc(gl.ALWAYS, 0, 3); gl.stencilOp(gl.KEEP, gl.INVERT, gl.INVERT); gl.stencilMask(2); gl.colorMask(false, false, false, false); gl.depthMask(false);
      window_(0);
      gl.colorMask(true, true, true, true); gl.depthMask(true); gl.stencilMask(1); gl.stencilOp(gl.KEEP, gl.KEEP, gl.REPLACE);
    }
    body_(true);
    if (open) { gl.stencilFunc(gl.EQUAL, 3, 2); window_(0); gl.stencilFunc(gl.ALWAYS, 0, 1); }
    const inside = () => {
      if (!open) return;
      this.use('surface'); gl.stencilFunc(gl.EQUAL, 1, 1); gl.stencilOp(gl.KEEP, gl.KEEP, gl.KEEP); gl.depthFunc(gl.ALWAYS); window_(1); gl.depthFunc(gl.LEQUAL); gl.disable(gl.STENCIL_TEST); gl.stencilMask(3);
      this.set({kind: 1}); gl.bindVertexArray(this.body); elements('mouth'); this.set({kind: 0});
    };
    if (this.fur) {
      const pixel = 2*Math.tan(c.tall/2)/h, fine = sum ? .16 : .42, near = HAIR/(pixel*c.far*fine);
      gl.enable(gl.SAMPLE_ALPHA_TO_COVERAGE);
      this.use('hair', {...light, ...hair, pixel, bySun: 0});
      const extra = {bySun: 0, fine, amount: sum ? 1 : this.amount, copies: sum && near > 2 ? 2 : 1, steps: sum ? (near > 1 ? 8 : 5) : near > 1 ? 6 : 4};
      this.drawn = this.locks(view, pixel, extra);
      gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE);
    }
    inside();
    if (this.skeleton) {
      const n = act.parts.bones.shape[1], b = this.mixed('bones', n*6);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.boneData); gl.bufferData(gl.ARRAY_BUFFER, b, gl.DYNAMIC_DRAW);
      gl.disable(gl.DEPTH_TEST); this.use('bone', {view, size: [w/2, h/2]}); gl.bindVertexArray(this.bones); gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, n); gl.enable(gl.DEPTH_TEST);
    }
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.frame.f); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.plain.f);
    gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.COLOR_BUFFER_BIT, gl.NEAREST);
  }

  pose() {
    const gl = this.gl, act = this.act, two = this.last;
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE); gl.bindVertexArray(this.none); gl.viewport(0, 0, WIDE, this.high);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.place.f);
    const weights = (c, t) => { const o = new Float32Array(64); o.set(this.between(c, 'weight', c.patterns, t)); return o; }, other = two ? two.act : act;
    this.use('shape', {mean: this.bind(0, gl.TEXTURE_2D, act.mean), pattern: this.bind(1, gl.TEXTURE_2D_ARRAY, act.pattern), mean2: this.bind(2, gl.TEXTURE_2D, other.mean), pattern2: this.bind(3, gl.TEXTURE_2D_ARRAY, other.pattern),
      weight: weights(act, this.time), weight2: weights(other, two ? two.time : 0), count: act.patterns, count2: other.patterns, blend: two ? this.ease : 0});
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.normals.f);
    this.use('normal', {place: this.bind(0, gl.TEXTURE_2D, this.place.t), ring: this.bind(1, gl.TEXTURE_2D, this.ring)});
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    for (const i of [1, 3]) this.bind(i, gl.TEXTURE_2D_ARRAY, null);
    const look = this.mixed('look', 4), eyes = this.mixed('eyes', 6);
    this.settle();
    this.state = {look, mouth: look[0], axes: [unit(Array.from(eyes.slice(0, 3))), unit(Array.from(eyes.slice(3)))], c: this.cam = this.camera(), body: Array.from(this.mixed('middle', 3))};
  }

  // Draws the present moment. When nothing has changed since the last call, it goes on with the still instead, one frame at each call.
  draw() {
    const gl = this.gl, W = this.canvas.width, H = this.canvas.height;
    const same = JSON.stringify([this.act.name, this.time, this.blend, this.turn, this.lift, this.far, this.size, this.off, this.focus, this.fur, this.skeleton, W, H, this.coat.length]);
    let part = 0;
    if (same !== this.same || !this.exact) {
      this.same = same; this.count = 0; this.pose();
      const w = Math.round(W*this.scale), h = Math.round(H*this.scale);
      this.room(w, h); this.scene(-1, w, h); this.ratio = w/W;
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    } else if (this.count < STILL) {
      this.sumRoom(W, H); this.scenes(W, H);
      part = this.part;
    } else return;
    this.over(part);
  }
  over(part) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, this.canvas.width, this.canvas.height); gl.disable(gl.DEPTH_TEST); gl.bindVertexArray(this.none);
    this.use('show', {now: this.bind(0, gl.TEXTURE_2D, (this.count ? this.held : this.plain).t), before: this.bind(1, gl.TEXTURE_2D, part ? this.total.t : null), ratio: this.count ? 1 : this.ratio, part, many: this.count});
    gl.drawArrays(gl.TRIANGLES, 0, 3); gl.enable(gl.DEPTH_TEST);
  }

  scenes(W, H) {
    const gl = this.gl;
    if (!this.count) {                             // keep the moving picture below until the sum is even
      if (this.heldSize !== `${W} ${H}`) {
        if (this.held) { gl.deleteFramebuffer(this.held.f); gl.deleteTexture(this.held.t); }
        const t = this.texture(gl.TEXTURE_2D, gl.RGBA16F, W, H, gl.RGBA, gl.HALF_FLOAT, null), f = gl.createFramebuffer(); this.held = {t, f}; this.heldSize = `${W} ${H}`;
        for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.NEAREST);
        gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
      }
      gl.bindTexture(gl.TEXTURE_2D, this.plain.t); for (const k of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, k, gl.LINEAR);
      this.shrink();
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.total.f); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT);
    }
    this.room(W, H, true); this.scene(this.count, W, H); this.count++;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.total.f); gl.viewport(0, 0, W, H); gl.disable(gl.DEPTH_TEST); gl.bindVertexArray(this.none);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); this.use('add', {now: this.bind(0, gl.TEXTURE_2D, this.plain.t)}); gl.drawArrays(gl.TRIANGLES, 0, 3); gl.disable(gl.BLEND);
  }
  shrink() {
    const gl = this.gl, w = Math.round(this.canvas.width*this.ratio), h = Math.round(this.canvas.height*this.ratio);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.plain.f); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.held.f);
    gl.blitFramebuffer(0, 0, w, h, 0, 0, this.canvas.width, this.canvas.height, gl.COLOR_BUFFER_BIT, gl.LINEAR);
  }
  get done() { return this.count >= STILL; }
  get all() { return STILL; }
  get part() { return clamp((this.count-10)/20, 0, 1); }
  // What is on the screen as a file.
  async picture(type = 'image/png') { this.over(this.part); return new Promise(r => this.canvas.toBlob(r, type, .92)); }
}
