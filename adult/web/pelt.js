// Light in fur, for cards, single hairs and the skin below them alike, on top of the standard material of three.js. A hair mirrors light along a cone round its own direction, gives back light that ran inside it in its own colour,
// and lets light through to the far side (after Marschner 2003 and Karis 2016). What the other hairs take away on the way is in two attributes that game.py writes:
//   _SH    how much hair lies around a point: a, b.xyz; a+b.d towards the direction d, divided by 8
//   _HAIR  xyz: way of the hair, as long as the share of fur is great; w: what COLOR_0 was multiplied with for engines without this material, divided by 2.6. 0 on cards that take their colour from the picture of the coat
//   _COAT  place on the picture of the coat
// Picture of the tufts: brightness of the hair and cover (baseColorTexture), light inside the tuft and slant of the hair (occlusionTexture, red and blue).
const VERTEX = card => `
attribute vec4 _hair, _sh; varying vec4 vHair, vAround;${card ? ' attribute vec2 _coat; varying vec2 vCoat;' : ''}`;

const PLACE = card => `
vec3 hair_ = _hair.xyz, side_ = _sh.yzw*8.;
#ifdef USE_SKINNING
  hair_ = (skinMatrix*vec4(hair_, 0.)).xyz; side_ = (skinMatrix*vec4(side_, 0.)).xyz;
#endif
vHair = vec4(normalMatrix*hair_, _hair.w); vAround = vec4(_sh.x*8., normalMatrix*side_);${card ? ' vCoat = _coat;' : ''}`;

const LIGHT = `
const float THICK = .5;                                 // how much the hair around takes away
vec3 way; float fur = 0., inside = 1., slant = 0., tone = 1., shade = 1.;
float lobe(float x, float at, float wide) { x = (x-at)/wide; return exp(-.5*x*x)/(wide*2.5066); }
float grey(vec3 c) { return dot(c, vec3(.21, .72, .07)); }
float bright(vec3 c) { return dot(c, vec3(.3, .6, .1)); }
vec3 takes(vec3 c) { float y = clamp(bright(c), 0., 1.), k = .84+.10*smoothstep(.2, .5, y); return mix(vec3(1.-k*sqrt(y)), 1.-k*sqrt(clamp(c, 0., 1.)), .45); }      // what a hair of this colour takes from light that meets it
#include <lights_physical_pars_fragment>

void RE_Direct_Fur(const in IncidentLight L, const in vec3 p, const in vec3 n, const in vec3 v, const in vec3 cn, const in PhysicalMaterial m, inout ReflectedLight o) {
  if (fur < .01) { RE_Direct_Physical(L, p, n, v, cn, m, o); return; }
  vec3 l = L.direction, c = m.diffuseColor, day = L.color*RECIPROCAL_PI*shade, inner = pow(max(c, 1e-4), vec3(.75)), much = takes(c);
  float tl = dot(way, l), tv = dot(way, v), sl = sqrt(max(0., 1.-tl*tl)), sv = sqrt(max(.0025, 1.-tv*tv)), deep = THICK*max(0., vAround.x+dot(vAround.yzw, l)), brown = smoothstep(.01, .08, c.r);
  vec3 left = exp(-1.5*deep*much);                      // light that others weakened, in their colour
  float a = asin(clamp(tl, -1., 1.))+asin(clamp(tv, -1., 1.)), past = max(0., -(dot(l, v)-tl*tv)/max(sl*sv, .05));
  o.directDiffuse += day*c*left*mix(sl*.9, max(0., (dot(n, l)+.35)/1.35), .6);
  o.directSpecular += day*sl*(mix(.045, .075, brown)*lobe(a, .10, mix(.34, .18, brown))*left.g*smoothstep(-.35, .3, dot(n, l))+.16*inner*lobe(a, -.16, .30)*left);
  o.directSpecular += day*sl*inner*past*past*2.2*exp(-1.1*deep*much)*lobe(a, 0., .5);
}
void RE_IndirectDiffuse_Fur(const in vec3 light, const in vec3 p, const in vec3 n, const in vec3 v, const in vec3 cn, const in PhysicalMaterial m, inout ReflectedLight o) { if (fur < .01) RE_IndirectDiffuse_Physical(light, p, n, v, cn, m, o); }
void RE_IndirectSpecular_Fur(const in vec3 radiance, const in vec3 irradiance, const in vec3 cr, const in vec3 p, const in vec3 n, const in vec3 v, const in vec3 cn, const in PhysicalMaterial m, inout ReflectedLight o) {
  if (fur < .01) { RE_IndirectSpecular_Physical(radiance, irradiance, cr, p, n, v, cn, m, o); return; }
  vec3 c = m.diffuseColor, much = .85*takes(c), open = vec3(0.); float b = length(vAround.yzw), all = 0.;
  for (int i = 0; i < 4; i++) { float q = 1.-.5*float(i), w = 1.+.6*q; open += w*exp(-max(0., vAround.x-b*clamp(q, -.75, .85))*THICK*much); all += w; }        // the sky in four rings round the open side
  open /= all; float rim = pow(1.-max(dot(n, v), 0.), 3.);
  o.indirectDiffuse += 2.*c*irradiance*RECIPROCAL_PI*shade*open;
  o.indirectSpecular += radiance*open*(.018+.05*rim*pow(max(c, 1e-4), vec3(.6)))*shade+.0105*radiance*(.55+.45*open)*clamp(dot(c, vec3(.33))/.009, .35, 1.6);           // black hair is never quite black: the sky lies on it
}
#undef RE_Direct
#undef RE_IndirectDiffuse
#undef RE_IndirectSpecular
#define RE_Direct RE_Direct_Fur
#define RE_IndirectDiffuse RE_IndirectDiffuse_Fur
#define RE_IndirectSpecular RE_IndirectSpecular_Fur
`;

const TUFT = `
vec4 tuft = texture2D(map, vMapUv), more = texture2D(aoMap, vAoMapUv); tone = tuft.r*(vMapUv.y > .75 ? 1.3 : 2.6); inside = more.r; slant = 2.*more.b-1.; diffuseColor.a *= tuft.a;`;

// Far away the thin hairs cover less than a pixel and would vanish: the cover grows with the distance.
const COVER = `{
  vec2 q = vMapUv*2048.; float far = max(0., .5*log2(max(dot(dFdx(q), dFdx(q)), dot(dFdy(q), dFdy(q)))));
  float a = clamp((diffuseColor.a*(1.+.08*far)-.5)*1.6+.62, 0., 1.); if (a < .04) discard; diffuseColor.a = a; }`;

const COLOUR = kind => `{
  vec3 c = vHair.w > .01 ? diffuseColor.rgb*vColor.rgb/(2.6*vHair.w) : ${kind === 'card' ? 'texture2D(coat, vCoat, 2.).rgb' : 'diffuseColor.rgb*vColor.rgb'};
  float y = grey(c); c = pow(max(c, 1e-5), vec3(1.-1.6*.16*clamp(tone-1., -1., 1.))); c = min(c*y*tone/max(grey(c), 1e-5), vec3(.92));      // the brighter hairs of a tuft are the paler ones, the darker ones the redder
  ${kind === 'hair' ? '' : 'c *= 1.-.27*smoothstep(.25, .6, c.b);'} diffuseColor.rgb = max(mix(vec3(grey(c)), c, .97), 0.); }`;

const WAY = kind => `
#include <lights_physical_fragment>
{ float w = length(vHair.xyz); fur = min(1., w/.55); way = w > 1e-3 ? vHair.xyz/w : vec3(0., 1., 0.);
  ${kind === 'skin' ? 'inside = 1.-.3*smoothstep(.55, 1., w)*smoothstep(.01, .06, material.diffuseColor.r);' : ''}
  shade = mix(1., inside, 1.-.7*smoothstep(.2, .5, material.diffuseColor.g));
  if (slant != 0.) way = normalize(way*sqrt(max(0., 1.-slant*slant))+normalize(cross(way, normalize(vViewPosition)))*slant*.8); }`;

// Makes a material of the .glb into fur. `kind`: 'card', 'hair' or 'skin'; `coat`: the picture of the coat, which is that of the skin.
export function pelt(m, kind, coat) {
  const card = kind === 'card'; m = m.clone();
  if (card) Object.assign(m, {alphaToCoverage: true, alphaTest: 0, blending: 5, blendSrc: 201, blendDst: 200, blendSrcAlpha: 200, blendDstAlpha: 201});      // the edges of the hairs go to the samples of a pixel (CustomBlending: colour One, Zero; cover Zero, One)
  m.sheen = 0;
  m.onBeforeCompile = s => {
    s.uniforms.coat = {value: coat};
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>'+VERTEX(card)).replace('#include <skinnormal_vertex>', '#include <skinnormal_vertex>'+PLACE(card));
    let f = s.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec4 vHair, vAround;'+(card ? ' varying vec2 vCoat; uniform sampler2D coat;' : ''))
      .replace('#include <lights_physical_pars_fragment>', LIGHT).replace('#include <color_fragment>', COLOUR(kind)).replace('#include <lights_physical_fragment>', WAY(kind));
    if (card) f = f.replace('#include <map_fragment>', TUFT).replace('#include <alphatest_fragment>', COVER).replace('#include <aomap_fragment>', '');
    if (kind !== 'skin') f = f.replace('#include <normal_fragment_begin>', '#include <normal_fragment_begin>\n normal = normalize(vNormal);');       // both sides are lit like the skin below
    s.fragmentShader = f;
  };
  m.customProgramCacheKey = () => 'pelt '+kind; return m;
}
