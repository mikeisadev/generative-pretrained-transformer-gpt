/**
 * La curva dei toni delle scene di oggetti fisici, «a spalla»: fino a 0,8 un colore arriva sullo schermo com'è nel tema,
 * sopra si comprime verso il bianco senza cambiare tinta. Così un riflesso forte non si brucia e un chip scuro resta del
 * suo colore.
 *
 *   renderer.toneMapping = shoulderToneMapping;
 *
 * È la curva Khronos PBR Neutral senza la sua sottrazione iniziale, pensata per una stanza bianca: qui, al buio,
 * porterebbe il silicio da #1a2029 a #020f1d. Sostituisce `CustomToneMapping`, il punto che three.js lascia libero
 * apposta; i colori dei dati non ci passano (`toneMapped: false`).
 */
import * as THREE from "three";

const UNTOUCHED = "vec3 CustomToneMapping( vec3 color ) { return color; }";
const SHOULDER = `vec3 CustomToneMapping( vec3 color ) {
  color *= toneMappingExposure;
  float peak = max( color.r, max( color.g, color.b ) );
  if ( peak <= 0.8 ) return color;
  float newPeak = 1.0 - 0.04 / ( peak - 0.6 );
  color *= newPeak / peak;
  return mix( vec3( newPeak ), color, 1.0 / ( 0.15 * ( peak - newPeak ) + 1.0 ) );
}`;

const { tonemapping_pars_fragment: chunk } = THREE.ShaderChunk;
if (!chunk.includes(UNTOUCHED)) throw new Error("curva dei toni: questa versione di three.js non ha più CustomToneMapping dove lo cerchiamo");
THREE.ShaderChunk.tonemapping_pars_fragment = chunk.replace(UNTOUCHED, SHOULDER);

/** Il valore da dare a `renderer.toneMapping`. */
export const shoulderToneMapping = THREE.CustomToneMapping;
