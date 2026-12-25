/**
 * Piccoli costruttori di forme usati dalle scene del tab (oltre a quelli del nucleo).
 * Ogni funzione crea materiali PROPRI: il LOD sfuma l'opacità per materiale.
 */
import * as THREE from "three";
import { instancedBounds } from "../../core/director.js";
import { label } from "../../core/visuals.js";
import { DynamicLabel } from "./textures.js";
import { hue } from "../../core/theme.js";

/** Palette del tab (coerente con il resto della web app). */
export const PALETTE = {
  text: hue.violet400, // testo e cross-attention (viola)
  resnet: hue.amber500, // ResNet block (arancione, pesi addestrati)
  attn: hue.violet500, // blocchi di attention
  sample: hue.teal400, // down/upsample
  time: hue.green400, // passo t
  noise: hue.neutral400,
  vae: hue.sky400,
  flow: hue.cyan300,
  skip: hue.cyan400,
};

/** Parallelepipedo semplice con materiale proprio. */
export function box(w, h, d, color, { opacity = 1, emissive = 0x000000 } = {}) {
  return new THREE.Mesh(
    new THREE.BoxGeometry(w, h, d),
    new THREE.MeshStandardMaterial({ color, emissive, emissiveIntensity: 0.35, roughness: 0.55, transparent: opacity < 1, opacity }),
  );
}

/** Piano con texture (immagine o latente), con cornice sottile. */
export function texturedPlane(texture, w, h, { frame = hue.neutral700 } = {}) {
  const geo = new THREE.PlaneGeometry(w, h);
  const mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ map: texture, side: THREE.DoubleSide }));
  const edges = new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineBasicMaterial({ color: frame }));
  edges.userData.noBounds = true;
  mesh.add(edges);
  return mesh;
}

/**
 * Tante scatole uguali come un solo InstancedMesh (una draw call).
 * items: [{ x, y, z, sx, sy, sz, color }] → restituisce il mesh; userData.items conserva i dati.
 */
export function instancedBoxes(items, { opacity = 1 } = {}) {
  const mesh = new THREE.InstancedMesh(
    new THREE.BoxGeometry(1, 1, 1),
    new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.55, transparent: opacity < 1, opacity }),
    items.length,
  );
  const m = new THREE.Matrix4();
  const q = new THREE.Quaternion();
  const c = new THREE.Color();
  items.forEach((it, i) => {
    m.compose(new THREE.Vector3(it.x, it.y, it.z ?? 0), q, new THREE.Vector3(it.sx, it.sy, it.sz));
    mesh.setMatrixAt(i, m);
    mesh.setColorAt(i, c.set(it.color));
  });
  mesh.instanceMatrix.needsUpdate = true;
  mesh.instanceColor.needsUpdate = true;
  mesh.computeBoundingSphere();
  mesh.userData.items = items;
  // I riquadri di inquadratura contano tutte le istanze (meshBounds del nucleo e framingBox qui sotto, con
  // instancedBounds): niente mesh invisibile grande quanto l'insieme delle scatole.
  return mesh;
}

/** Ricolora le istanze: color(i, item) → numero esadecimale. Nessuna allocazione. */
const tmpColor = new THREE.Color();
export function recolor(mesh, color) {
  mesh.userData.items.forEach((it, i) => mesh.setColorAt(i, tmpColor.set(color(i, it))));
  mesh.instanceColor.needsUpdate = true;
}

/** Segmenti di linea da coppie di punti [[a, b], …] in un solo LineSegments. */
export function lineSegments(pairs, color, { opacity = 0.6, maxSegments = pairs.length } = {}) {
  const positions = new Float32Array(Math.max(1, maxSegments) * 6);
  pairs.forEach(([a, b], i) => {
    positions.set([a.x, a.y, a.z, b.x, b.y, b.z], i * 6);
  });
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setDrawRange(0, pairs.length * 2);
  const lines = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({ color, transparent: true, opacity }));
  lines.userData.noBounds = true;
  lines.frustumCulled = false;
  return lines;
}

/** Testo su più righe ("\n"), tutte dello stesso colore (la prima in grassetto). */
export function placeText(parent, text, x, y, z = 0, { height = 0.6, color = hue.neutral300 } = {}) {
  const l = new DynamicLabel(text, { height, color, sub: color });
  l.sprite.position.set(x, y, z);
  parent.add(l.sprite);
  return l.sprite;
}

/** Etichetta sprite posizionata. */
export function placeLabel(parent, text, x, y, z = 0, options = {}) {
  const sprite = label(text, options);
  sprite.position.set(x, y, z);
  parent.add(sprite);
  return sprite;
}

/**
 * Riquadro da inquadrare: mesh (di un InstancedMesh tutte le istanze, come meshBounds del nucleo) E
 * etichette sprite, così i titoli non restano tagliati fuori. Ignora ciò che è marcato userData.noBounds
 * (linee lunghe, cornici).
 */
export function framingBox(object) {
  const box = new THREE.Box3();
  const tmp = new THREE.Box3();
  object.updateWorldMatrix(true, true);
  object.traverseVisible((child) => {
    if (child.userData.noBounds || child.userData.isFrame) return;
    if (child.isSprite) {
      const p = new THREE.Vector3().setFromMatrixPosition(child.matrixWorld);
      const s = new THREE.Vector3().setFromMatrixScale(child.matrixWorld);
      box.expandByPoint(p.clone().addScaledVector(s, 0.5)).expandByPoint(p.addScaledVector(s, -0.5));
      return;
    }
    if (!child.isMesh) return;
    if (child.isInstancedMesh) {
      const local = instancedBounds(child);
      if (!local.isEmpty()) box.union(tmp.copy(local).applyMatrix4(child.matrixWorld));
      return;
    }
    if (!child.geometry.boundingBox) child.geometry.computeBoundingBox();
    box.union(tmp.copy(child.geometry.boundingBox).applyMatrix4(child.matrixWorld));
  });
  return box;
}

/** Libera geometrie, materiali e texture di un sottoalbero. */
export function disposeTree(object) {
  object.traverse((child) => {
    if (!child.isSprite) child.geometry?.dispose?.(); // gli sprite condividono la geometria
    const materials = child.material ? (Array.isArray(child.material) ? child.material : [child.material]) : [];
    for (const m of materials) {
      m.map?.dispose?.();
      m.dispose();
    }
  });
}
