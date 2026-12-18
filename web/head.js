import * as THREE from "three";

// Shared head geometry for the reference browser (browse.js) and the review page (train.js).

// ---------------------------------------------------------------------------
// Geometry & math (head coordinates match estimate_pose.py:
// x = image right when frontal, y = down, z = away from viewer; eye distance ~ 1)
// ---------------------------------------------------------------------------

// Simple angle sphere; its center is also the pivot used when adjusting the pose.
export const HEAD = { center: [0, 0.15, 0.95], radius: 1.2 };

// Loomis head proportions, tuned to the anime template in estimate_pose.py:
// brow line through the ball's center, eyes just below it, and equal thirds
// hairline -> brow -> nose base -> chin.
export const LOOMIS = {
  radius: 1.35,
  center: [0, -0.45, 1.35],
  cut: 0.72,          // side planes at x = +-cut * radius
  noseY: 0.5,
  chin: [0, 1.45, 0.1],
  eye: { x: 0.5, y: 0.02, a: 0.27, b: 0.19 },
};

export const STYLES = {
  // role:     color, width multiplier, alpha in front, alpha when hidden (0 = not drawn)
  grid:      { color: "#ffffff", w: 0.6, front: 0.55, back: 0.18 },
  center:    { color: "#3fd0e0", w: 1.4, front: 1, back: 0.25 },
  eyeline:   { color: "#ffcc4d", w: 1.4, front: 1, back: 0.25 },
  brow:      { color: "#ffcc4d", w: 1.4, front: 1, back: 0.25 },
  outline:   { color: "#ffffff", w: 1.3, front: 0.95, back: 0 },
  side:      { color: "#8ee07a", w: 1.2, front: 1, back: 0.2 },
  sideGuide: { color: "#8ee07a", w: 0.7, front: 0.6, back: 0 },
  tick:      { color: "#ffcc4d", w: 0.9, front: 0.8, back: 0 },
  jaw:       { color: "#ffffff", w: 1.3, front: 0.95, back: 0 },
  feature:   { color: "#ff7ab6", w: 1.2, front: 1, back: 0 },
  facing:    { color: "#5b8cff", w: 1.6, front: 1, back: 0 },
};
export const GHOST_ROLES = new Set(["grid", "center", "eyeline", "brow", "outline", "side", "jaw"]);
export const FIT_COLOR = "#ff4fd8";

export const rad = (d) => (d * Math.PI) / 180;
export const TAU = Math.PI * 2;

export function matMul(A, B) {
  return A.map((row) => [0, 1, 2].map((j) => row[0] * B[0][j] + row[1] * B[1][j] + row[2] * B[2][j]));
}
export const matVec = (M, v) => M.map((row) => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);
export const matTVec = (M, v) => [0, 1, 2].map((j) => M[0][j] * v[0] + M[1][j] * v[1] + M[2][j] * v[2]);
export const add = (a, b) => a.map((x, i) => x + b[i]);
export const sub = (a, b) => a.map((x, i) => x - b[i]);
export const scale = (a, s) => a.map((x) => x * s);
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const norm = (a) => Math.hypot(...a);
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

export function rotX(a) { const c = Math.cos(a), s = Math.sin(a); return [[1, 0, 0], [0, c, -s], [0, s, c]]; }
export function rotY(a) { const c = Math.cos(a), s = Math.sin(a); return [[c, 0, s], [0, 1, 0], [-s, 0, c]]; }
export function rotZ(a) { const c = Math.cos(a), s = Math.sin(a); return [[c, -s, 0], [s, c, 0], [0, 0, 1]]; }

// Same convention as estimate_pose.angles_to_rotation (scipy intrinsic "YXZ").
export function anglesToR({ yaw, pitch, roll }) {
  return matMul(matMul(rotY(rad(-yaw)), rotX(rad(-pitch))), rotZ(rad(roll)));
}

export function project(K, p) {
  return [(K[0][0] * p[0]) / p[2] + K[0][2], (K[1][1] * p[1]) / p[2] + K[1][2]];
}

// ---------------------------------------------------------------------------
// Constructions: lists of 3D polylines in head coordinates.
// Each line: { role, pts: ([x,y,z] | null)[], nrms: [x,y,z][] }  (null = gap)
// Visibility of a point = its outward normal faces the camera.
// ---------------------------------------------------------------------------

export const N_SAMPLES = 160;
export const loop = (fn) => Array.from({ length: N_SAMPLES + 1 }, (_, i) => fn((i / N_SAMPLES) * TAU));
export const segment = (a, b, n = 24) => Array.from({ length: n + 1 }, (_, i) => add(a, scale(sub(b, a), i / n)));
export function bezier(a, c, b, n = 48) {
  return Array.from({ length: n + 1 }, (_, i) => {
    const t = i / n;
    return add(add(scale(a, (1 - t) ** 2), scale(c, 2 * t * (1 - t))), scale(b, t * t));
  });
}
// Smooth curve through all points (uniform Catmull-Rom), applied per component.
export function catmullRom(points, perSegment = 12) {
  const P = [points[0], ...points, points[points.length - 1]];
  const out = [];
  for (let i = 1; i < P.length - 2; i++) {
    for (let j = 0; j < perSegment; j++) {
      const t = j / perSegment, t2 = t * t, t3 = t2 * t;
      out.push(P[i].map((_, k) => 0.5 * (2 * P[i][k] + (-P[i - 1][k] + P[i + 1][k]) * t +
        (2 * P[i - 1][k] - 5 * P[i][k] + 4 * P[i + 1][k] - P[i + 2][k]) * t2 +
        (-P[i - 1][k] + 3 * P[i][k] - 3 * P[i + 1][k] + P[i + 2][k]) * t3)));
    }
  }
  out.push(points[points.length - 1]);
  return out;
}

export function makeLine(role, pts, normal) {
  const nrms = pts.map((p) => (p ? (typeof normal === "function" ? normal(p) : normal) : null));
  return { role, pts, nrms };
}

export function buildSphere() {
  const [cx, cy, cz] = HEAD.center;
  const r = HEAD.radius;
  const n = (p) => sub(p, HEAD.center);
  const lines = [];
  // Longitudes through the head's vertical axis; phi = 90 is the face center line.
  for (let phi = 0; phi < 180; phi += 30) {
    const pts = loop((t) => [cx + r * Math.sin(t) * Math.cos(rad(phi)), cy + r * Math.cos(t), cz + r * Math.sin(t) * Math.sin(rad(phi))]);
    lines.push(makeLine(phi === 90 ? "center" : "grid", pts, n));
  }
  const ring = (y, rr) => loop((t) => [cx + rr * Math.cos(t), y, cz + rr * Math.sin(t)]);
  for (let lat = -60; lat <= 60; lat += 30) {
    lines.push(makeLine("grid", ring(cy + r * Math.sin(rad(lat)), r * Math.cos(rad(lat))), n));
  }
  // Eye line: horizontal ring through the eyes (head y = 0).
  lines.push(makeLine("eyeline", ring(0, Math.sqrt(r * r - cy * cy)), n));

  const front = [0, 0, cz - Math.sqrt(r * r - cy * cy)];
  lines.push(makeLine("facing", segment(front, add(front, [0, 0, -0.7]), 2), [0, 0, -1]));
  return { lines, ball: null, anchor: HEAD.center, viewDistance: 8.5, extras: "sphere" }; // 8.5 fits the sculpted head
}

// `jaw`: optional [{p, n}] x5 in head coordinates (left cheek, left jaw, chin, right jaw,
// right cheek) fitted to the detector's contour landmarks; replaces the template jaw.
export function buildLoomis(size = 1, offset = 0, jaw = null) {
  const L = LOOMIS;
  const R = L.radius;
  const [cx, cy, cz] = L.center;
  const cutX = L.cut * R;
  const rs = Math.sqrt(R * R - cutX * cutX); // radius of the side-plane circles
  const ballN = (p) => sub(p, L.center);
  const ballZ = (x, y) => cz - Math.sqrt(Math.max(0, R * R - x * x - (y - cy) ** 2));
  const third = L.noseY - cy;
  const lines = [];

  // Brow line: the ball's equator, stopping at the side planes.
  lines.push(makeLine("brow", loop((t) => {
    const p = [cx + R * Math.cos(t), cy, cz + R * Math.sin(t)];
    return Math.abs(p[0]) <= cutX ? p : null;
  }), ballN));

  // Center line over the ball (the lower front quarter is covered by the face).
  lines.push(makeLine("center", loop((t) => {
    const p = [0, cy + R * Math.cos(t), cz + R * Math.sin(t)];
    return p[1] > cy && p[2] < cz ? null : p;
  }), ballN));
  // ...continuing down the face plane to the chin.
  if (!jaw) lines.push(makeLine("center", segment([0, cy, cz - R], [0, L.chin[1] + 0.05, L.chin[2]]), [0, 0, -1]));

  // Thirds: hairline on the ball, nose base and chin on the face.
  const hairY = cy - third;
  const hw = Math.sqrt(Math.max(0, R * R - (hairY - cy) ** 2)) * 0.75;
  lines.push(makeLine("tick", Array.from({ length: 41 }, (_, i) => {
    const x = -hw + (2 * hw * i) / 40;
    return [x, hairY, ballZ(x, hairY)];
  }), ballN));
  lines.push(makeLine("tick", segment([-0.5, L.noseY, 0.04], [0.5, L.noseY, 0.04]), [0, 0, -1]));
  if (!jaw) lines.push(makeLine("tick", segment([-0.3, L.chin[1], L.chin[2]], [0.3, L.chin[1], L.chin[2]]), [0, 0, -1]));

  for (const s of [-1, 1]) {
    const sideN = [s, 0, 0];
    // Side plane: the flat cut on each side of the ball, with its crosshair.
    lines.push(makeLine("side", loop((t) => [s * cutX, cy + rs * Math.cos(t), cz + rs * Math.sin(t)]), sideN));
    lines.push(makeLine("sideGuide", segment([s * cutX, cy - rs, cz], [s * cutX, cy + rs, cz]), sideN));
    lines.push(makeLine("sideGuide", segment([s * cutX, cy, cz - rs], [s * cutX, cy, cz + rs]), sideN));
    // Ear: on the side plane, just behind the vertical guide, below the brow line.
    const ear = [s * cutX, cy + rs * 0.45, cz + rs * 0.2];
    lines.push(makeLine("feature", loop((t) => [s * cutX, ear[1] + 0.3 * Math.sin(t), ear[2] + 0.14 * Math.cos(t)]), sideN));
    // Jaw: from under the side plane down and forward to the chin.
    if (!jaw) lines.push(makeLine("jaw", bezier([s * cutX, cy + rs, cz], [s * cutX * 0.92, L.chin[1] - 0.15, cz - R * 0.35],
      // Normal leans forward so the far jaw stays visible as the cheek silhouette in 3/4 views.
      [s * 0.22, L.chin[1], L.chin[2]]), [s * 0.4, 0.2, -0.9]));
    // Eye: an oval wrapped onto the front of the ball, below the brow line.
    const e = L.eye;
    lines.push(makeLine("feature", loop((t) => {
      const x = s * e.x + e.a * Math.cos(t), y = e.y + e.b * Math.sin(t);
      return [x, y, ballZ(x, y) - 0.03];
    }), ballN));
  }
  // Chin curve joining the two jaw lines.
  if (!jaw) lines.push(makeLine("jaw", bezier([-0.22, L.chin[1], L.chin[2]], [0, L.chin[1] + 0.12, L.chin[2] - 0.05],
    [0.22, L.chin[1], L.chin[2]], 24), [0, 0.4, -0.9]));
  // Nose: a small circle at the nose base.
  lines.push(makeLine("feature", loop((t) => [0.12 * Math.cos(t), L.noseY - 0.1 + 0.12 * Math.sin(t), -0.12]), [0, 0.2, -1]));
  // Mouth.
  lines.push(makeLine("feature", segment([-0.2, 0.98, 0.05], [0.2, 0.98, 0.05], 8), [0, 0, -1]));

  // Apply the user's size / vertical offset (positive offset = move up).
  const tf = (p) => (p ? [p[0] * size, p[1] * size - offset, p[2] * size] : null);
  for (const line of lines) line.pts = line.pts.map(tf);

  // Fitted jaw comes from the image, so it is not affected by size / offset.
  if (jaw) {
    lines.push({ role: "jaw", pts: catmullRom(jaw.map((j) => j.p)), nrms: catmullRom(jaw.map((j) => j.n)) });
    const chin = jaw[2].p;
    lines.push(makeLine("center", segment(tf([0, cy, cz - R]), chin), [0, 0, -1]));
    lines.push(makeLine("tick", segment(add(chin, [-0.3, 0, 0]), add(chin, [0.3, 0, 0]), 8), jaw[2].n));
  }

  return {
    lines,
    ball: { center: tf(L.center), radius: R * size, cutX: cutX * size },
    anchor: tf([0, ((cy - R) + L.chin[1]) / 2, cz * 0.75]),
    viewDistance: 9,
    extras: "loomis",
  };
}

// ---------------------------------------------------------------------------
// three.js
// ---------------------------------------------------------------------------

// Our head frame (x right, y down, z away) -> three.js (x right, y up, z toward viewer).
export const FLIP = new THREE.Matrix4().makeScale(1, -1, -1);

// Sculpted anime head (web/models/anime_head.bin, made by blender/export_head_mesh.py), already
// in head coordinates with its eyes on the template's eyes. It replaces the plain shell in
// every 3D view; until it has loaded (or if it fails) the shell is shown instead.
let headMesh = null;
export const headMeshReady = fetch(new URL("./models/anime_head.bin", import.meta.url))
  .then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(r.statusText))))
  .then((buf) => {
    const [nv, ni] = new Uint32Array(buf, 0, 2);
    const pos = new Float32Array(buf, 8, nv * 3);
    const Index = nv < 65536 ? Uint16Array : Uint32Array;
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geom.setIndex(new THREE.BufferAttribute(new Index(buf, 8 + nv * 12, ni), 1));
    geom.computeVertexNormals();
    headMesh = geom;
    return geom;
  })
  .catch((err) => { console.warn("anime head model not loaded, using the plain head", err); return null; });

// Clay matcap: the lighting lives in the material (key light upper left of the viewer), so
// the sculpt shades the same on every page, including ones whose scenes have no lights.
let clayMatcap = null;
function clayTexture() {
  if (clayMatcap) return clayMatcap;
  const n = 256, c = document.createElement("canvas");
  c.width = c.height = n;
  const ctx = c.getContext("2d"), img = ctx.createImageData(n, n);
  const L = [-0.45, 0.55, 0.7], ln = Math.hypot(...L);
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const x = (i + 0.5) / n * 2 - 1, y = 1 - (j + 0.5) / n * 2, zz = 1 - x * x - y * y;
      const z = Math.sqrt(Math.max(0, zz));
      const diffuse = Math.max(0, (x * L[0] + y * L[1] + z * L[2]) / ln);
      const v = Math.min(1, 0.38 + 0.62 * diffuse + 0.12 * (1 - z) ** 3); // ambient + key + soft rim
      const k = (j * n + i) * 4;
      img.data[k] = 222 * v; img.data[k + 1] = 214 * v; img.data[k + 2] = 206 * v; img.data[k + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  clayMatcap = new THREE.CanvasTexture(c);
  clayMatcap.colorSpace = THREE.SRGBColorSpace;
  return clayMatcap;
}

// Shaded sculpt plus faint construction lines on top, so the angle reads from the face itself.
function addSculpt(group, toLocal, palette, shellParts) {
  const mat = new THREE.MeshMatcapMaterial({
    matcap: clayTexture(),
    color: palette?.sculpt ?? 0xffffff,
    polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1, // lines on the skin win
  });
  const mesh = new THREE.Mesh(headMesh.clone(), mat);
  const o = toLocal([0, 0, 0]);
  // Mesh vertices are head coordinates; shift them by the anchor like every other point.
  mesh.position.copy(o);
  for (const part of shellParts) group.remove(part), part.geometry.dispose(), part.material.dispose();
  // Lines under the skin still show, faintly, like hidden lines in a construction drawing.
  for (const line of group.children.filter((c) => c.isLine)) {
    const hidden = line.material.clone();
    hidden.opacity *= 0.3;
    hidden.depthFunc = THREE.GreaterDepth;
    hidden.depthWrite = false;
    group.add(new THREE.Line(line.geometry, hidden));
  }
  group.add(mesh);
}

// palette (optional): { roles: { center: "#..", ... }, shell, shellOpacity, eye, nose }.
// Without it the head keeps the default colours, so the pose checker is unaffected.
export function makeHead3D(con, ghost, palette = null) {
  const group = new THREE.Group();
  group.matrixAutoUpdate = false;
  const anchor = new THREE.Vector3(...con.anchor);
  const toLocal = (p) => new THREE.Vector3(...p).sub(anchor);

  for (const line of con.lines) {
    if (ghost && !GHOST_ROLES.has(line.role)) continue;
    // Split at gaps (null points) into separate polylines.
    const runs = [[]];
    for (const p of line.pts) {
      if (p) runs[runs.length - 1].push(toLocal(p));
      else if (runs[runs.length - 1].length) runs.push([]);
    }
    const st = STYLES[line.role];
    const mat = new THREE.LineBasicMaterial({
      color: ghost ? 0xffffff : (palette?.roles?.[line.role] ?? st.color),
      transparent: true,
      opacity: ghost ? 0.3 : Math.max(0.45, st.front),
    });
    for (const run of runs) {
      if (run.length > 1) group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(run), mat));
    }
  }
  if (ghost) return group;

  // palette.flat: unlit fills, so the head reads as a drawing rather than a shaded volume.
  const Fill = palette?.flat ? THREE.MeshBasicMaterial : THREE.MeshLambertMaterial;
  const shellMat = new Fill({
    color: palette?.shell ?? 0x3a4150, transparent: true, opacity: palette?.shellOpacity ?? 0.35, depthWrite: false,
  });
  if (con.ball) {
    // Ball with its sides flattened at the cut planes.
    const { center, radius, cutX } = con.ball;
    const geom = new THREE.SphereGeometry(radius * 0.99, 64, 40);
    const pos = geom.attributes.position;
    for (let i = 0; i < pos.count; i++) pos.setX(i, Math.max(-cutX, Math.min(cutX, pos.getX(i))));
    geom.computeVertexNormals();
    const shell = new THREE.Mesh(geom, shellMat);
    shell.position.copy(toLocal(center));
    group.add(shell);
  } else {
    const shell = new THREE.Mesh(new THREE.SphereGeometry(HEAD.radius * 0.995, 48, 32), shellMat);
    shell.position.copy(toLocal(HEAD.center));
    group.add(shell);
    // Simple face features so the front is obvious: eyes and nose.
    const eyeMat = new Fill({ color: palette?.eye ?? 0xffffff });
    for (const x of [-0.5, 0.5]) {
      const eye = new THREE.Mesh(new THREE.SphereGeometry(0.13, 16, 12), eyeMat);
      const z = HEAD.center[2] - Math.sqrt(HEAD.radius ** 2 - HEAD.center[1] ** 2 - x * x);
      eye.position.copy(toLocal([x, 0, z]));
      group.add(eye);
    }
    const nose = new THREE.Mesh(new THREE.ConeGeometry(0.1, 0.35, 16), new Fill({ color: palette?.nose ?? 0x5b8cff }));
    nose.rotation.x = -Math.PI / 2; // cone tip (+y) -> -z, i.e. out of the face
    nose.position.copy(toLocal([0, 0.45, -0.28]));
    group.add(nose);
  }
  const shellParts = group.children.filter((c) => c.isMesh);
  if (headMesh) addSculpt(group, toLocal, palette, shellParts);
  else headMeshReady.then((g) => g && addSculpt(group, toLocal, palette, shellParts));
  return group;
}

export function rToMatrix4(R) {
  const m = new THREE.Matrix4();
  m.set(R[0][0], R[0][1], R[0][2], 0, R[1][0], R[1][1], R[1][2], 0, R[2][0], R[2][1], R[2][2], 0, 0, 0, 0, 1);
  return m;
}

export function disposeGroup(group, scene) {
  if (!group) return;
  scene?.remove(group);
  group.traverse((o) => {
    o.geometry?.dispose();
    o.material?.dispose();
  });
}

// Rotate a head group (built by makeHead3D) to a pose.
export function setHeadPose(group, angles) {
  group.matrix.copy(FLIP).multiply(rToMatrix4(anglesToR(angles)));
  group.matrixWorldNeedsUpdate = true;
}
