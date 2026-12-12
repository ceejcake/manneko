// The draggable 3D head for lightweight.html. It reuses head.js (the same head as
// browse.html), so swapping the head model there changes it here too.
// Talks to lightweight.js only through window.lightweightPose and the "posechange" event.
import * as THREE from "three";
import { buildLoomis, makeHead3D, setHeadPose } from "./head.js";

const view = document.getElementById("head-view");
const api = window.lightweightPose;

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio || 1);
view.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color("#ffffff");
const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);

// Plain inks for a plain page: dark construction lines, link blue for where it faces.
const palette = {
  roles: {
    grid: "#b5b5b5", outline: "#222222", jaw: "#222222", feature: "#222222", side: "#666666", sideGuide: "#b5b5b5",
    center: "#0b57d0", eyeline: "#0b57d0", brow: "#0b57d0", tick: "#0b57d0", facing: "#0b57d0",
  },
  flat: true,
  shell: "#f2f2f2",
  shellOpacity: 0.85,
  eye: "#ffffff",
  nose: "#0b57d0",
};
const con = buildLoomis(1, 0, null);
const head = makeHead3D(con, false, palette);
scene.add(head);
camera.position.set(0, 0, con.viewDistance);
camera.lookAt(0, 0, 0);
setHeadPose(head, api.get());

document.addEventListener("posechange", (e) => setHeadPose(head, e.detail));

// Drag turns and tips the head; Shift+drag rolls it; double-click faces front.
let drag = null;
view.addEventListener("pointerdown", (e) => {
  drag = { x: e.clientX, y: e.clientY, pose: api.get() };
  try { view.setPointerCapture(e.pointerId); } catch { /* already released */ }
});
view.addEventListener("pointermove", (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  const speed = 180 / Math.max(view.clientWidth, 260);
  api.set(e.shiftKey
    ? { roll: drag.pose.roll + dx * speed }
    : { yaw: drag.pose.yaw + dx * speed, pitch: drag.pose.pitch - dy * speed });
});
const endDrag = () => { drag = null; };
view.addEventListener("pointerup", endDrag);
view.addEventListener("pointercancel", endDrag);
view.addEventListener("dblclick", () => api.set({ yaw: 0, pitch: 0, roll: 0 }));

function resize() {
  const w = view.clientWidth, h = view.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(view);
renderer.setAnimationLoop(() => renderer.render(scene, camera));
