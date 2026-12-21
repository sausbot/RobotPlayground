// RobotPlayground front end: draws the MuJoCo scene streamed by playground/server.py.
// The renderer only needs a scene description + per-body poses, so the physics backend
// can later be swapped (e.g. MuJoCo WASM running in the page) without touching this file much.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const GEOM = { PLANE: 0, HFIELD: 1, SPHERE: 2, CAPSULE: 3, ELLIPSOID: 4, CYLINDER: 5, BOX: 6, MESH: 7 };
const $ = (id) => document.getElementById(id);

// ---------- three.js setup ----------
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
$("view").appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1a2230);
scene.fog = new THREE.Fog(0x1a2230, 12, 30);

const camera = new THREE.PerspectiveCamera(45, 1, 0.05, 100);
camera.up.set(0, 0, 1);                      // MuJoCo is z-up
camera.position.set(-1.5, -6.5, 4.5);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0.3, 0, 0);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.49;

scene.add(new THREE.HemisphereLight(0xdde8ff, 0x303040, 1.4));
const sun = new THREE.DirectionalLight(0xffffff, 2.2);
sun.position.set(-3, -4, 8);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -5, right: 5, top: 5, bottom: -5, near: 1, far: 20 });
sun.shadow.bias = -0.0005;
scene.add(sun);

function resize() {
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);
resize();

// ---------- scene building ----------
let world = null;          // THREE.Group holding the current robot + arena
let bodies = [];           // index = MuJoCo body id
let robotBody = 1;         // body to follow with the camera
const meshCache = new Map();

function floorTexture() {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d");
  g.fillStyle = "#2b3a4c"; g.fillRect(0, 0, 128, 128);
  g.fillStyle = "#26344400"; g.fillRect(0, 0, 64, 64);
  g.strokeStyle = "#5a6d85"; g.lineWidth = 2; g.strokeRect(0, 0, 128, 128);
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function meshGeometry(desc, meshIdx, buf) {
  const md = desc.meshes[meshIdx];
  const verts = new Float32Array(buf, md.vadr * 12, md.vnum * 3);
  const faces = new Uint32Array(buf, desc.nvert * 12 + md.fadr * 12, md.fnum * 3);
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(verts, 3));
  g.setIndex(new THREE.BufferAttribute(faces, 1));
  const flat = g.toNonIndexed();              // crisp faceted look; avoids smoothing artefacts
  flat.computeVertexNormals();
  return flat;
}

function geomObject(gd, desc, buf) {
  const [r, gc, b, a] = gd.rgba;
  const mat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(r, gc, b), roughness: 0.6, metalness: 0.1,
    transparent: a < 1, opacity: a, depthWrite: a >= 1,
  });
  const s = gd.size;
  let geo;
  switch (gd.type) {
    case GEOM.PLANE: {
      const w = 2 * (s[0] || 20), h = 2 * (s[1] || 20);
      geo = new THREE.PlaneGeometry(w, h);
      const tex = floorTexture();
      tex.repeat.set(w / 0.5, h / 0.5);
      mat.map = tex; mat.color.set(0xffffff); mat.roughness = 0.9;
      break;
    }
    case GEOM.SPHERE: geo = new THREE.SphereGeometry(s[0], 32, 16); break;
    case GEOM.ELLIPSOID: geo = new THREE.SphereGeometry(1, 24, 12); geo.scale(s[0], s[1], s[2]); break;
    case GEOM.CAPSULE: geo = new THREE.CapsuleGeometry(s[0], 2 * s[1], 8, 16); geo.rotateX(Math.PI / 2); break;
    case GEOM.CYLINDER: geo = new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 24); geo.rotateX(Math.PI / 2); break;
    case GEOM.BOX: geo = new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]); break;
    case GEOM.MESH: geo = meshGeometry(desc, gd.mesh, buf); break;
    default: return null;
  }
  const obj = new THREE.Mesh(geo, mat);
  obj.position.set(...gd.pos);
  const [qw, qx, qy, qz] = gd.quat;
  obj.quaternion.set(qx, qy, qz, qw);
  obj.castShadow = gd.type !== GEOM.PLANE && a >= 1;
  obj.receiveShadow = true;
  obj.name = gd.name;
  return obj;
}

async function buildScene(desc) {
  $("loading").classList.remove("hidden");
  let buf = meshCache.get(desc.robot);
  if (!buf && desc.meshes.length) {
    const res = await fetch(`/api/mesh/${desc.robot}.bin`);
    buf = await res.arrayBuffer();
    meshCache.set(desc.robot, buf);
  }
  if (world) {
    scene.remove(world);
    world.traverse((o) => { if (o.isMesh) { o.geometry.dispose(); o.material.map?.dispose(); o.material.dispose(); } });
  }
  // Body poses arrive in world frame, so every body is a direct child of `world`.
  world = new THREE.Group();
  bodies = [world];
  for (let i = 1; i < desc.nbody; i++) {
    const b = new THREE.Group();
    world.add(b);
    bodies.push(b);
  }
  for (const gd of desc.geoms) {
    const o = geomObject(gd, desc, buf);
    if (o) bodies[gd.body].add(o);
  }
  robotBody = desc.follow_body;
  scene.add(world);
  updateUI(desc);
  $("loading").classList.add("hidden");
}

function applyPoses(arr) {
  // arr: [time, (x y z qw qx qy qz) for bodies 1..n-1]; poses are world-frame so bodies are flat.
  for (let i = 1; i < bodies.length; i++) {
    const k = 1 + (i - 1) * 7;
    const b = bodies[i];
    b.position.set(arr[k], arr[k + 1], arr[k + 2]);
    b.quaternion.set(arr[k + 4], arr[k + 5], arr[k + 6], arr[k + 3]);
  }
}

// ---------- UI ----------
let current = null, lastStatus = null;

function send(msg) { if (ws?.readyState === 1) ws.send(JSON.stringify(msg)); }

function updateUI(desc) {
  current = desc.robot;
  const box = $("robots");
  box.innerHTML = "";
  for (const r of desc.robots) {
    const b = document.createElement("button");
    b.textContent = r.label;
    b.title = r.description;
    b.classList.toggle("active", r.key === desc.robot);
    b.onclick = () => { if (r.key !== current) { $("loading").classList.remove("hidden"); send({ type: "switch", robot: r.key }); } };
    box.appendChild(b);
  }
  $("robot-desc").textContent = desc.description;
  $("keys-help").textContent = "Keys: " + desc.keys_help + " (pressing a key switches to Manual)";
}

document.querySelectorAll("#mode button").forEach((b) =>
  b.addEventListener("click", () => send({ type: "auto", value: b.dataset.auto === "true" })));
document.querySelectorAll("[data-reset]").forEach((b) =>
  b.addEventListener("click", () => send({ type: "reset", what: b.dataset.reset })));
$("pause").addEventListener("click", () => send({ type: "pause", value: !lastStatus?.paused }));

const KEYMAP = { ArrowUp: "up", ArrowDown: "down", ArrowLeft: "left", ArrowRight: "right", " ": "stop" };
window.addEventListener("keydown", (e) => {
  const k = KEYMAP[e.key];
  if (!k || e.target.tagName === "INPUT") return;
  e.preventDefault();
  send({ type: "key", key: k });
});

function fmt(t) { return t == null ? "–" : t.toFixed(1) + "s"; }

function onStatus(s) {
  lastStatus = s;
  document.querySelectorAll("#mode button").forEach((b) =>
    b.classList.toggle("active", (b.dataset.auto === "true") === s.auto));
  $("score").textContent = s.score;
  $("elapsed").textContent = fmt(s.elapsed);
  $("best").textContent = fmt(s.best);
  const msg = $("message");
  msg.textContent = s.message;
  msg.classList.toggle("goal", s.message.startsWith("GOAL"));
  $("phase").textContent = s.auto ? `autopilot: ${s.phase}` : `manual: ${s.cmd}`;
  $("cmd").textContent = "";
  $("pause").textContent = s.paused ? "Resume" : "Pause";
  $("pause").classList.toggle("active", s.paused);
  $("perf").textContent = `sim ${s.time.toFixed(1)}s · real-time factor ${s.rtf.toFixed(2)}`;
}

// ---------- networking ----------
let ws = null;
function connect() {
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { $("conn").textContent = "connected"; $("conn").className = "pill on"; };
  ws.onclose = () => {
    $("conn").textContent = "disconnected"; $("conn").className = "pill off";
    setTimeout(connect, 1000);
  };
  ws.onmessage = (ev) => {
    if (typeof ev.data !== "string") {
      if (bodies.length) applyPoses(new Float32Array(ev.data));
      return;
    }
    const msg = JSON.parse(ev.data);
    if (msg.type === "scene") buildScene(msg);
    else if (msg.type === "status") onStatus(msg);
  };
}
connect();

// ---------- render loop ----------
const followOffset = new THREE.Vector3();
let wasFollowing = false;
function animate() {
  requestAnimationFrame(animate);
  const follow = $("follow").checked && bodies[robotBody];
  if (follow) {
    const p = bodies[robotBody].position;
    if (!wasFollowing) followOffset.copy(camera.position).sub(controls.target);
    controls.target.lerp(new THREE.Vector3(p.x, p.y, 0.3), 0.15);
    camera.position.copy(controls.target).add(followOffset);
  } else if (wasFollowing) {
    followOffset.set(0, 0, 0);
  }
  wasFollowing = !!follow;
  controls.update();
  if (follow) followOffset.copy(camera.position).sub(controls.target);
  renderer.render(scene, camera);
}
animate();
