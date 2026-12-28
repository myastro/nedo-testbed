// NeDO WebSocket bridge viewer — renders real solver vertex data (FR-3.2/3.3).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';

const $ = (id) => document.getElementById(id);
const wsState = $('ws-state');

// ---------------------------------------------------------------- renderer
const viewport = $('viewport');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
viewport.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d1117);
const camera = new THREE.PerspectiveCamera(50, 1, 0.01, 100);
camera.position.set(1.6, 1.2, 2.2);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.3, 0);
controls.enableDamping = true;

scene.add(new THREE.AmbientLight(0xffffff, 0.85));
const dir = new THREE.DirectionalLight(0xffffff, 1.4);
dir.position.set(2, 4, 3);
scene.add(dir);
const dir2 = new THREE.DirectionalLight(0x88aaff, 0.6);
dir2.position.set(-3, 1, -2);
scene.add(dir2);
const dir3 = new THREE.DirectionalLight(0xffeedd, 0.4);
dir3.position.set(0, -2, 2);
scene.add(dir3);

function resize() {
  const w = viewport.clientWidth, h = viewport.clientHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);

// ---------------------------------------------------------------- meshes
let clothMesh = null, clothPos = null;
let bodyMesh = null, bodyPos = null;
let hello = null;

function buildMeshes(h) {
  hello = h;
  // cloth
  const geo = new THREE.BufferGeometry();
  clothPos = new THREE.BufferAttribute(new Float32Array(h.n_verts * 3), 3);
  clothPos.setUsage(THREE.DynamicDrawUsage);
  geo.setAttribute('position', clothPos);
  // three.js expects Uint16Array/Uint32Array index buffers; a plain Int32Array
  // is not rasterized correctly (verified: zero pixels with Int32Array).
  geo.setIndex(new THREE.BufferAttribute(new Uint32Array(h.faces_flat), 1));
  const mat = new THREE.MeshStandardMaterial({
    color: 0x4499ff, side: THREE.DoubleSide, roughness: 0.55, metalness: 0.05,
  });
  clothMesh = new THREE.Mesh(geo, mat);
  clothMesh.frustumCulled = false;
  scene.add(clothMesh);

  // collider body (sphere + ground)
  const bgeo = new THREE.BufferGeometry();
  bodyPos = new THREE.BufferAttribute(new Float32Array(h.n_body * 3), 3);
  bodyPos.setUsage(THREE.DynamicDrawUsage);
  bgeo.setAttribute('position', bodyPos);
  bgeo.setIndex(new THREE.BufferAttribute(new Uint32Array(h.body_faces_flat), 1));
  const bmat = new THREE.MeshStandardMaterial({
    color: 0x556070, side: THREE.DoubleSide, roughness: 0.9,
  });
  bodyMesh = new THREE.Mesh(bgeo, bmat);
  bodyMesh.frustumCulled = false;
  scene.add(bodyMesh);

  // HUD info
  $('hud-iter').textContent = h.iterations;
  $('iter-slider').value = h.iterations;
  $('iter-value').textContent = h.iterations;
  $('hud-info').textContent =
    `${h.n_verts} verts · ${h.n_body} body verts · ${h.gpu_name} · ` +
    `net ${h.network_params} params · dt ${h.dt.toFixed(5)} · ckpt ${h.checkpoint.split('/').pop()}`;
  $('wire-toggle').addEventListener('change', (e) => {
    clothMesh.material.wireframe = e.target.checked;
    bodyMesh.material.wireframe = e.target.checked;
  });
  $('body-toggle').addEventListener('change', (e) => { bodyMesh.visible = e.target.checked; });
}

// ---------------------------------------------------------------- websocket
let ws = null, reconnectDelay = 500;
let lastFrameId = -1;
const msgCounts = { text: 0, cloth: 0, body: 0, otherBinary: 0, parseError: 0 };

function setWs(state, cls) {
  wsState.textContent = `WS: ${state}`;
  wsState.className = `badge ${cls}`;
}

function connect() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  // WS port: page served on httpPort; ws port = httpPort + 1 (server defaults 8790/8791).
  const port = parseInt(location.port, 10) + 1 || 8791;
  ws = new WebSocket(`${proto}://${location.hostname}:${port}/`);
  ws.binaryType = 'arraybuffer';

  ws.onopen = () => { setWs('connected', 'badge-ok'); reconnectDelay = 500; sendStatusRequest(); };
  ws.onclose = () => {
    setWs('disconnected — retrying', 'badge-err');
    setTimeout(connect, reconnectDelay);
    reconnectDelay = Math.min(reconnectDelay * 2, 8000);
  };
  ws.onerror = () => setWs('error', 'badge-err');

  ws.onmessage = (ev) => {
    if (typeof ev.data === 'string') {
      msgCounts.text += 1;
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === 'hello') buildMeshes(msg);
        else if (msg.type === 'state') {
          updateRunState(msg.running);
          $('hud-frame').textContent = msg.frame;
          if (hello) $('hud-time').textContent = (msg.frame * hello.dt).toFixed(3);
        }
        else if (msg.type === 'status') updateServerStatus(msg);
      } catch (e) {
        msgCounts.parseError += 1;
        console.error('ws parse error', e);
      }
      return;
    }
    const buf = ev.data;
    if (buf.byteLength < 12) { msgCounts.otherBinary += 1; return; }
    const view = new DataView(buf);
    const tagCode = view.getUint32(0, true);
    const tag = String.fromCharCode(tagCode & 0xff);
    if (tag !== 'C' && tag !== 'B') { msgCounts.otherBinary += 1; return; }
    const frame = view.getUint32(4, true);
    const count = view.getUint32(8, true);
    if (tag === 'C') msgCounts.cloth += 1;
    else msgCounts.body += 1;
    if (buf.byteLength < 12 + count * 12) return;  // truncated: ignore
    const floats = new Float32Array(buf, 12, count * 3);
    if (tag === 'C' && clothPos) {
      clothPos.array.set(floats);
      clothPos.needsUpdate = true;
      lastFrameId = frame;
      $('hud-frame').textContent = frame;
      if (hello) $('hud-time').textContent = (frame * hello.dt).toFixed(3);
    } else if (tag === 'B' && bodyPos) {
      bodyPos.array.set(floats);
      bodyPos.needsUpdate = true;
    }
  };
}

function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}
function sendStatusRequest() { send({ type: 'status_request' }); }
setInterval(sendStatusRequest, 2000);

let lastStatus = null;
function updateServerStatus(s) {
  lastStatus = s;
  $('hud-sps').textContent = s.steps_per_sec != null ? s.steps_per_sec.toFixed(1) : '–';
  if (s.iterations != null) $('hud-iter').textContent = s.iterations;
}

function updateRunState(running) {
  setRunBadge(running);
}

// ---------------------------------------------------------------- controls
function setRunBadge(running) {
  $('run-state').textContent = running ? 'running' : 'paused';
  $('run-state').className = `badge ${running ? 'badge-ok' : ''}`;
}
$('btn-play').addEventListener('click', () => { send({ type: 'control', action: 'play' }); setRunBadge(true); });
$('btn-pause').addEventListener('click', () => { send({ type: 'control', action: 'pause' }); setRunBadge(false); });
$('btn-reset').addEventListener('click', () => send({ type: 'control', action: 'reset' }));

$('iter-slider').addEventListener('input', (e) => {
  $('iter-value').textContent = e.target.value;
  // Live update while dragging (server applies per message; ordered queue).
  send({ type: 'control', action: 'set_iterations', value: parseInt(e.target.value, 10) });
});

function sendForce() {
  send({
    type: 'control', action: 'set_force',
    wind: $('wind-toggle').checked,
    strength: parseFloat($('wind-slider').value),
    drag: parseFloat($('drag-slider').value),
  });
}
$('wind-toggle').addEventListener('change', sendForce);
$('wind-slider').addEventListener('input', (e) => { $('wind-value').textContent = parseFloat(e.target.value).toFixed(1); });
$('wind-slider').addEventListener('change', sendForce);
$('drag-slider').addEventListener('input', (e) => { $('drag-value').textContent = parseFloat(e.target.value).toFixed(1); });
$('drag-slider').addEventListener('change', sendForce);
$('btn-gust').addEventListener('click', () => send({ type: 'control', action: 'gust' }));

// ---------------------------------------------------------------- FPS + render loop
let frames = 0, fpsWindowStart = performance.now(), measuredFps = 0;
function tickFps(now) {
  frames += 1;
  const elapsed = now - fpsWindowStart;
  if (elapsed >= 1000) {
    measuredFps = (frames * 1000) / elapsed;
    frames = 0;
    fpsWindowStart = now;
    $('hud-fps').textContent = measuredFps.toFixed(1);
    $('hud-fps').style.color = measuredFps >= 29 ? '#7ee787' : '#e3b341';
    send({ type: 'telemetry', fps: measuredFps, rendered: lastFrameId });
  }
}

function animate(now) {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
  tickFps(now);
}

resize();
connect();
requestAnimationFrame(animate);

// Debug hook for automated verification (harness only; reads live viewer state).
window.__nedo = {
  get frame() { return lastFrameId; },
  get fps() { return measuredFps; },
  get wsReady() { return ws ? ws.readyState : -1; },
  get hello() { return hello; },
  get msgCounts() { return { ...msgCounts }; },
  get lastStatus() { return lastStatus; },
  captureFrame() {
    // Render once, then read the WebGL canvas back immediately (works without
    // preserveDrawingBuffer when done synchronously after render). Used as
    // screenshot-independent visual evidence in headless environments.
    renderer.render(scene, camera);
    return renderer.domElement.toDataURL("image/png");
  },
  cameraDiag(mode = "current") {
    // Synchronous render + framebuffer readback under two camera modes to
    // isolate camera-orientation issues from rasterization issues.
    if (mode === "lookat") {
      camera.lookAt(0, 0.3, 0);
      camera.updateMatrixWorld();
    }
    renderer.render(scene, camera);
    const gl = renderer.getContext();
    const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
    const buf = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, buf);
    let nonbg = 0;
    for (let i = 0; i < buf.length; i += 4) {
      if (Math.abs(buf[i] - 13) > 12 || Math.abs(buf[i + 1] - 17) > 12 ||
          Math.abs(buf[i + 2] - 23) > 12) nonbg += 1;
    }
    const arr = clothPos ? clothPos.array : null;
    let centroidNDC = null;
    if (arr) {
      const n = arr.length / 3;
      let sx = 0, sy = 0, sz = 0;
      for (let i = 0; i < arr.length; i += 3) { sx += arr[i]; sy += arr[i + 1]; sz += arr[i + 2]; }
      const v = new THREE.Vector3(sx / n, sy / n, sz / n).project(camera);
      centroidNDC = [v.x, v.y, v.z];
    }
    return {
      mode, cameraPos: camera.position.toArray(),
      centroidNDC, nonBackground: nonbg, total: w * h,
    };
  },
  readPixelsGrid() {
    // Ground-truth visual evidence: render, then read the actual GPU
    // framebuffer via gl.readPixels (bypasses headless compositor capture,
    // which can drop WebGL canvases). Returns base64 PNG reconstructed from
    // framebuffer pixels (Y-flipped) + non-background pixel statistics.
    renderer.render(scene, camera);
    const gl = renderer.getContext();
    const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
    const buf = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, buf);
    // flip Y (readPixels origin is bottom-left) and build PNG via canvas 2D
    const img = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      const src = (h - 1 - y) * w * 4;
      img.set(buf.subarray(src, src + w * 4), y * w * 4);
    }
    const c2 = document.createElement("canvas");
    c2.width = w; c2.height = h;
    c2.getContext("2d").putImageData(new ImageData(img, w, h), 0, 0);
    // non-background stats (scene clear color #0d1117)
    let nonbg = 0;
    for (let i = 0; i < img.length; i += 4) {
      const r = img[i], g = img[i + 1], b = img[i + 2];
      if (Math.abs(r - 13) > 12 || Math.abs(g - 17) > 12 || Math.abs(b - 23) > 12) nonbg += 1;
    }
    return { png: c2.toDataURL("image/png"), width: w, height: h,
             nonBackgroundPixels: nonbg, totalPixels: w * h };
  },
  get renderInfo() {
    return {
      triangles: renderer.info.render.triangles,
      calls: renderer.info.render.calls,
      clothVisible: clothMesh ? clothMesh.visible : null,
      bodyVisible: bodyMesh ? bodyMesh.visible : null,
      clothVerts: clothPos ? clothPos.count : null,
      clothIndexed: clothMesh ? clothMesh.geometry.index.count : null,
      clothFirst9: clothPos ? Array.from(clothPos.array.slice(0, 9)) : null,
      clothFinite: clothPos ? Array.from(clothPos.array.slice(0, 300)).every(Number.isFinite) : null,
    };
  },
  samplePositions(n = 8) {
    if (!clothPos) return null;
    const arr = clothPos.array, out = [];
    for (let i = 0; i < Math.min(n, arr.length / 3); i++) {
      out.push([arr[i * 3], arr[i * 3 + 1], arr[i * 3 + 2]]);
    }
    return out;
  },
  meanPosition() {
    if (!clothPos) return null;
    const arr = clothPos.array, n = arr.length / 3;
    let sx = 0, sy = 0, sz = 0;
    for (let i = 0; i < arr.length; i += 3) { sx += arr[i]; sy += arr[i + 1]; sz += arr[i + 2]; }
    return [sx / n, sy / n, sz / n];
  },
};