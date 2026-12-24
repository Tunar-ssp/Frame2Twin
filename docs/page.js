import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

THREE.ColorManagement.enabled = false;   // the colours are ready to show, nothing to convert
const $ = id => document.getElementById(id);
const calm = matchMedia("(prefers-reduced-motion:reduce)").matches;
const ORANGE = 0xc4501b, INK = 0x1d211a;
const load = async (name, kind) => {
  const answer = await fetch("data/" + name);
  if (!answer.ok) throw new Error(name + " is missing");
  return answer[kind]();
};

// One 3D figure. It only draws when it is on the screen and something changed.
function stage(canvas, { from, at, fov = 42 }) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.localClippingEnabled = true;
  const scene = new THREE.Scene(), world = new THREE.Group();
  world.rotation.x = Math.PI;            // the model has y down
  scene.add(world);
  const eye = new THREE.PerspectiveCamera(fov, 1, 0.03, 100);
  eye.position.set(...from);
  const turn = new OrbitControls(eye, canvas);
  turn.target.set(...at);
  turn.enableDamping = !calm;
  turn.enableZoom = false;               // the wheel belongs to the page
  turn.enablePan = false;
  turn.update();
  const me = { scene, world, eye, turn, dirty: true, each: null, seen: false };
  const fit = () => {
    const { clientWidth: w, clientHeight: h } = canvas.parentElement;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    eye.aspect = w / h;
    eye.updateProjectionMatrix();
    me.dirty = true;
  };
  const sizes = new ResizeObserver(fit);
  sizes.observe(canvas.parentElement);
  turn.addEventListener("change", () => { me.dirty = true; });
  const watch = new IntersectionObserver(([e]) => { me.seen = e.isIntersecting; });
  watch.observe(canvas);
  let last = 0;
  const loop = now => {
    requestAnimationFrame(loop);
    const step = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (!me.seen) return;
    me.each?.(step);
    if (turn.enabled) turn.update();
    if (me.dirty) { me.dirty = false; renderer.render(scene, eye); }
  };
  fit();
  requestAnimationFrame(loop);
  return me;
}

// The finished model, used in figures 1 and 4
let roomFile;
async function finishedRoom() {
  roomFile ??= load("room.bin", "arrayBuffer");
  const bytes = await roomFile;
  const [points, faces] = new Uint32Array(bytes, 0, 2);
  const box = new Float32Array(bytes, 8, 6);
  let at = 32;
  const index = new Uint32Array(bytes, at, faces * 3); at += faces * 12;
  const place = new Uint16Array(bytes, at, points * 3); at += points * 6;
  const colour = new Uint8Array(bytes, at, points * 3);
  const g = new THREE.BufferGeometry();
  g.setIndex(new THREE.BufferAttribute(index, 1));
  g.setAttribute("position", new THREE.BufferAttribute(place, 3, true));
  g.setAttribute("color", new THREE.BufferAttribute(colour, 3, true));
  const room = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true }));
  room.position.set(box[0], box[1], box[2]);
  room.scale.set(box[3] - box[0], box[4] - box[1], box[5] - box[2]);
  g.boundingSphere = new THREE.Sphere(new THREE.Vector3(.5, .5, .5), 1);
  return room;
}
const SIDE = { from: [-0.55, 4.0, 4.7], at: [-0.75, -0.62, -0.15] };

/* Figure 1: the walk */
async function walk() {
  const [room, path, clip] = await Promise.all([finishedRoom(), load("walk.json", "json"), load("walk.mp4", "blob")]);
  const VIEW = { side: SIDE, top: { from: [-0.15, 8.6, -0.35], at: [-0.15, 0, -0.36] } };
  const s = stage($("room"), VIEW.side);
  s.turn.maxPolarAngle = 1.45;
  s.world.add(room);

  // the camera: a small pyramid, 640 x 480 with focal length 525
  const deep = 0.34, w = deep * 320 / 525, h = deep * 240 / 525;
  const corner = [[-w, -h], [w, -h], [w, h], [-w, h]].map(([x, y]) => [x, y, deep]);
  const cone = new THREE.Group();
  cone.matrixAutoUpdate = false;
  const sides = new THREE.BufferGeometry();
  sides.setAttribute("position", new THREE.Float32BufferAttribute([0, 1, 2, 3].flatMap(i => [0, 0, 0, ...corner[i], ...corner[(i + 1) % 4]]), 3));
  cone.add(new THREE.Mesh(sides, new THREE.MeshBasicMaterial({ color: ORANGE, transparent: true, opacity: .82, side: THREE.DoubleSide, depthTest: false })));
  const edge = new THREE.BufferGeometry();
  edge.setAttribute("position", new THREE.Float32BufferAttribute([0, 1, 2, 3].flatMap(i => [0, 0, 0, ...corner[i], ...corner[i], ...corner[(i + 1) % 4]]), 3));
  cone.add(new THREE.LineSegments(edge, new THREE.LineBasicMaterial({ color: 0xffffff, depthTest: false })));
  cone.children.forEach((c, i) => { c.renderOrder = 5 + i; });
  s.world.add(cone);
  const truth = new THREE.Mesh(new THREE.SphereGeometry(0.035, 16, 12), new THREE.MeshBasicMaterial({ color: INK, depthTest: false, transparent: true }));
  truth.renderOrder = 8;
  s.world.add(truth);
  const count = path.pose.length;
  // the trail is a thin tube, lines are only one pixel wide in WebGL
  const spots = path.pose.map(p => new THREE.Vector3(p[3], p[7], p[11]));
  const curve = new THREE.CatmullRomCurve3(spots);
  const PIECES = 1200, ROUND = 5;
  const way = [0];                       // how much of the walk is done at each photo
  for (let i = 1; i < count; i++) way.push(way[i - 1] + spots[i].distanceTo(spots[i - 1]));
  way.forEach((d, i) => { way[i] = d / way.at(-1) || 0; });
  const tube = new THREE.TubeGeometry(curve, PIECES, 0.011, ROUND);
  const trail = new THREE.Mesh(tube, new THREE.MeshBasicMaterial({ color: ORANGE, depthTest: false }));
  trail.renderOrder = 4;
  s.world.add(trail);

  const film = $("film"), slider = $("time"), said = $("said"), play = $("play");
  film.src = URL.createObjectURL(clip);   // some servers can't jump inside a video, this always can
  slider.max = count - 1;
  let now = 0, view = "side", running = false, fly = null;
  const show = i => {
    now = Math.max(0, Math.min(count - 1, i));
    const n = Math.round(now), p = path.pose[n], t = path.true[n];
    cone.matrix.set(...p, 0, 0, 0, 1);
    truth.position.set(...t);
    const a = Math.floor(way[Math.max(0, n - 75)] * PIECES), b = Math.floor(way[n] * PIECES);
    tube.setDrawRange(a * ROUND * 6, Math.max(0, b - a) * ROUND * 6);
    slider.value = n;
    said.innerHTML = "Found <b></b> from the true place";
    said.querySelector("b").textContent = path.cm[n].toFixed(1) + " cm";
    if (view === "eye") lookOut(p);
    s.dirty = true;
  };
  const lookOut = p => {
    const m = new THREE.Matrix4().makeRotationX(Math.PI).multiply(new THREE.Matrix4().set(...p, 0, 0, 0, 1)).multiply(new THREE.Matrix4().makeRotationX(Math.PI));
    m.decompose(s.eye.position, s.eye.quaternion, new THREE.Vector3());
  };
  const setView = v => {
    view = v;
    document.querySelectorAll("#views button").forEach(b => b.setAttribute("aria-pressed", b.dataset.v === v));
    const eye = v === "eye";
    s.turn.enabled = !eye;
    cone.visible = truth.visible = trail.visible = !eye;
    s.eye.fov = eye ? 49 : (s.eye.aspect < 1 ? 58 : 42);
    s.eye.updateProjectionMatrix();
    if (eye) { fly = null; show(now); return; }
    fly = { t: calm ? 1 : 0, a: s.eye.position.clone(), b: new THREE.Vector3(...VIEW[v].from), c: s.turn.target.clone(), d: new THREE.Vector3(...VIEW[v].at) };
    s.dirty = true;
  };
  const go = on => {
    running = on;
    play.textContent = on ? "Stop" : "Play";
    if (on) { if (now >= count - 1) { show(0); film.currentTime = 0; } film.play().catch(() => go(false)); } else film.pause();
  };
  s.each = step => {
    if (running) {
      const i = film.currentTime * 15;
      if (film.ended || i >= count - 1) { show(count - 1); go(false); } else if (Math.round(i) !== Math.round(now)) show(i);
    }
    if (fly) {
      fly.t = Math.min(1, fly.t + step / 0.9);
      const k = 1 - (1 - fly.t) ** 3;
      s.eye.position.lerpVectors(fly.a, fly.b, k);
      s.turn.target.lerpVectors(fly.c, fly.d, k);
      s.eye.lookAt(s.turn.target);
      if (fly.t === 1) fly = null;
      s.dirty = true;
    }
  };
  slider.addEventListener("input", () => { go(false); show(+slider.value); film.currentTime = (+slider.value + .5) / 15; });
  play.addEventListener("click", () => go(!running));
  $("views").addEventListener("click", e => { if (e.target.dataset.v) setView(e.target.dataset.v); });
  if (s.eye.aspect < 1) { s.eye.fov = 58; s.eye.updateProjectionMatrix(); }
  film.addEventListener("loadeddata", () => { if (!running) film.currentTime = (now + .5) / 15; }, { once: true });
  $("wait").remove();
  show(172);
  film.currentTime = 172.5 / 15;
  if (!calm) go(true);
}

// Pieces of surface: every photo is a grid of points, alpha says which squares are real
function squares(alpha, photos, rows, columns) {
  const list = [];
  for (let p = 0; p < photos; p++) for (let r = 0; r < rows - 1; r++) for (let c = 0; c < columns - 1; c++) {
    const i = (p * rows + r) * columns + c;
    if (alpha[i * 4 + 3]) list.push(i, i + 1, i + columns, i + 1, i + columns + 1, i + columns);
  }
  return new THREE.BufferAttribute(new Uint32Array(list), 1);
}
const metres = (raw, { lo, hi }) => Float32Array.from(raw, (v, i) => lo[i % 3] + v / 65535 * (hi[i % 3] - lo[i % 3]));
const skin = () => new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });

/* Figure 4: the pieces */
async function pieces() {
  const [bytes, info, room] = await Promise.all([load("pieces.bin", "arrayBuffer"), load("pieces.json", "json"), finishedRoom()]);
  const n = info.groups.length, per = info.rows * info.columns * info.photos;
  const shape = $("join").parentElement, wide = shape.clientWidth / shape.clientHeight;
  const back = wide < 1 ? 1 : Math.max(1, 2.15 / wide);   // step back when the figure is not wide enough
  const TABLE = { from: [0, 6.5 * back, 4.5 * back], at: [0, -0.45, 0.12] };
  const s = stage($("join"), TABLE);
  s.world.add(room);
  const { min, max } = new THREE.Box3().setFromObject(room, true);
  const narrow = s.eye.aspect < 1, across = narrow ? 4 : 8, lines = Math.ceil(n / across);
  const xyz = metres(new Uint16Array(bytes, 0, n * per * 3), info), rgb = new Uint8Array(bytes, n * per * 6, n * per * 4);
  const material = skin(), space = narrow ? 1.12 : 1.36;
  const groups = info.groups.map((m, k) => {
    const g = new THREE.BufferGeometry(), colour = rgb.slice(k * per * 4, (k + 1) * per * 4), middle = info.middle[k];
    g.setIndex(squares(colour, info.photos, info.rows, info.columns));
    const paint = new Uint8Array(per * 3);
    for (let i = 0; i < per; i++) for (let c = 0; c < 3; c++) paint[i * 3 + c] = colour[i * 4 + c];
    g.setAttribute("position", new THREE.BufferAttribute(xyz.slice(k * per * 3, (k + 1) * per * 3), 3));
    g.setAttribute("color", new THREE.BufferAttribute(paint, 3, true));
    g.translate(-middle[0], -middle[1], -middle[2]);
    const p = new THREE.Vector3(), q = new THREE.Quaternion(), z = new THREE.Vector3();
    new THREE.Matrix4().set(...m, 0, 0, 0, 1).multiply(new THREE.Matrix4().makeTranslation(...middle)).decompose(p, q, z);
    const mesh = new THREE.Mesh(g, material);
    mesh.frustumCulled = false;
    s.world.add(mesh);
    const row = Math.floor(k / across), column = k % across;
    const a = new THREE.Vector3((column - (across - 1) / 2) * space, 0, ((lines - 1) / 2 - row) * space * (narrow ? 1 : 1.02));
    const tilt = new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.55, 0.35 * Math.sin(k * 2.4), 0.18 * Math.sin(k * 5.1)));
    return { mesh, p, q, z: z.x, a, tilt, small: 0.68 / info.radius[k] };
  });
  // the finished surface on the left of the cut, the raw photos on the right
  const left = new THREE.Plane(new THREE.Vector3(-1, 0, 0)), right = new THREE.Plane(new THREE.Vector3(1, 0, 0));
  const mix = $("mix");
  let touched = false;
  s.turn.addEventListener("start", () => { touched = true; });
  const put = () => {
    // first half: the pieces move. Second half: the cut goes over the room
    const v = Math.min(1, mix.value * 2), done = Math.max(0, mix.value * 2 - 1);
    room.visible = done > 0;
    left.constant = min.x + (max.x - min.x) * done;
    right.constant = -left.constant;
    room.material.clippingPlanes = done < 1 ? [left] : null;
    material.clippingPlanes = done > 0 ? [right] : null;
    document.querySelectorAll("#pieces .ends button").forEach(b => b.setAttribute("aria-pressed", Math.abs(b.value - mix.value) < 0.01));
    if (!touched) {
      const k = v * v * (3 - 2 * v);
      s.eye.position.lerpVectors(new THREE.Vector3(...TABLE.from), new THREE.Vector3(...SIDE.from), k);
      s.turn.target.lerpVectors(new THREE.Vector3(...TABLE.at), new THREE.Vector3(...SIDE.at), k);
      s.eye.lookAt(s.turn.target);
    }
    groups.forEach((g, k) => {
      let t = Math.max(0, Math.min(1, v * 1.7 - k / n * 0.7));
      t = t * t * (3 - 2 * t);
      g.mesh.position.lerpVectors(g.a, g.p, t);
      g.mesh.position.y -= Math.sin(t * Math.PI) * 0.9;     // lifted while it moves
      g.mesh.quaternion.slerpQuaternions(g.tilt, g.q, t);
      g.mesh.scale.setScalar(g.small + (g.z - g.small) * t);
      g.mesh.visible = done < 1;
    });
    s.dirty = true;
  };
  if (narrow) { s.eye.fov = 66; s.eye.updateProjectionMatrix(); }
  let aim = null;
  mix.addEventListener("input", () => { aim = null; put(); });
  document.querySelectorAll("#pieces .ends button").forEach(b => { b.onclick = () => { aim = +b.value; }; });
  s.each = step => {
    if (aim === null) return;
    const gap = aim - mix.value, move = calm ? 1 : step / 5;
    mix.value = Math.abs(gap) <= move ? aim : +mix.value + Math.sign(gap) * move;
    if (+mix.value === aim) aim = null;
    put();
  };
  put();
}

/* Figure 5: the matrix */
async function matrix() {
  const [bytes, info] = await Promise.all([load("matrix.bin", "arrayBuffer"), load("matrix.json", "json")]);
  const n = info.photos * info.rows * info.columns;
  const s = stage($("wrong"), { from: [-0.45, 4.1, 4.5], at: [-0.45, -0.6, -0.1] });
  const g = new THREE.BufferGeometry(), all = metres(new Uint16Array(bytes, 0, n * 6), info), rgba = new Uint8Array(bytes, n * 12, n * 4);
  const paint = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) paint[i * 3 + c] = rgba[i * 4 + c];
  g.setIndex(squares(rgba, info.photos, info.rows, info.columns));
  g.setAttribute("position", new THREE.BufferAttribute(all.subarray(0, n * 3), 3));
  g.setAttribute("bad", new THREE.BufferAttribute(all.subarray(n * 3), 3));
  g.setAttribute("color", new THREE.BufferAttribute(paint, 3, true));
  const material = skin(), mix = { value: 1 };
  material.onBeforeCompile = shader => {
    shader.uniforms.mixed = mix;
    shader.vertexShader = "attribute vec3 bad; uniform float mixed;\n" + shader.vertexShader.replace("#include <begin_vertex>", "vec3 transformed = mix(position, bad - vec3(1.35, .5, .1), mixed);");
  };
  const mesh = new THREE.Mesh(g, material);
  mesh.frustumCulled = false;
  s.world.add(mesh);
  let aim = 1;
  const set = v => {
    aim = v;
    $("bad").setAttribute("aria-pressed", v === 1);
    $("good").setAttribute("aria-pressed", v === 0);
    if (calm) mix.value = v;
    s.dirty = true;
  };
  $("bad").onclick = () => set(1);
  $("good").onclick = () => set(0);
  if (s.eye.aspect < 1) { s.eye.fov = 62; s.eye.updateProjectionMatrix(); }
  s.each = step => {
    if (mix.value === aim) return;
    const move = step / 1.3;
    mix.value = Math.abs(aim - mix.value) <= move ? aim : mix.value + Math.sign(aim - mix.value) * move;
    s.dirty = true;
  };
}

/* Flat figures */
const svg = (name, at, words) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const k in at) e.setAttribute(k, at[k]);
  if (words !== undefined) e.textContent = words;
  return e;
};

async function bend() {
  const [old, fresh] = await Promise.all([load("join_old.json", "json"), load("join_new.json", "json")]);
  const all = [...old.path, ...old.true, ...fresh.path], xs = all.map(p => p[0]), ys = all.map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys), W = 560, H = 420, pad = 26;
  const k = Math.min((W - 2 * pad) / (x1 - x0), (H - 2 * pad) / (y1 - y0));
  const at = ([x, y]) => [(W - k * (x1 - x0)) / 2 + (x - x0) * k, (H + k * (y1 - y0)) / 2 - (y - y0) * k];
  const line = p => p.map((q, i) => (i ? "L" : "M") + at(q).map(v => v.toFixed(1)).join(" ")).join("");
  for (const [id, data] of [["before", old], ["after", fresh]]) {
    const e = $(id);
    e.append(svg("path", { d: line(data.path), fill: "none", stroke: "#c4501b", "stroke-width": 5, "stroke-linejoin": "round" }));
    e.append(svg("path", { d: line(data.true), fill: "none", stroke: "#1d211a", "stroke-width": 1.6, "stroke-linejoin": "round" }));
    const [x, y] = at(data.true[Math.min(246, data.true.length - 1)]);
    e.append(svg("circle", { cx: x, cy: y, r: 11, fill: "none", stroke: "#1d211a", "stroke-width": 2.5 }));
    const m = k;
    e.append(svg("path", { d: `M${W - pad - m} ${H - 18}h${m}m0 -5v10m${-m} 0v-10`, stroke: "#1d211a", "stroke-width": 1.5, fill: "none" }));
    e.append(svg("text", { x: W - pad - m / 2, y: H - 27, "text-anchor": "middle", class: "k" }, "1 m"));
  }
}

async function errors() {
  const { cm } = await load("walk.json", "json"), e = $("dots");
  const draw = () => {
    const w = e.clientWidth, left = 8, right = 14, wide = w - left - right, most = 10.5;
    const r = Math.max(1.7, Math.min(4.3, w / 260)), gap = r * 2 + .7, columns = Math.floor(wide / gap), tall = Array(columns).fill(0);
    const spots = [...cm].sort((a, b) => a - b).map(v => { const c = Math.min(columns - 1, Math.floor(v / most * columns)); return [left + (c + .5) * gap, tall[c]++, v]; });
    const h = Math.max(...tall) * gap + 24, base = h;
    e.replaceChildren();
    e.setAttribute("height", h + 46);
    const x = v => left + v / most * wide;
    for (const [px, n, v] of spots) e.append(svg("circle", { cx: px.toFixed(1), cy: (base - (n + .5) * gap).toFixed(1), r, fill: v > 5 ? "#1d211a" : "#c4501b" }));
    e.append(svg("path", { d: `M${left} ${base + 1}H${w - right}`, stroke: "#1d211a" }));
    for (let v = 0; v <= 10; v += 2) e.append(svg("text", { x: x(v), y: base + 22, "text-anchor": v ? "middle" : "start" }, v ? String(v) : "0"));
    e.append(svg("text", { x: left, y: base + 42 }, "centimetres from the true place"));
    const worst = Math.max(...cm);
    e.append(svg("text", { x: w - right, y: base - gap - 14, "text-anchor": "end", class: "k" }, `the worst one, ${worst.toFixed(1)} cm`));
  };
  const sizes = new ResizeObserver(draw);
  sizes.observe(e);
}

async function memory() {
  const rows = await load("memory.json", "json"), e = $("mem");
  const draw = () => {
    const w = e.clientWidth, h = 300, left = 52, right = 30, top = 26, low = h - 44, most = 1600;
    const x = v => left + v / 1500 * (w - left - right), y = v => low - v / most * (low - top);
    e.replaceChildren();
    e.setAttribute("height", h);
    for (const v of [0, 500, 1000, 1500]) {
      e.append(svg("path", { d: `M${left} ${y(v)}H${w - right}`, stroke: v ? "#cfd3ca" : "#1d211a" }));
      e.append(svg("text", { x: left - 8, y: y(v) + 5, "text-anchor": "end" }, v === 0 ? "0" : v / 1000 + " GB"));
      if (v) e.append(svg("text", { x: x(v), y: low + 21, "text-anchor": "middle" }, String(v)));
    }
    e.append(svg("text", { x: x(750), y: low + 41, "text-anchor": "middle" }, "photos"));
    e.append(svg("path", { d: rows.map((r, i) => (i ? "L" : "M") + x(r.photos) + " " + y(r.mb)).join(""), fill: "none", stroke: "#c4501b", "stroke-width": 3 }));
    rows.forEach((r, i) => {
      e.append(svg("circle", { cx: x(r.photos), cy: y(r.mb), r: 6, fill: "#c4501b", stroke: "#fff", "stroke-width": 2 }));
      if (i === 0 || i === rows.length - 1) e.append(svg("text", { x: x(r.photos), y: y(r.mb) - 15, "text-anchor": i ? "end" : "middle", class: "k" }, (r.mb / 1000).toFixed(1) + " GB"));
    });
  };
  const sizes = new ResizeObserver(draw);
  sizes.observe(e);
}

$("cut").addEventListener("input", e => e.target.parentElement.style.setProperty("--x", e.target.value + "%"));
const tell = id => error => { console.error(error); const w = $(id); if (w) w.textContent = "This figure could not load: " + error.message; };
walk().catch(tell("wait"));
pieces().catch(tell());
matrix().catch(tell());
bend().catch(tell());
errors().catch(tell());
memory().catch(tell());
