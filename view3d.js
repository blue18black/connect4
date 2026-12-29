// 3D の盤。表示と、どこを押したかを伝えることだけを受け持つ（ルールと AI は知らない）。
import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";

const PI = Math.PI, V3 = (x, y, z) => new THREE.Vector3(x, y, z), clamp = (v, a, b) => Math.min(b, Math.max(a, v)), damp = (dt, k) => 1 - Math.exp(-dt * k);
const LITE = matchMedia("(pointer:coarse)").matches, CALM = matchMedia("(prefers-reduced-motion: reduce)").matches;

/** 舞台（光・カメラ・ドラッグで向きを変える・動いている間だけ描く）。 */
function stage(frame, { near, front, limit, points, center, lost, tap, move, step }) {
  const R = new THREE.WebGLRenderer({ antialias: true, alpha: true }), cv = R.domElement;
  cv.id = "view3d"; cv.ariaHidden = "true"; frame.append(cv);
  R.setPixelRatio(Math.min(devicePixelRatio, 2));
  R.toneMapping = THREE.NeutralToneMapping;
  R.shadowMap.enabled = true; R.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(28, 1, .1, 100);
  const pm = new THREE.PMREMGenerator(R); scene.environment = pm.fromScene(new RoomEnvironment(), .04).texture; scene.environmentIntensity = .55; pm.dispose();
  const sun = new THREE.DirectionalLight(0xfff3e2, 2); sun.castShadow = true; sun.shadow.mapSize.setScalar(LITE ? 1024 : 2048); sun.shadow.radius = 4; sun.shadow.bias = -.0004; sun.shadow.normalBias = .02;
  Object.assign(sun.shadow.camera, { left: -7, right: 7, top: 7, bottom: -7, near: 1, far: 34 });
  scene.add(sun, new THREE.HemisphereLight(0xffffff, 0x8a9088, .5));
  const cur = { ...front }, goal = { ...front }; let flat = true, dirty = 2, last = performance.now();
  const wake = () => { dirty = Math.max(dirty, 2); };
  function aim() { // 盤の角が全部入る、一番近い所にカメラを置く
    const dir = V3(Math.sin(cur.yaw) * Math.cos(cur.el), Math.sin(cur.el), Math.cos(cur.yaw) * Math.cos(cur.el)), t = Math.tan(14 * PI / 180);
    camera.position.copy(center).addScaledVector(dir, 20); camera.up.set(0, 1, 0);
    if (cur.el > 1.5) camera.up.set(0, 0, -1);
    camera.lookAt(center); camera.updateMatrixWorld();
    const q = camera.quaternion.clone().invert(); let d = 0;
    for (const p of points) { const v = p.clone().sub(center).applyQuaternion(q); d = Math.max(d, v.z + Math.abs(v.y) / t, v.z + Math.abs(v.x) / (t * camera.aspect)); }
    camera.position.copy(center).addScaledVector(dir, d * 1.015); camera.updateMatrixWorld();
  }
  const size = () => { const w = frame.clientWidth, h = frame.clientHeight; if (!w || !h) return; camera.aspect = w / h; camera.updateProjectionMatrix(); R.setSize(w, h, false); aim(); wake(); };
  new ResizeObserver(size).observe(frame); size();
  const ray = new THREE.Raycaster(), cast = e => { const b = cv.getBoundingClientRect(); ray.setFromCamera(new THREE.Vector2((e.clientX - b.left) / b.width * 2 - 1, 1 - (e.clientY - b.top) / b.height * 2), camera); return ray.ray; };
  let drag = null;
  cv.addEventListener("pointerdown", e => { if (e.button) return; drag = { id: e.pointerId, x: e.clientX, y: e.clientY, yaw: goal.yaw, el: goal.el, on: false }; if (e.pointerType !== "touch") cv.setPointerCapture(e.pointerId); });
  cv.addEventListener("pointermove", e => {
    if (drag && drag.id === e.pointerId) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (!drag.on && Math.hypot(dx, dy) > 10) { drag.on = true; move(null); }
      if (drag.on) { goal.yaw = clamp(drag.yaw - dx * .006, -limit.yaw, limit.yaw); if (e.pointerType !== "touch") goal.el = clamp(drag.el + dy * .006, limit.lo, limit.hi); wake(); return; }
    }
    if (e.pointerType === "mouse") { move(cast(e)); wake(); }
  });
  cv.addEventListener("pointerup", e => { if (drag && drag.id === e.pointerId && !drag.on) { tap(cast(e)); wake(); } drag = null; });
  cv.addEventListener("pointercancel", () => { drag = null; }); cv.addEventListener("pointerleave", () => { move(null); wake(); });
  cv.addEventListener("webglcontextlost", () => { R.setAnimationLoop(null); cv.remove(); lost(); });
  R.setAnimationLoop(now => {
    const dt = Math.min(.05, (now - last) / 1000); last = now; if (dt <= 0) return;
    const m = Math.abs(goal.yaw - cur.yaw) + Math.abs(goal.el - cur.el);
    if (m > 1e-4) { const k = CALM ? 1 : damp(dt, 9); cur.yaw += (goal.yaw - cur.yaw) * k; cur.el += (goal.el - cur.el) * k; aim(); wake(); }
    if (dirty > 0) { if (step(dt)) wake(); R.render(scene, camera); dirty--; }
  });
  return { scene, camera, sun, wake, R, toggle() { flat = !flat; Object.assign(goal, flat ? front : near); wake(); return flat; } };
}
const label = (text, { fg = "#fff", bg = null, size = 60 } = {}) => {
  const c = document.createElement("canvas"); c.width = c.height = 128; const x = c.getContext("2d");
  if (bg) { x.fillStyle = bg; x.beginPath(); x.arc(64, 64, 60, 0, 7); x.fill(); }
  x.fillStyle = fg; x.font = `700 ${size}px "Yu Gothic UI","Hiragino Sans",system-ui,sans-serif`; x.textAlign = "center"; x.textBaseline = "middle"; x.fillText(text, 64, 68);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t;
};
const free = o => { o.removeFromParent(); o.material.map?.dispose(); o.material.dispose(); };

const W = 7, HT = 6, RAD = .43, HOLE = .385, TOP = HT, X = c => c - 3, Y = r => r + .5, G = 26;

export function create(frame, { pick, lost }) {
  let info = null, hover = -1; const discs = new Map(), going = [], notes = [];
  const pts = []; for (const x of [-3.95, 3.95]) for (const [y, z] of [[-.75, 1.1], [-.75, -1.1], [TOP + .95, 0]]) pts.push(V3(x, y, z));
  const at = ray => { const h = ray && ray.intersectPlane(new THREE.Plane(V3(0, 0, 1), -.2), V3(0, 0, 0)); if (!h || h.y < -.7 || h.y > TOP + 1.3) return -1; const c = Math.floor(h.x + 3.5); return c >= 0 && c < W ? c : -1; };
  const S = stage(frame, { near: { yaw: -.24, el: .2 }, front: { yaw: 0, el: .03 }, limit: { yaw: .75, lo: .02, hi: .7 }, points: pts, center: V3(0, 2.9, 0), lost, tap: r => { const c = at(r); if (c >= 0) pick(c); }, move: r => { hover = at(r); }, step });
  const { scene, sun } = S; sun.position.set(-5, 12, 9); sun.target.position.set(0, 2.5, 0); scene.add(sun.target);
  const mesh = (g, m, x = 0, y = 0, z = 0) => { const o = new THREE.Mesh(g, m); o.position.set(x, y, z); o.castShadow = o.receiveShadow = true; scene.add(o); return o; };

  // 盤: 穴のあいた板を前後に2枚、間を石が落ちる
  const blue = new THREE.MeshPhysicalMaterial({ color: 0x1f56c4, roughness: .34, clearcoat: .4, clearcoatRoughness: .3 });
  const plate = (() => { const s = new THREE.Shape(), a = 3.62, b = -.12, t = TOP + .12, r = .2; s.moveTo(-a + r, b); s.lineTo(a - r, b); s.quadraticCurveTo(a, b, a, b + r); s.lineTo(a, t - r); s.quadraticCurveTo(a, t, a - r, t); s.lineTo(-a + r, t); s.quadraticCurveTo(-a, t, -a, t - r); s.lineTo(-a, b + r); s.quadraticCurveTo(-a, b, -a + r, b); for (let c = 0; c < W; c++) for (let q = 0; q < HT; q++) { const h = new THREE.Path(); h.absarc(X(c), Y(q), HOLE + .02, 0, PI * 2, true); s.holes.push(h); } return new THREE.ExtrudeGeometry(s, { depth: .07, bevelEnabled: true, bevelThickness: .025, bevelSize: .02, bevelSegments: 3, curveSegments: LITE ? 20 : 32 }); })();
  mesh(plate, blue, 0, 0, .125); mesh(plate, blue, 0, 0, -.195);
  for (const x of [-3.72, 3.72]) { mesh(new RoundedBoxGeometry(.24, TOP + .95, .52, 4, .08), blue, x, TOP / 2 - .2, 0); mesh(new RoundedBoxGeometry(.34, .24, 2.1, 4, .1), blue, x, -.6, 0); }
  mesh(new RoundedBoxGeometry(7.3, .36, .46, 4, .07), blue, 0, -.26, 0);
  const ground = mesh(new THREE.PlaneGeometry(40, 40).rotateX(-PI / 2), new THREE.ShadowMaterial({ opacity: .22 }), 0, -.72); ground.castShadow = false;
  const flat = (tex, size, x, y, z) => { const o = mesh(new THREE.PlaneGeometry(size, size), new THREE.MeshBasicMaterial({ map: tex, transparent: true, toneMapped: false }), x, y, z); o.castShadow = o.receiveShadow = false; return o; };
  for (let c = 0; c < W; c++) flat(label(c + 1, { fg: "#dbe6ff", size: 84 }), .34, X(c), -.26, .236);

  // 石: ふちが盛り上がったコイン
  const coin = (() => { const h = .1, p = [[0, h * .62], [RAD * .62, h * .62], [RAD * .68, h], [RAD - .03, h], [RAD - .008, h - .012], [RAD, h - .035]]; const all = [...p, ...p.map(([a, b]) => [a, -b]).reverse()].reverse(); return new THREE.LatheGeometry(all.map(([a, b]) => new THREE.Vector2(a, b)), 48).rotateX(PI / 2); })();
  const COLOR = { first: 0xd9261f, second: 0xf5b800 }, mats = {}; for (const k in COLOR) { const m = o => new THREE.MeshPhysicalMaterial({ color: COLOR[k], roughness: .36, clearcoat: .35, clearcoatRoughness: .3, ...o }); mats[k] = { on: m(), dim: m({ color: new THREE.Color(COLOR[k]).multiplyScalar(.42) }), ghost: m({ transparent: true, opacity: .4, depthWrite: false }) }; }
  const ringG = new THREE.TorusGeometry(HOLE - .015, .035, 10, 48), ringM = new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: false }), rings = Array.from({ length: 7 }, () => { const o = mesh(ringG, ringM); o.castShadow = o.receiveShadow = false; o.visible = false; return o; });
  const last = mesh(new THREE.CircleGeometry(.07, 24), new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: false })); last.castShadow = last.receiveShadow = false; last.visible = false;
  const held = mesh(coin, mats.first.on), ghost = mesh(coin, mats.first.ghost); held.visible = ghost.visible = false; ghost.castShadow = false; let heldX = 0, t = 0;

  function step(dt) {
    let busy = false; t += dt; const st = info?.state;
    for (const d of discs.values()) if (d.fall) { d.v -= G * dt; d.o.position.y += d.v * dt; if (d.o.position.y <= d.y) { d.o.position.y = d.y; if (d.v < -1.7) d.v *= -.24; else { d.v = 0; d.fall = false; } } busy = true; }
    for (let i = going.length - 1; i >= 0; i--) { const d = going[i]; busy = true; if (d.up) { d.v += 40 * dt; d.o.position.y += d.v * dt; if (d.o.position.y > TOP + 1.2) d.k -= dt * 7; } else { d.wait -= dt; if (d.wait > 0) continue; d.v -= G * dt; d.o.position.y += d.v * dt; if (d.o.position.y < .25) d.k -= dt * 14; } if (d.k <= 0) { d.o.removeFromParent(); going.splice(i, 1); } else d.o.scale.setScalar(Math.min(1, d.k)); }
    const moving = [...discs.values()].some(d => d.fall), ok = !!info && info.canPlay && hover >= 0 && st.legal.includes(hover);
    S.R.domElement.style.cursor = ok ? "pointer" : "grab"; ghost.visible = ok && !notes.some(n => n.userData.c === hover); if (held.visible !== ok) { held.visible = ok; heldX = X(hover); }
    if (ok) { heldX += (X(hover) - heldX) * (CALM ? 1 : damp(dt, 18)); held.position.set(heldX, TOP + .62, 0); held.material = mats[info.human].on; ghost.material = mats[info.human].ghost; ghost.position.set(X(hover), Y(st.heights[hover]), 0); if (Math.abs(X(hover) - heldX) > .002) busy = true; }
    const win = st && st.winner && !moving ? st.line : []; rings.forEach((o, i) => { const l = win[i]; o.visible = !!l; if (l) { o.position.set(X(l[0]), Y(l[1]), .235); if (!CALM) { o.scale.setScalar(1 + .035 * Math.sin(t * 5)); busy = true; } } });
    const key = new Set(win.map(([c, r]) => c * HT + r)); for (const [k, d] of discs) d.o.material = mats[d.who][win.length && !key.has(k) ? "dim" : "on"];
    const lc = info ? info.last : -1; last.visible = lc >= 0 && !moving && !win.length; if (lc >= 0) last.position.set(X(lc), Y(st.heights[lc] - 1), .075);
    return busy;
  }
  return {
    S, discs, toggle: S.toggle,
    sync(n) {
      info = n; const { grid, moves } = n.state, all = !moves.length && discs.size > 2;
      for (let c = 0; c < W; c++) for (let r = 0; r < HT; r++) {
        const k = c * HT + r, who = grid[c][r] === 1 ? "first" : grid[c][r] === 2 ? "second" : null, d = discs.get(k);
        if (d && d.who !== who) { discs.delete(k); if (CALM) d.o.removeFromParent(); else going.push({ o: d.o, v: 0, k: 1, up: !all, wait: c * .03 }); } // 新しい対局では下から抜け、待ったでは上へ戻る
        if (who && !discs.has(k)) { const o = mesh(coin, mats[who].on, X(c), CALM ? Y(r) : TOP + .62 + (discs.size > 1 && moves.length - discs.size > 1 ? r * .9 : 0), 0); discs.set(k, { o, who, y: Y(r), v: 0, fall: !CALM }); }
      }
      S.wake();
    },
    hints(h) { notes.splice(0).forEach(free); for (const { move, text, best } of h) { if (!info) break; const o = flat(label(text, best ? { fg: "#241a02", bg: "#ffb52e", size: 56 } : { bg: "rgba(10,20,40,.72)", size: 56 }), .72, X(move), Y(info.state.heights[move]), .24); o.userData.c = move; notes.push(o); } S.wake(); },
  };
}
