// The simulator view and everything a person can do to the scene: camera, physics, robot, objects.
import { $, esc, getJSON, postJSON } from "./api.js";
import { loadTracks, tracksSvg } from "./overlay.js";

const PRESETS = { three: [-42.9, 23.7, 1], front: [0, 18, 0.95], top: [0, 86, 0.92], left: [90, 22, 0.95], right: [-90, 22, 0.95], behind: [180, 32, 0.8] };
const KEYS = { w: [1, 0, 0], s: [-1, 0, 0], a: [0, 1, 0], d: [0, -1, 0], r: [0, 0, 1], f: [0, 0, -1] };
const NUDGE_M = 0.03, LIFT_M = 0.10;
const rad = (degrees) => (degrees * Math.PI) / 180;

export function createScene(config) {
  const station = config.station;
  const home = { target: [0.42, 0, 0.82], dist: 1.69, yaw: -42.9, pitch: 23.7, ...station.view };
  const camera = structuredClone(home);
  let ended = false;
  function applyDisabled() {
    // while the policy drives nothing is manual; after an episode ends only a reset is
    document.querySelectorAll("[data-manual]").forEach((el) => {
      el.disabled = busy || (ended && el.id !== "sim-reset") || (el.id === "sim-step" && !station.can_hold);
    });
  }
  let busy = false, viewPending = false, streaming = false, arm = station.arms[0], stepM = 0.02, picked = null, bodies = [];
  let viewGeometry = null, geometryStale = true, shownTracks = [], shownSeq = null;

  // The selected step's tracks over the simulator view, projected with the view camera's current geometry.
  function drawTracks() {
    $("view-tracks")?.remove();
    $("view-tracks-tag")?.remove();
    const img = $("view-img");
    if (streaming || !viewGeometry || !shownTracks.length || !img.naturalWidth) return;
    $("viewport").insertAdjacentHTML("beforeend", tracksSvg(shownTracks, viewGeometry, img.naturalWidth, img.naturalHeight, "contain").replace("<svg ", '<svg id="view-tracks" ') +
      `<div class="tag" id="view-tracks-tag">tracks predicted at step ${shownSeq}; the scene is shown as it is now</div>`);
  }

  async function refreshGeometry() {
    if (!geometryStale) return;
    geometryStale = false;
    try { viewGeometry = await getJSON("/api/view_geometry"); } catch { viewGeometry = null; }
  }

  function flash(message) {
    $("sim-time").textContent = message;
    $("sim-time").classList.add("alert");
    setTimeout(() => $("sim-time").classList.remove("alert"), 3000);
  }

  async function act(url, body) {
    try { return await postJSON(url, body); } catch (error) { flash(error.message); return null; }
  }

  // --- view ---
  async function refreshView() {
    if (streaming || viewPending || document.hidden) return;
    viewPending = true;
    try {
      const response = await fetch(`/api/view.jpg?t=${Date.now()}`);
      if (!response.ok) throw new Error((await response.json()).error);
      const img = $("view-img"), old = img.src;
      img.src = URL.createObjectURL(await response.blob());
      $("view-msg").hidden = true;
      if (old.startsWith("blob:")) URL.revokeObjectURL(old);
      await img.decode().catch(() => {});
      await refreshGeometry();
      drawTracks();
    } catch (error) {
      $("view-msg").textContent = `Simulator not reachable: ${error.message}`;
      $("view-msg").hidden = false;
    } finally { viewPending = false; }
  }

  function eye() {
    const [cy, sy, cp, sp] = [Math.cos(rad(camera.yaw)), Math.sin(rad(camera.yaw)), Math.cos(rad(camera.pitch)), Math.sin(rad(camera.pitch))];
    return [camera.target[0] + camera.dist * cp * cy, camera.target[1] + camera.dist * cp * sy, camera.target[2] + camera.dist * sp];
  }

  let cameraTimer = null;
  function pushCamera() {
    if (cameraTimer) return;
    cameraTimer = setTimeout(async () => {
      cameraTimer = null;
      await act("/api/camera", { eye: eye(), target: camera.target });
      geometryStale = true;
      refreshView();
    }, 60);
  }

  function bindOrbit() {
    const img = $("view-img");
    let drag = null;
    img.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 2 }; img.setPointerCapture(e.pointerId); img.classList.add("dragging"); });
    img.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.x = e.clientX; drag.y = e.clientY;
      if (drag.pan) {
        const k = camera.dist * 0.0015, yaw = rad(camera.yaw);
        camera.target[0] += Math.sin(yaw) * dx * k;
        camera.target[1] -= Math.cos(yaw) * dx * k;
        camera.target[2] += dy * k;
      } else {
        camera.yaw -= dx * 0.35;
        camera.pitch = Math.max(-10, Math.min(88, camera.pitch + dy * 0.3));
      }
      pushCamera();
    });
    const end = () => { drag = null; img.classList.remove("dragging"); };
    img.addEventListener("pointerup", end);
    img.addEventListener("pointercancel", end);
    img.addEventListener("contextmenu", (e) => e.preventDefault());
    img.addEventListener("wheel", (e) => { e.preventDefault(); camera.dist = Math.max(0.35, Math.min(4, camera.dist * Math.exp(e.deltaY * 0.001))); pushCamera(); }, { passive: false });
    img.addEventListener("dblclick", () => { Object.assign(camera, structuredClone(home)); pushCamera(); });
    document.querySelectorAll("[data-preset]").forEach((b) => {
      b.onclick = () => {
        const [yaw, pitch, scale] = PRESETS[b.dataset.preset];
        Object.assign(camera, { yaw, pitch, dist: home.dist * scale, target: [...home.target] });
        pushCamera();
      };
    });
  }

  function bindStream() {
    if (!config.stream_url) return;
    const toggle = $("stream-toggle");
    toggle.hidden = false;
    toggle.onclick = () => {
      streaming = !streaming;
      drawTracks();
      $("viewport").querySelector("iframe")?.remove();
      $("view-img").hidden = streaming;
      toggle.textContent = streaming ? "Simulator view" : "Interactive stream";
      if (!streaming) { refreshView(); return; }
      const frame = document.createElement("iframe");
      frame.title = "interactive stream";
      frame.allow = "autoplay; fullscreen";
      frame.src = config.stream_url.replace("{host}", location.hostname);
      $("viewport").appendChild(frame);
    };
  }

  // --- simulation ---
  function bindSimulation() {
    $("sim-free").closest("label").hidden = station.can_free_run === false;
    $("sim-reset").onclick = async () => { if (await act("/api/sim/reset")) { $("sim-free").checked = false; refreshAll(); } };
    $("sim-step").onclick = async () => { if (await act("/api/sim/step", { seconds: 0.5 })) refreshAll(); };
    $("sim-free").onchange = async (e) => { if (!(await act("/api/sim/free_run", { on: e.target.checked }))) e.target.checked = false; };
  }

  // --- robot ---
  function showRobot(state) {
    ended = state.ended;
    applyDisabled();
    $("readout").textContent = Object.entries(state.arms).map(([name, a]) =>
      `${name.padEnd(6)} x ${(a.pos[0] * 100).toFixed(1).padStart(6)}  y ${(a.pos[1] * 100).toFixed(1).padStart(6)}  ` +
      `z ${(a.pos[2] * 100).toFixed(1).padStart(6)} cm  grip ${a.gripper.toFixed(2)}`).join("\n");
    $("sim-time").textContent = state.ended
      ? `episode over${state.success ? ", task solved" : ""}: reset the scene to take control`
      : `sim time ${state.sim_time.toFixed(2)} s · ${state.free_run ? "running" : "paused"}`;
    $("sim-time").classList.toggle("alert", state.ended);
  }

  async function refreshRobot() {
    if (document.hidden) return;
    try { showRobot(await getJSON("/api/robot")); } catch { /* the station is restarting */ }
  }

  function renderArms() {
    $("arm-seg").innerHTML = station.arms.map((n) => `<button data-arm="${esc(n)}" class="${n === arm ? "on" : ""}">${esc(n)}</button>`).join("");
    $("arm-seg").querySelectorAll("button").forEach((b) => { b.onclick = () => { arm = b.dataset.arm; renderArms(); }; });
  }

  let jogging = false;
  async function jog(direction, grip = null) {
    if (jogging || busy) return;
    jogging = true;
    try {
      const state = await act("/api/jog", { arm, delta: direction ? direction.map((v) => v * stepM) : [0, 0, 0], grip });
      if (state) showRobot(state);
      refreshView();
    } finally { jogging = false; }
  }

  function bindDriving() {
    if (!station.can_jog || !station.arms.length) return;
    $("drive-card").hidden = false;
    renderArms();
    $("step-seg").querySelectorAll("button").forEach((b) => {
      b.onclick = () => {
        stepM = +b.dataset.step;
        $("step-seg").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
      };
    });
    document.querySelectorAll("[data-jog]").forEach((b) => { b.onclick = () => jog(b.dataset.jog.split(",").map(Number)); });
    document.querySelectorAll("[data-grip]").forEach((b) => { b.onclick = () => jog(null, +b.dataset.grip); });
    document.addEventListener("keydown", (e) => {
      if (["TEXTAREA", "INPUT"].includes(document.activeElement?.tagName)) return;
      const key = e.key.toLowerCase();
      if (KEYS[key]) { e.preventDefault(); jog(KEYS[key]); }
      else if (key === "o") jog(null, 1);
      else if (key === "c") jog(null, 0);
      else if (e.key === "Tab") {
        e.preventDefault();
        arm = station.arms[(station.arms.indexOf(arm) + 1) % station.arms.length];
        renderArms();
      }
    });
  }

  // --- objects ---
  async function refreshBodies() {
    try { bodies = await getJSON("/api/bodies"); } catch { return; }
    $("objects-card").hidden = !bodies.length;
    picked = picked ?? bodies[0]?.name;
    $("objs").innerHTML = bodies.map((b) => `<div class="o ${b.name === picked ? "sel" : ""}" data-name="${esc(b.name)}">` +
      `<span>${esc(b.name)}</span><span>${b.pos.map((v) => (v * 100).toFixed(0)).join(", ")} cm</span></div>`).join("");
    $("objs").querySelectorAll(".o").forEach((el) => { el.onclick = () => { picked = el.dataset.name; refreshBodies(); }; });
  }

  async function nudge([dx, dy, dz]) {
    const body = bodies.find((b) => b.name === picked);
    if (!body) return;
    const pos = [body.pos[0] + dx * NUDGE_M, body.pos[1] + dy * NUDGE_M, body.pos[2] + dz * LIFT_M];
    if (await act("/api/body", { name: body.name, pos })) {
      await act("/api/sim/step", { seconds: dz > 0 ? 1.0 : 0.2 });
      refreshAll();
    }
  }

  function bindObjects() {
    document.querySelectorAll("[data-nudge]").forEach((b) => { b.onclick = () => nudge(b.dataset.nudge.split(",").map(Number)); });
    $("shuffle").onclick = async () => { if (await act("/api/shuffle")) refreshAll(); };
  }

  function refreshAll() {
    refreshView();
    refreshRobot();
    refreshBodies();
  }

  bindOrbit();
  bindStream();
  bindSimulation();
  bindDriving();
  bindObjects();
  refreshAll();
  setInterval(refreshView, 500);
  setInterval(refreshRobot, 1500);

  return {
    async showTracks(step) {
      shownTracks = step.tracks_url ? (await loadTracks(step.tracks_url)).groups : [];
      shownSeq = step.seq;
      drawTracks();
    },
    setBusy(value) {
      busy = value;
      applyDisabled();
    },
  };
}
