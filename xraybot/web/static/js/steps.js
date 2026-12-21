// The step list, the selected step's detail, and the camera frames the policy saw.
import { $, ARM_COLORS, esc, formatMs } from "./api.js";
import { loadTracks, tracksLegend, tracksSvg } from "./overlay.js";

const PLOT = { width: 340, height: 170, pad: 22 };

function pathPlot(chunk, paths) {
  // top-down view of each declared path (e.g. a gripper), relative to where it was when the chunk was chosen
  const { width: W, height: H, pad } = PLOT;
  const points = paths.flatMap((p) => chunk.map((row) => [row[p.x], row[p.y]]));
  const span = Math.max(0.02, ...points.map(([x, y]) => Math.max(Math.abs(x), Math.abs(y))));
  const sx = (y) => W / 2 - (y / span) * (W / 2 - pad);
  const sy = (x) => H / 2 - (x / span) * (H / 2 - pad);
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%"><line x1="${W / 2}" y1="8" x2="${W / 2}" y2="${H - 8}" stroke="#d9d2c2"/>` +
    `<line x1="8" y1="${H / 2}" x2="${W - 8}" y2="${H / 2}" stroke="#d9d2c2"/><text x="${W / 2 + 4}" y="14">+x forward</text>` +
    `<text x="10" y="${H / 2 - 4}">+y</text><text x="${W - 70}" y="${H - 6}">±${(span * 100).toFixed(1)} cm</text>`;
  paths.forEach((p, k) => {
    const color = ARM_COLORS[k % ARM_COLORS.length];
    const line = [[0, 0], ...chunk.map((row) => [row[p.x], row[p.y]])].map(([x, y]) => `${sx(y).toFixed(1)},${sy(x).toFixed(1)}`);
    svg += `<polyline points="${line.join(" ")}" fill="none" stroke="${color}" stroke-width="2"/>`;
    chunk.forEach((row, i) => { svg += `<circle cx="${sx(row[p.y])}" cy="${sy(row[p.x])}" r="${2.5 + i * 0.6}" fill="${color}"/>`; });
  });
  return `${svg}</svg>`;
}

const columnColor = (d, n) => `hsl(${Math.round((d * 360) / n)} 45% 42%)`;

function columnLegend(chunk, names) {
  // each action column's name, colour, and its value at the first step
  return `<div class="cols">${chunk[0].map((v, d) => `<span title="${esc(names[d] || `column ${d}`)}"><i style="background:${columnColor(d, chunk[0].length)}"></i>` +
    `<b>${esc(names[d] || `[${d}]`)}</b><em>${v.toFixed(3)}</em></span>`).join("")}</div>`;
}

function dimensionPlot(chunk, names) {
  // every action column over the chunk's steps
  const { width: W, height: H, pad } = PLOT;
  const values = chunk.flat();
  const low = Math.min(...values), high = Math.max(...values), range = Math.max(high - low, 1e-6);
  const x = (i) => pad + (i / Math.max(chunk.length - 1, 1)) * (W - 2 * pad);
  const y = (v) => H - pad - ((v - low) / range) * (H - 2 * pad);
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%"><text x="4" y="12">${high.toFixed(3)}</text>` +
    `<text x="4" y="${H - 4}">${low.toFixed(3)}</text><text x="${W - 60}" y="${H - 4}">step →</text>`;
  chunk[0].forEach((_, d) => {
    const line = chunk.map((row, i) => `${x(i).toFixed(1)},${y(row[d]).toFixed(1)}`).join(" ");
    svg += `<polyline points="${line}" fill="none" stroke="${columnColor(d, chunk[0].length)}" stroke-width="1.5"><title>${esc(names[d] || `column ${d}`)}</title></polyline>`;
  });
  return `${svg}</svg>`;
}

function summary(step) {
  const end = step.success ? " · task solved" : step.ended ? " · episode over" : "";
  if (step.kind !== "action") return step.text.trim() + end;
  return (step.tokens.length ? step.tokens.join(" ") : `${step.chunk.length} actions`) + end;
}

export function createSteps(config, onSelect, onClear) {
  const policy = config.policy;
  const actionNames = config.station.actions || [];
  const labels = Object.fromEntries(config.station.cameras.map((c) => [c.key, c.label || c.key]));
  const sizes = Object.fromEntries(config.station.cameras.map((c) => [c.key, [c.width, c.height]]));
  let steps = [], selected = null, follow = true, showDepth = false, shown = false;
  $("depth-toggle").onclick = () => {
    showDepth = !showDepth;
    $("depth-toggle").textContent = showDepth ? "colour" : "depth";
    const step = steps.find((s) => s.seq === selected);
    if (step) renderCameras(step);
  };

  function renderList() {
    $("steps").innerHTML = steps.map((s) =>
      `<li data-seq="${s.seq}" class="${s.seq === selected ? "sel" : ""}"><span class="seq">${s.seq}</span>` +
      `<span class="badge ${s.success ? "success" : s.kind}">${s.success ? "solved" : s.kind}</span><span class="snip">${esc(summary(s))}</span></li>`).join("");
    $("steps").querySelectorAll("li").forEach((li) => { li.onclick = () => { follow = false; select(+li.dataset.seq); }; });
  }

  function renderCameras(step) {
    $("seen-step").textContent = `step ${step.seq}`;
    const depthFrames = step.depth_frames || {};
    $("depth-toggle").hidden = !Object.keys(depthFrames).length;
    $("cams").style.setProperty("--ncam", Math.min(policy.cameras.length, 3));
    $("cams").innerHTML = policy.cameras.map(({ key }) => {
      const boxes = step.boxes.filter((b) => (b.camera || policy.cameras[0].key) === key).map((b) => {
        const [x0, y0, x1, y1] = b.box.map((v) => v * 100);
        return `<div class="box" style="left:${x0}%;top:${y0}%;width:${x1 - x0}%;height:${y1 - y0}%"><span>${esc(b.label)}</span></div>`;
      }).join("");
      const src = showDepth && depthFrames[key] ? depthFrames[key] : step.frames[key];
      const what = showDepth && depthFrames[key] ? "depth" : "camera";
      return `<div class="cam"><div style="position:relative" data-cam="${esc(key)}"><img src="${src}" alt="${esc(labels[key])} ${what}, step ${step.seq}">${boxes}</div>` +
        `<div class="label">${esc(labels[key])}${labels[key] === key ? "" : ` · ${esc(key)}`}${what === "depth" ? " · depth: near is light" : ""}</div></div>`;
    }).join("");
    if (!step.tracks_url) return;
    loadTracks(step.tracks_url).then(({ groups }) => {
      if (selected !== step.seq) return;
      for (const el of $("cams").querySelectorAll("[data-cam]")) {
        const key = el.dataset.cam, geometry = step.geometry?.[key];
        if (geometry && sizes[key]) el.insertAdjacentHTML("beforeend", tracksSvg(groups, geometry, ...sizes[key]));
      }
    });
  }

  function renderDetail(step) {
    const hint = policy.turns[step.kind] || "";
    const legend = policy.paths.map((p, k) => `<span><i style="background:${ARM_COLORS[k % ARM_COLORS.length]}"></i>${esc(p.name)}</span>`).join("");
    const plot = step.kind !== "action" ? "" : policy.paths.length
      ? `<div class="legend">${legend}</div>${pathPlot(step.chunk, policy.paths)}`
      : `<h3 class="sub-h">Actions <span class="hint">each column over the ${step.chunk.length} steps; values at the first step</span></h3>` +
        `${dimensionPlot(step.chunk, actionNames)}${columnLegend(step.chunk, actionNames)}`;
    const outcome = step.success ? `<span class="outcome ok">task solved</span>` : step.ended ? `<span class="outcome end">episode over</span>` : "";
    const rows = [
      ...Object.entries(step.moved).map(([arm, d]) => [`moved ${arm}`, `${d.map((v) => (v * 100).toFixed(1)).join(", ")} cm`]),
      ...Object.entries(step.timings).map(([k, v]) => [k.replace(/_ms$/, ""), formatMs(v)]),
      ...Object.entries(step.inputs).map(([k, v]) => [k.replace(/_/g, " "), v]),
    ];
    $("detail").innerHTML = `<h2>Step ${step.seq} · <span class="badge ${step.kind}">${step.kind}</span>${outcome}</h2>` +
      (hint ? `<div class="hint">${esc(hint)}</div>` : "") +
      (step.tokens.length ? `<h3 class="sub-h">Action tokens</h3><div class="tokens">${step.tokens.map((t) => `<span>${esc(t)}</span>`).join("")}</div>` : "") +
      (step.text ? `<div class="reason">${esc(step.text)}</div>` : "") + plot +
      (step.tracks?.length ? `<h3 class="sub-h">Tracks <span class="hint">drawn on the camera frames and the scene</span></h3><div class="legend">${tracksLegend(step.tracks)}</div>` : "") +
      `<dl class="kv">${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>`;
  }

  function select(seq) {
    const step = steps.find((s) => s.seq === seq);
    if (!step) return;
    selected = seq;
    shown = true;
    renderList();
    renderCameras(step);
    renderDetail(step);
    onSelect(step);
  }

  // A new episode starts with no steps: drop the previous episode's frames, detail, tracks and activations.
  function clear(busy) {
    shown = false;
    $("seen-step").textContent = "";
    $("depth-toggle").hidden = true;
    $("cams").innerHTML = "";
    $("detail").innerHTML = `<h2>Step</h2><p class="empty">${busy ? "The first step appears when the policy finishes its turn." : "Run a task, then select a step."}</p>`;
    onClear();
  }

  return {
    update(latest, busy) {
      steps = latest;
      if (!steps.length) {
        selected = null;
        if (shown) clear(busy);
      }
      renderList();
      const last = steps[steps.length - 1];
      if (last && (follow || selected === null) && last.seq !== selected) select(last.seq);
    },
    restart() { follow = true; selected = null; },
  };
}
