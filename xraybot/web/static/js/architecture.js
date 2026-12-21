// The model's structure in execution order, with repeated stacks folded and per-step activation heat.
import { $, esc, formatCount } from "./api.js";

const KIND_COLORS = {
  attention: "#c99a2e", recurrent: "#2f6f9f", mlp: "#7a9a4a", norm: "#9a8f7a", embedding: "#8a5fa8", vision: "#3d8a6e",
  conv: "#3d8a6e", head: "#b4532a", position: "#b0a48a", linear: "#6d675b", activation: "#b0a48a", block: "#6d675b",
};
const UNCALLED = 1e9;
const kindColor = (kind) => KIND_COLORS[kind] || "#999";
const shape = (s) => (s ? `[${s.join("×")}]` : "–");

// source: { graph(): Promise<graph>, activations(seq): Promise<activations> }, over HTTP or from embedded data
export async function createArchitecture(source) {
  const graph = await source.graph();
  const nodes = graph.nodes;
  const groups = Object.fromEntries(graph.groups.map((g) => [g.container, g]));
  let activations = null, activationSeq = null, inspected = null;

  $("arch").hidden = false;
  $("arch-sub").textContent = [`${graph.name}`, `${formatCount(graph.params)} parameters`, `${graph.modules} modules`,
    ...graph.groups.map((g) => `${g.container.split(".").slice(-2).join(".")}: ${g.formula}`)].join(" · ");
  const used = new Set(Object.values(nodes).map((n) => n.kind));
  $("kinds").innerHTML = Object.keys(KIND_COLORS).filter((k) => used.has(k))
    .map((k) => `<span><i style="background:${kindColor(k)}"></i>${k}</span>`).join("");

  function memberKind(path, label) {
    // a repeated member takes the colour of the child that sets it apart (e.g. its attention type)
    const node = nodes[path];
    const child = node.children.map((c) => nodes[c]).find((c) => c.label === label);
    return (child || node).kind;
  }

  const firstCall = (stage) => (stage.group
    ? Math.min(...stage.group.members.map((m) => nodes[m].first_call ?? UNCALLED))
    : nodes[stage.path].first_call ?? UNCALLED);

  function stages() {
    // top-level pieces in execution order; descend only into containers that hold a repeated stack
    const holdsStack = {};
    const holds = (p) => (holdsStack[p] ??= p in groups || nodes[p].children.some(holds));
    const out = [];
    const walk = (p) => nodes[p].children.forEach((c) => {
      if (groups[c]) out.push({ path: c, group: groups[c] });
      else if (holds(c)) walk(c);
      else out.push({ path: c, group: null });
    });
    walk("");
    return out.filter((s) => firstCall(s) < UNCALLED).sort((a, b) => firstCall(a) - firstCall(b));
  }

  function heat(paths) {
    if (!activations) return {};
    // log scale: the residual stream grows with depth, so a linear scale would only ever show the last layers
    const values = paths.map((p) => Math.log1p(activations.rms[p] ?? 0));
    const max = Math.max(...values, 1e-9);
    return Object.fromEntries(paths.map((p, i) => [p, values[i] / max]));
  }

  function moduleStage(path) {
    const n = nodes[path], rms = activations?.rms[path];
    return `<div class="stage ${inspected === path ? "sel" : ""}" style="--kc:${kindColor(n.kind)}" data-path="${esc(path)}">` +
      `<div class="t">${esc(n.label)}</div><div class="m">${esc(n.name)} · ${formatCount(n.params)}</div>` +
      `<div class="m">→ ${shape(n.out)}${rms != null ? ` · rms ${rms.toFixed(2)}` : ""}</div></div>`;
  }

  function groupStage(group) {
    const h = heat(group.members);
    let cells = "", period = "";
    group.members.forEach((m, j) => {
      const kind = memberKind(m, group.member_labels[j]);
      const odd = group.breaks.includes(j) ? " odd" : "";
      period += `<div class="cell${odd} ${inspected === m ? "sel" : ""}" data-path="${esc(m)}" style="--kc:${kindColor(kind)};--heat:${(h[m] ?? 0).toFixed(3)}" ` +
        `title="${esc(m)} · ${esc(group.member_labels[j])}">${m.split(".").pop()}</div>`;
      if ((j + 1) % group.period === 0 || j === group.members.length - 1) { cells += `<div class="period">${period}</div>`; period = ""; }
    });
    const n = nodes[group.container];
    return `<div class="stage group ${inspected === group.container ? "sel" : ""}" style="--kc:${kindColor(memberKind(group.members[0], group.member_labels[0]))}" ` +
      `data-path="${esc(group.container)}"><div class="t">${esc(group.container)} <span class="m">${esc(group.formula)} · ${formatCount(n.params)}</span></div>` +
      `<div class="cells">${cells}</div></div>`;
  }

  function render() {
    $("spine").innerHTML = stages().map((s) => (s.group ? groupStage(s.group) : moduleStage(s.path))).join(`<span class="arrow">→</span>`);
    $("spine").querySelectorAll("[data-path]").forEach((el) => { el.onclick = (e) => { e.stopPropagation(); inspect(el.dataset.path); }; });
  }

  function inspect(path) {
    inspected = path;
    const n = nodes[path];
    const parts = path.split(".");
    const crumbs = parts.map((part, i) => `<a data-path="${esc(parts.slice(0, i + 1).join("."))}">${esc(part || graph.name)}</a>`).join(".");
    const children = n.children.map((c) => nodes[c]).sort((a, b) => (a.first_call ?? UNCALLED) - (b.first_call ?? UNCALLED));
    const h = heat(children.map((c) => c.path));
    const rms = activations?.rms[path], calls = activations?.calls[path];
    const childRows = children.map((c) => `<tr class="kid" data-path="${esc(c.path)}"><td><b>${esc(c.name)}</b> ${esc(c.label)}</td>` +
      `<td>${shape(c.out)}</td><td>${formatCount(c.params)}</td>` +
      `<td style="width:70px"><div class="bar" style="--kc:${kindColor(c.kind)};width:${((h[c.path] ?? 0) * 100).toFixed(0)}%"></div></td></tr>`).join("");
    $("inspector").innerHTML = `<div class="crumbs">${crumbs}</div>` +
      `<div class="title">${esc(n.label)} <span class="badge" style="background:${kindColor(n.kind)}">${n.kind}</span></div>` +
      `<dl class="kv"><dt>class</dt><dd>${esc(n.cls)}</dd><dt>parameters</dt><dd>${formatCount(n.params)} (${n.params.toLocaleString()})</dd>` +
      `<dt>input</dt><dd>${(n.in || []).map(shape).join(", ") || "–"}</dd><dt>output</dt><dd>${shape(n.out)}</dd>` +
      (rms != null ? `<dt>this step</dt><dd>peak rms ${rms.toFixed(3)} · ${calls} call${calls === 1 ? "" : "s"}</dd>` : "") + `</dl>` +
      (children.length ? `<table><tr><th>inside, in call order</th><th>output</th><th>params</th><th>response</th></tr>${childRows}</table>` : "") +
      (n.tensors.length ? `<table><tr><th>weights</th><th>shape</th><th>dtype</th></tr>` +
        n.tensors.map((t) => `<tr><td>${esc(t.name)}${t.tied_to ? ` <span class="m">tied to ${esc(t.tied_to)}</span>` : ""}</td>` +
          `<td>${shape(t.shape)}</td><td>${t.dtype}</td></tr>`).join("") + `</table>` : "");
    $("inspector").querySelectorAll("[data-path]").forEach((el) => { el.onclick = () => inspect(el.dataset.path); });
    render();
  }

  render();
  inspect("");  // start on the whole model rather than an empty panel
  return {
    async showStep(seq) {
      if (activationSeq === seq) return;
      try { activations = await source.activations(seq); } catch { return; }
      activationSeq = seq;
      $("heat-hint").textContent = `Colour: how strongly each module responded on step ${seq} (peak RMS of its output, log scale, relative to its neighbours).`;
      render();
      if (inspected) inspect(inspected);
    },
    clear() {
      activations = null;
      activationSeq = null;
      $("heat-hint").textContent = "Run a task to see how strongly each part of the network responds at each step.";
      render();
      if (inspected) inspect(inspected);
    },
  };
}
