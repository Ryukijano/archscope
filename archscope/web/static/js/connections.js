// The Connections panel: where the station, the policy and the stream are, and which key each link uses.
// Keys typed here go to the app once and are saved on the machine running it; the page never reads a key back.
import { $, esc, getJSON, postJSON } from "./api.js";

const ROLES = {
  station: { title: "Station", placeholder: "tcp://HOST:8796", note: "the simulator or robot, served by archscope.isaac.server or your own station" },
  policy: { title: "Policy", placeholder: "tcp://HOST:8797", note: "the model, served by archscope policy" },
  stream: { title: "Stream", placeholder: "http://{host}:8211/", note: "the simulator's interactive stream page; {host} is the name you used to open this page. It has no key: the stream has no authentication of its own" },
};
const KEY_SOURCES = [
  ["default", "default key of the machine running the app", ""],
  ["entered", "paste a key", "asc_…"],
  ["env", "environment variable", "NAME"],
  ["file", "key file", "/path/to/key"],
  ["saved", "saved key", "name"],
];
const APP_KEY = "archscope-app-key";

function keyFields(role, current) {
  if (role === "stream") return "";
  const [source, value] = current && current !== "default" ? [current.split(":")[0], current.slice(current.indexOf(":") + 1)] : ["default", ""];
  const options = KEY_SOURCES.map(([v, label]) => `<option value="${v}"${v === source ? " selected" : ""}>${label}</option>`).join("");
  return `<label>key <select data-f="source">${options}</select></label>
    <input data-f="value" autocomplete="off" spellcheck="false" value="${esc(value)}">`;
}

function row(link) {
  const spec = ROLES[link.role];
  const fixed = link.state === "in process";
  return `<div class="link" data-role="${link.role}">
    <h3>${spec.title} <span class="state s-${link.state.replace(/ /g, "-")}">${esc(link.state)}</span>
      ${link.fingerprint ? `<span class="hint" title="key fingerprint: equal keys have equal fingerprints">key ${esc(link.fingerprint)}</span>` : ""}</h3>
    <div class="hint">${esc(link.detail || spec.note)}</div>
    ${fixed ? `<div class="mono">${esc(link.address)}</div>` : `
    <div class="fields">
      <input data-f="address" placeholder="${spec.placeholder}" value="${esc(link.address)}" spellcheck="false">
      ${keyFields(link.role, link.key)}
      <div class="row"><button class="ghost small" data-act="test">Test</button><button class="small" data-act="connect">Connect</button></div>
    </div>
    <div class="result hint"></div>`}
  </div>`;
}

function body(el) {
  const role = el.dataset.role;
  const out = { role, address: el.querySelector('[data-f="address"]').value.trim() };
  const source = el.querySelector('[data-f="source"]');
  if (!source) return out;
  const value = el.querySelector('[data-f="value"]').value.trim();
  if (source.value === "entered") out.entered_key = value;
  else out.key = source.value === "default" ? "default" : `${source.value}:${value}`;
  return out;
}

function syncValueField(el) {
  const source = el.querySelector('[data-f="source"]');
  if (!source) return;
  const value = el.querySelector('[data-f="value"]');
  const [, , placeholder] = KEY_SOURCES.find(([v]) => v === source.value);
  value.hidden = source.value === "default";
  value.placeholder = placeholder;
  value.type = source.value === "entered" ? "password" : "text";
  if (source.value === "entered") value.value = "";
}

export async function createConnections() {
  let links;
  try { links = await getJSON("/api/connectors"); } catch { return { available: false, open() {} }; }
  const panel = $("connections");
  const button = $("connections-toggle");
  button.hidden = false;
  const summary = () => {
    const bad = links.filter((l) => !["connected", "set", "in process", "not set"].includes(l.state));
    button.textContent = bad.length ? `Connections: ${bad.length} failing` : "Connections";
    button.classList.toggle("warn", bad.length > 0);
  };

  async function send(url, payload) {
    const headers = sessionStorage.getItem(APP_KEY) ? { "X-Archscope-Key": sessionStorage.getItem(APP_KEY) } : {};
    try { return await postJSON(url, payload, headers); } catch (error) {
      if (error.status !== 403) throw error;
      $("unlock").hidden = false;
      throw new Error("This page is open from another machine. Enter the app's key above (run `archscope key app` where the app runs).");
    }
  }

  function render() {
    $("links").innerHTML = links.map(row).join("");
    for (const el of $("links").querySelectorAll(".link")) {
      const source = el.querySelector('[data-f="source"]');
      if (source) { source.onchange = () => syncValueField(el); syncValueField(el); }
      for (const act of el.querySelectorAll("[data-act]")) {
        act.onclick = async () => {
          const result = el.querySelector(".result");
          result.textContent = act.dataset.act === "test" ? "testing…" : "connecting…";
          try {
            if (act.dataset.act === "test") {
              const r = await send("/api/connectors/test", body(el));
              result.textContent = `${r.state}${r.fingerprint ? ` (key ${r.fingerprint})` : ""}: ${r.detail}`;
            } else {
              await send("/api/connectors", body(el));
              location.reload();
            }
          } catch (error) { result.textContent = error.message; }
        };
      }
    }
    summary();
  }

  $("unlock-key").onchange = () => { sessionStorage.setItem(APP_KEY, $("unlock-key").value.trim()); $("unlock-key").value = ""; $("unlock").hidden = true; };
  button.onclick = () => { panel.hidden = !panel.hidden; };
  $("connections-close").onclick = () => { panel.hidden = true; };
  render();
  return { available: true, open() { panel.hidden = false; } };
}
