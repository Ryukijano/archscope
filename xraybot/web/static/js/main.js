// Entry point: read what is connected, then build the views that apply and keep them in sync with the episode.
import { $, esc, formatCount, getJSON, postJSON } from "./api.js";
import { createArchitecture } from "./architecture.js";
import { createConnections } from "./connections.js";
import { createScene } from "./scene.js";
import { createSteps } from "./steps.js";

const ACTIVE = ["starting", "running", "stopping"];

async function loadConfig() {
  for (;;) {
    try { return await getJSON("/api/config"); } catch (error) {
      $("subtitle").textContent = `App server not reachable: ${error.message}`;
      await new Promise((resolve) => setTimeout(resolve, 3000));
    }
  }
}

function describe(config) {
  const { policy, station } = config;
  document.title = `${policy.name} · ${station.robot}`;
  $("title").textContent = policy.name;
  const cameras = policy.cameras.length;
  $("subtitle").textContent = config.problems.length
    ? `Cannot run: ${config.problems.join("; ")}`
    : `reads ${cameras} camera${cameras === 1 ? "" : "s"} and the robot's state, then moves the ${station.robot}.`;
  $("scene-title").textContent = station.simulator.split(/[,(]/)[0].trim();
  $("seen-title").textContent = `What ${policy.name} saw`;
  $("chunk-hint").textContent = `Each chunk is ${policy.chunk_steps} steps at ${Math.round(1 / station.control_dt)} Hz. ` +
    `The simulation pauses while ${policy.name} decides.`;
  $("prompt").value = station.suggested_prompt;
  const turns = Object.entries(policy.turns).map(([k, v]) => `<b>${esc(k)}</b>: ${esc(v)}`).join("; ");
  $("about").innerHTML = [
    `<b>${esc(policy.name)}</b>${policy.backbone ? ` · ${esc(policy.backbone)}` : ""}${policy.parameters ? ` · ${formatCount(policy.parameters)} parameters` : ""}`,
    esc(policy.runtime),
    `Action: ${esc(policy.action_meaning || policy.action_kind)} (${policy.action_dim} numbers × ${policy.chunk_steps} steps).`,
    turns ? `Turns: ${turns}.` : "",
    `<b>${esc(station.robot)}</b>${station.robot_summary ? `: ${esc(station.robot_summary)}` : ""}. State: ${esc(station.state_meaning)}.`,
    esc(station.simulator),
  ].filter(Boolean).join("<br>");
}

async function main() {
  const config = await loadConfig();
  const connections = await createConnections();
  const source = { graph: () => getJSON("/api/graph"), activations: (seq) => getJSON(`/api/activations?seq=${seq}`) };
  const architecture = config.has_graph ? await createArchitecture(source) : null;
  if (!config.station || !config.policy) {
    $("subtitle").textContent = connections.available
      ? `Connect a ${config.station ? "policy" : config.policy ? "station" : "station and a policy"} to run tasks.`
      : "the structure of the model, read from the module itself";
    connections.open();
    return;
  }
  $("robot-view").hidden = false;
  describe(config);
  const scene = createScene(config);
  const steps = createSteps(config, (step) => {
    if (step.has_activations && architecture) architecture.showStep(step.seq);
    scene.showTracks(step);
  }, () => {
    architecture?.clear();
    scene.showTracks({});
  });

  async function poll() {
    let episode;
    try { episode = await getJSON("/api/state"); } catch { $("status").textContent = "app server unreachable"; return; }
    const busy = ACTIVE.includes(episode.status);
    $("status").textContent = episode.status + (episode.error ? `: ${episode.error}` : "");
    $("status").className = episode.status;
    $("run").disabled = busy || config.problems.length > 0;
    $("stop").disabled = !busy;
    scene.setBusy(busy);
    steps.update(episode.steps, busy);
  }

  $("run").onclick = async () => {
    steps.restart();
    try {
      await postJSON("/api/run", { prompt: $("prompt").value, chunks: +$("chunks").value, reset: !$("keep-scene").checked });
    } catch (error) { $("status").textContent = error.message; }
    poll();
  };
  $("stop").onclick = () => postJSON("/api/stop").then(poll);
  poll();
  setInterval(poll, 1000);
}

main();
