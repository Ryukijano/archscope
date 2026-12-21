// 3D tracks drawn over camera images. A camera's geometry is {K, world_from_camera} with OpenCV axes
// (+X right, +Y down, +Z forward); points are metres in the station's world frame.
import { esc } from "./api.js";

const COLORS = ["#e0a526", "#2fa39a", "#c2417a", "#6a4c93", "#3d7a46", "#b4532a"];

export const trackColor = (index) => COLORS[index % COLORS.length];

export function project(geometry, point) {
  const T = geometry.world_from_camera, K = geometry.K;
  const d = [point[0] - T[0][3], point[1] - T[1][3], point[2] - T[2][3]];
  const c = [0, 1, 2].map((j) => T[0][j] * d[0] + T[1][j] * d[1] + T[2][j] * d[2]);
  if (c[2] <= 1e-6) return null; // behind the camera
  return [(K[0][0] * c[0] + K[0][1] * c[1]) / c[2] + K[0][2], (K[1][1] * c[1]) / c[2] + K[1][2]];
}

// An SVG the size of the image (width × height pixels) with every group's tracks: a line through each track's
// steps, a ring where it starts and a dot where it ends. A one-step track is a single dot.
export function tracksSvg(groups, geometry, width, height, fit = "none") {
  let body = "";
  groups.forEach((group, g) => {
    const color = trackColor(g);
    for (const track of group.points) {
      const pts = track.map((p) => project(geometry, p)).filter(Boolean);
      if (!pts.length) continue;
      const [sx, sy] = pts[0];
      if (pts.length === 1) { body += `<circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="1.6" fill="${color}"/>`; continue; }
      const [ex, ey] = pts[pts.length - 1];
      body += `<polyline points="${pts.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ")}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round"/>` +
        `<circle cx="${sx.toFixed(1)}" cy="${sy.toFixed(1)}" r="3.5" fill="none" stroke="${color}" stroke-width="1.5"/>` +
        `<circle cx="${ex.toFixed(1)}" cy="${ey.toFixed(1)}" r="2.5" fill="${color}"/>`;
    }
  });
  return `<svg class="tracks" viewBox="0 0 ${width} ${height}" preserveAspectRatio="${fit === "contain" ? "xMidYMid meet" : "none"}">${body}</svg>`;
}

export function tracksLegend(groups) {
  return groups.map((group, g) => `<span><i style="background:${trackColor(g)}"></i>${esc(group.label)} (${group.count ?? group.points.length})</span>`).join("");
}

const cache = new Map();
export function loadTracks(url) {
  if (!cache.has(url)) cache.set(url, fetch(url).then((r) => (r.ok ? r.json() : { groups: [] })).catch(() => ({ groups: [] })));
  return cache.get(url);
}
