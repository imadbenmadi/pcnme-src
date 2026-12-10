// The engine's entry point. render.py opens engine/index.html, calls PCNME.load(config) for each video, then
// asks for frames with PCNME.frames(sceneId, times). The config is one video's settings, already merged by
// render.py from script.yaml and lang/<lang>.yaml (it is also written to out/<video>/config.json).
// A quick look by hand: index.html?video=youtube-en&scene=where&t=8 draws one frame from that config.

import * as D from "./draw.js";
import { SCENES } from "./scenes.js";

const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");
const state = { cfg: null, photo: null, data: {}, footage: new Map(), offsets: {} };

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`cannot load ${src}`));
    img.src = src;
  });
}

async function load(cfg) {
  state.cfg = cfg;
  state.footage.clear();
  canvas.width = cfg.video.width;
  canvas.height = cfg.video.height;
  const faces = ["400 20px Inter", "500 20px Inter", "600 20px Inter", "700 20px Inter",
    '700 20px "Inter Display"', '800 20px "Inter Display"',
    '400 20px "IBM Plex Sans Arabic"', '500 20px "IBM Plex Sans Arabic"', '600 20px "IBM Plex Sans Arabic"',
    '700 20px "IBM Plex Sans Arabic"'];
  await Promise.all(faces.map((f) => document.fonts.load(f, "aب")));
  state.photo = cfg.photo.file ? await loadImage(`../${cfg.photo.file}`) : null;
  state.data = {};
  if (cfg.assets.training_data) state.data.training = await (await fetch(`../${cfg.assets.training_data}`)).json();
  let acc = 0;
  for (const s of cfg.scenes) {
    state.offsets[s.id] = acc; // start of each scene in the whole video, for the continuous background
    acc += s.duration;
  }
  return true;
}

async function footageFrame(t, dur) {
  const f = state.cfg.assets.footage_frames;
  if (!f) return null;
  // a footage scene shorter than the recording shows its end, where the two methods differ most
  const skip = Math.max(0, f.count / f.fps - dur);
  const i = Math.min(f.count, Math.max(1, Math.floor((t + skip) * f.fps) + 1));
  if (!state.footage.has(i)) {
    state.footage.set(i, await loadImage(`../${f.dir}/f${String(i).padStart(5, "0")}.jpg`));
    for (const k of state.footage.keys()) if (k < i - 2) state.footage.delete(k);
  }
  return state.footage.get(i);
}

async function draw(id, t) {
  const cfg = state.cfg;
  const scene = cfg.scenes.find((s) => s.id === id);
  const impl = SCENES[id];
  if (!scene || !impl) throw new Error(`unknown scene ${id}`);
  const W = cfg.video.width, H = cfg.video.height;
  const env = {
    th: cfg.theme, cfg, scene, L: cfg.lang, txt: scene.text || {}, dur: scene.duration, photo: state.photo,
    W, H, P: H > W, rtl: cfg.lang.dir === "rtl", data: state.data, geo: cfg.assets.footage_geometry,
    gt: (state.offsets[id] || 0) + t, footage: id === "footage" ? await footageFrame(t, scene.duration) : null,
  };
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  D.background(ctx, env.th, W, H, env.gt);
  ctx.globalAlpha = D.window_(t, 0, scene.duration, 0.45); // every scene fades in and out of the background
  impl(ctx, t, env);
  ctx.restore();
  if (scene.captions && cfg.caption_style) D.caption(ctx, scene.captions, t, W, H, cfg.caption_style);
}

/** Render several frames; returns JPEG data as base64 strings (no data: prefix). */
async function frames(id, times, quality = 0.92) {
  const out = [];
  for (const t of times) {
    await draw(id, t);
    out.push(canvas.toDataURL("image/jpeg", quality).split(",")[1]);
  }
  return out;
}

window.PCNME = { load, draw, frames, scenes: Object.keys(SCENES) };

// Manual preview: index.html?video=youtube-en&scene=<id>&t=<seconds>
const q = new URLSearchParams(location.search);
if (q.get("scene")) {
  fetch(`../out/${q.get("video") || "youtube-en"}/config.json`).then((r) => r.json()).then(load)
    .then(() => draw(q.get("scene"), +q.get("t") || 0));
}
