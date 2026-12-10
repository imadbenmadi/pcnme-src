// Drawing helpers shared by every scene: timing curves, text (Latin and Arabic), and the recurring objects
// (road, car, fog tower, server, cloud, task packet, network). Every colour comes from the theme `th`
// (script.yaml → themes), so the light and dark looks share one drawing code. A frame depends only on
// (scene, t): renders are exact and repeatable.

// ---- timing ---------------------------------------------------------------------------------
export const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
export const lerp = (a, b, k) => a + (b - a) * k;
export const easeOut = (k) => 1 - Math.pow(1 - k, 3);
export const easeIn = (k) => k * k * k;
export const easeInOut = (k) => (k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2);
export const linear = (k) => k;
export const easeBack = (k) => {
  if (k <= 0) return 0; // exact ends: the formula leaves ~1e-16 at 0, which would count as "visible"
  if (k >= 1) return 1;
  const c1 = 1.70158, c3 = c1 + 1;
  return 1 + c3 * Math.pow(k - 1, 3) + c1 * Math.pow(k - 1, 2);
};

/** Progress of t through [a, b], eased, clamped to 0..1. */
export function prog(t, a, b, ease = easeInOut) {
  if (b <= a) return t >= b ? 1 : 0;
  return ease(clamp((t - a) / (b - a)));
}

/** Opacity for something that fades in at `a` and out at `b` (each fade `f` seconds). */
export function window_(t, a, b, f = 0.4) {
  return Math.min(prog(t, a, a + f, easeOut), 1 - prog(t, b - f, b, easeIn));
}

/** Deterministic random numbers (mulberry32). */
export function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let r = Math.imul(s ^ (s >>> 15), 1 | s);
    r = (r + Math.imul(r ^ (r >>> 7), 61 | r)) ^ r;
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

// ---- colour ---------------------------------------------------------------------------------
function parse(c) {
  if (c.startsWith("rgb")) return c.match(/[\d.]+/g).slice(0, 3).map(Number);
  const h = c.replace("#", "");
  const n = parseInt(h.length === 3 ? h.split("").map((x) => x + x).join("") : h, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function rgba(c, a = 1) {
  const [r, g, b] = parse(c);
  return `rgba(${r},${g},${b},${a})`;
}

export function mix(a, b, k) {
  const pa = parse(a), pb = parse(b);
  const c = pa.map((v, i) => Math.round(lerp(v, pb[i], clamp(k))));
  return `#${c.map((v) => v.toString(16).padStart(2, "0")).join("")}`;
}

// ---- primitives -----------------------------------------------------------------------------
export function roundRect(ctx, x, y, w, h, r) {
  const rr = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

export function glow(ctx, color, blur) {
  ctx.shadowColor = color;
  ctx.shadowBlur = blur;
}

/** A soft drop shadow for cards (theme token `shadow`). */
export function shade(ctx, th, k = 1) {
  ctx.shadowColor = th.shadow;
  ctx.shadowBlur = 28 * k;
  ctx.shadowOffsetY = 8 * k;
}

/** A card: filled rounded rectangle with outline and shadow. */
export function card(ctx, th, x, y, w, h, opts = {}) {
  const { r = 18, fill = th.bg, stroke = th.line, lw = 2, alpha = 1, shadow = true, dash = null } = opts;
  if (alpha <= 0) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  if (shadow) shade(ctx, th, typeof shadow === "number" ? shadow : 1);
  roundRect(ctx, x, y, w, h, r);
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.shadowColor = "transparent";
  if (stroke) {
    if (dash) ctx.setLineDash(dash);
    ctx.lineWidth = lw;
    ctx.strokeStyle = stroke;
    ctx.stroke();
  }
  ctx.restore();
}

// ---- text -----------------------------------------------------------------------------------
const ARABIC = /[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]/;
export const isArabic = (s) => ARABIC.test(s || "");

function font(size, weight, display, arabic) {
  if (arabic) return `${Math.min(weight, 700)} ${size}px "IBM Plex Sans Arabic", "Inter", sans-serif`;
  return `${weight} ${size}px ${display ? '"Inter Display", "Inter"' : '"Inter"'}, "IBM Plex Sans Arabic", sans-serif`;
}

/**
 * Draw one line of text. opts: size, weight, color, align (left/right/center: physical sides), baseline,
 * alpha, display (Inter Display face for big Latin titles), spacing (letter spacing; ignored for Arabic,
 * whose letters join), maxWidth (shrinks the text to fit).
 */
export function text(ctx, str, x, y, opts = {}) {
  const {
    size = 32, weight = 500, color = "#000", align = "left", baseline = "alphabetic",
    alpha = 1, display = false, spacing = 0, maxWidth,
  } = opts;
  if (alpha <= 0 || str == null || str === "") return 0;
  const ar = isArabic(str);
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.font = font(size, weight, display, ar);
  ctx.direction = ar ? "rtl" : "ltr";
  ctx.letterSpacing = ar ? "0px" : `${spacing}px`;
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.textBaseline = baseline;
  ctx.fillText(String(str), x, y, maxWidth);
  const w = Math.min(ctx.measureText(String(str)).width, maxWidth ?? Infinity);
  ctx.restore();
  return w;
}

export function measure(ctx, str, size, weight = 500, display = false) {
  ctx.save();
  ctx.font = font(size, weight, display, isArabic(str));
  ctx.direction = isArabic(str) ? "rtl" : "ltr";
  const w = ctx.measureText(String(str ?? "")).width;
  ctx.restore();
  return w;
}

/** Split text into lines no wider than maxW. */
export function wrap(ctx, str, maxW, size, weight = 500) {
  const words = String(str ?? "").split(/\s+/).filter(Boolean);
  const lines = [];
  let line = "";
  for (const w of words) {
    const next = line ? `${line} ${w}` : w;
    if (line && measure(ctx, next, size, weight) > maxW) {
      lines.push(line);
      line = w;
    } else line = next;
  }
  if (line) lines.push(line);
  return lines;
}

/** Wrapped text block; y is the first line's baseline; returns the block height. */
export function textBlock(ctx, str, x, y, maxW, opts = {}) {
  const { size = 32, weight = 500, lineHeight = 1.3 } = opts;
  const lines = wrap(ctx, str, maxW, size, weight);
  lines.forEach((l, i) => text(ctx, l, x, y + i * size * lineHeight, opts));
  return lines.length * size * lineHeight;
}

/** A rounded label: filled pill with text, centred on (x, y). Returns its width. */
export function pill(ctx, str, x, y, th, opts = {}) {
  const {
    size = 26, color = th.ink, fill = th.bg, stroke = th.line, alpha = 1, weight = 600, padX = 22,
    h = size * 1.9, shadow = true,
  } = opts;
  if (alpha <= 0 || !str) return 0;
  const w = measure(ctx, str, size, weight) + padX * 2;
  ctx.save();
  ctx.globalAlpha *= alpha;
  if (shadow) shade(ctx, th, 0.5);
  roundRect(ctx, x - w / 2, y - h / 2, w, h, h / 2);
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.shadowColor = "transparent";
  if (stroke) { ctx.lineWidth = 2; ctx.strokeStyle = stroke; ctx.stroke(); }
  ctx.restore();
  text(ctx, str, x, y + 1, { size, weight, color, align: "center", baseline: "middle", alpha });
  return w;
}

/**
 * A burnt-in caption of the voice (render.py --voice): the cue spoken at time t, in a white rounded box with
 * dark text, centred at style.y of the height, at most two lines (the text shrinks if it needs a third).
 * Arabic is drawn right to left by text().
 */
export function caption(ctx, cues, t, W, H, style) {
  const cue = cues.find((c) => t >= c.start && t < c.end);
  if (!cue) return;
  const fade = Math.min(1, (t - cue.start) / 0.12, (cue.end - t) / 0.12);
  const maxW = W - 2 * 90;
  let size = style.size;
  let lines = wrap(ctx, cue.text, maxW, size, 600);
  while (lines.length > 2 && size > style.size * 0.7) {
    size -= 2;
    lines = wrap(ctx, cue.text, maxW, size, 600);
  }
  const lh = size * 1.32, padX = size * 0.7, padY = size * 0.45;
  const w = Math.max(...lines.map((l) => measure(ctx, l, size, 600))) + padX * 2;
  const h = lines.length * lh + padY * 2;
  const cx = W / 2, cy = H * style.y;
  ctx.save();
  ctx.globalAlpha = fade;
  ctx.shadowColor = "rgba(15,23,42,0.28)";
  ctx.shadowBlur = 24;
  ctx.shadowOffsetY = 6;
  roundRect(ctx, cx - w / 2, cy - h / 2, w, h, Math.min(28, h / 2));
  ctx.fillStyle = "#ffffff";
  ctx.fill();
  ctx.restore();
  lines.forEach((l, i) => text(ctx, l, cx, cy - h / 2 + padY + lh * (i + 0.5), {
    size, weight: 600, color: "#0f172a", align: "center", baseline: "middle", alpha: fade,
  }));
}

// ---- background -----------------------------------------------------------------------------
export function background(ctx, th, W, H, gt) {
  ctx.fillStyle = th.bg;
  ctx.fillRect(0, 0, W, H);
  // faint drifting grid, continuous over the whole video (gt = time since the video started)
  const step = 80;
  const off = (gt * 6) % step;
  ctx.save();
  ctx.strokeStyle = th.grid;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = -step + off; x < W + step; x += step) { ctx.moveTo(x, 0); ctx.lineTo(x, H); }
  for (let y = -step + off * 0.5; y < H + step; y += step) { ctx.moveTo(0, y); ctx.lineTo(W, y); }
  ctx.stroke();
  // soft fade of the grid towards the edges
  const g = ctx.createRadialGradient(W / 2, H / 2, Math.min(W, H) * 0.3, W / 2, H / 2, Math.max(W, H) * 0.75);
  g.addColorStop(0, rgba(th.bg, 0));
  g.addColorStop(1, rgba(th.bg, 0.85));
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, W, H);
  ctx.restore();
}

// ---- recurring objects ----------------------------------------------------------------------

/** A road band between y0 and y1 from x0 to x1; dashes move left at `speed` px/s. */
export function road(ctx, th, y0, y1, t, speed = 0, x0 = 0, x1 = 99999, alpha = 1) {
  if (alpha <= 0) return;
  x1 = Math.min(x1, ctx.canvas.width);
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.fillStyle = th.track;
  ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
  ctx.fillStyle = th.line;
  ctx.fillRect(x0, y0, x1 - x0, 3);
  ctx.fillRect(x0, y1 - 3, x1 - x0, 3);
  const mid = (y0 + y1) / 2;
  const dash = 60, gap = 50, per = dash + gap;
  const off = ((t * speed) % per + per) % per;
  ctx.fillStyle = th.bg;
  for (let x = x0 - per - off; x < x1; x += per) {
    const a = Math.max(x, x0), b = Math.min(x + dash, x1);
    if (b > a) ctx.fillRect(a, mid - 3, b - a, 6);
  }
  ctx.restore();
}

/** A car seen from above, pointing right, centred on (x, y). */
export function car(ctx, th, x, y, s = 1, opts = {}) {
  const { body = "#f59e0b", alpha = 1, lights = true, angle = 0, ring = null } = opts;
  if (alpha <= 0) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.translate(x, y);
  ctx.rotate(angle);
  ctx.scale(s, s);
  if (ring) {
    ctx.save();
    glow(ctx, ring, 22);
    roundRect(ctx, -48, -27, 96, 54, 18);
    ctx.strokeStyle = ring;
    ctx.lineWidth = 4;
    ctx.stroke();
    ctx.restore();
  }
  if (lights) {
    const g = ctx.createLinearGradient(40, 0, 120, 0);
    g.addColorStop(0, "rgba(250,204,21,0.35)");
    g.addColorStop(1, "rgba(250,204,21,0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.moveTo(38, -14); ctx.lineTo(120, -30); ctx.lineTo(120, 30); ctx.lineTo(38, 14);
    ctx.closePath();
    ctx.fill();
  }
  ctx.fillStyle = "rgba(15,23,42,0.18)";
  roundRect(ctx, -38, -16, 82, 42, 12);
  ctx.fill();
  ctx.fillStyle = body;
  roundRect(ctx, -40, -20, 80, 40, 12);
  ctx.fill();
  ctx.fillStyle = "#1e293b";
  roundRect(ctx, -14, -15, 34, 30, 7); // cabin glass
  ctx.fill();
  ctx.fillStyle = mix(body, "#ffffff", 0.45);
  roundRect(ctx, -10, -12, 9, 24, 3); // roof shine
  ctx.fill();
  ctx.fillStyle = "#fff7d6";
  ctx.fillRect(34, -15, 5, 8);
  ctx.fillRect(34, 7, 5, 8);
  ctx.fillStyle = "#ef4444";
  ctx.fillRect(-40, -15, 4, 7);
  ctx.fillRect(-40, 8, 4, 7);
  ctx.restore();
}

/** A roadside unit: pole + antenna + radio waves. Base of the pole at (x, y). */
export function tower(ctx, th, x, y, s = 1, t = 0, alpha = 1, color = null) {
  if (alpha <= 0) return;
  const c = color || th.blue;
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.translate(x, y);
  ctx.scale(s, s);
  ctx.strokeStyle = th.ink2;
  ctx.lineWidth = 7;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(0, 0); ctx.lineTo(0, -120);
  ctx.moveTo(-24, 0); ctx.lineTo(0, -60); ctx.lineTo(24, 0);
  ctx.stroke();
  ctx.fillStyle = c;
  ctx.beginPath();
  ctx.arc(0, -128, 11, 0, Math.PI * 2);
  ctx.fill();
  for (let i = 0; i < 3; i++) {
    const k = (t * 0.9 + i / 3) % 1;
    ctx.strokeStyle = rgba(c, (1 - k) * 0.8);
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.arc(0, -128, 20 + k * 50, -Math.PI * 0.85, -Math.PI * 0.15);
    ctx.stroke();
  }
  ctx.restore();
}

/** A fog server: a cabinet with `n` slots, `busy` of them lit (fractional = filling). */
export function server(ctx, th, x, y, w, h, n, busy, opts = {}) {
  const { alpha = 1, color = th.blue, label = null } = opts;
  if (alpha <= 0) return;
  card(ctx, th, x, y, w, h, { r: 14, fill: th.bg, alpha, lw: 3 });
  ctx.save();
  ctx.globalAlpha *= alpha;
  const pad = 14, gap = 10;
  const sh = (h - pad * 2 - gap * (n - 1)) / n;
  for (let i = 0; i < n; i++) {
    const sy = y + pad + i * (sh + gap);
    roundRect(ctx, x + pad, sy, w - pad * 2, sh, 6);
    ctx.fillStyle = th.track;
    ctx.fill();
    const fill = clamp(busy - i);
    if (fill > 0) {
      roundRect(ctx, x + pad, sy, (w - pad * 2) * fill, sh, 6);
      ctx.fillStyle = color;
      ctx.fill();
    }
    ctx.fillStyle = fill >= 1 ? "#ffffff" : th.line;
    ctx.beginPath();
    ctx.arc(x + w - pad - 12, sy + sh / 2, 4, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
  if (label) text(ctx, label, x + w / 2, y + h + 34, { size: 24, weight: 600, color: th.muted, align: "center", alpha });
}

/** A cloud centred on (x, y), width ≈ 300·s. */
export function cloud(ctx, th, x, y, s = 1, alpha = 1, color = null) {
  if (alpha <= 0) return;
  const c = color || th.violet;
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.translate(x, y);
  ctx.scale(s, s);
  ctx.beginPath();
  ctx.arc(-80, 20, 60, Math.PI * 0.5, Math.PI * 1.5);
  ctx.arc(-20, -40, 75, Math.PI * 1.05, Math.PI * 1.85);
  ctx.arc(70, -10, 62, Math.PI * 1.3, Math.PI * 0.2);
  ctx.lineTo(-80, 80);
  ctx.closePath();
  shade(ctx, th, 0.8);
  const g = ctx.createLinearGradient(0, -110, 0, 80);
  g.addColorStop(0, mix(th.bg, c, 0.16));
  g.addColorStop(1, mix(th.bg, c, 0.06));
  ctx.fillStyle = g;
  ctx.fill();
  ctx.shadowColor = "transparent";
  ctx.strokeStyle = c;
  ctx.lineWidth = 5;
  ctx.stroke();
  ctx.restore();
}

/** A task packet: a small glowing square. */
export function packet(ctx, x, y, size, color, alpha = 1) {
  if (alpha <= 0) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  glow(ctx, rgba(color, 0.6), size * 0.9);
  roundRect(ctx, x - size / 2, y - size / 2, size, size, size * 0.25);
  ctx.fillStyle = color;
  ctx.fill();
  ctx.restore();
}

/** A heavy task: a grey rock. */
export function boulder(ctx, th, x, y, r, alpha = 1) {
  if (alpha <= 0) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  shade(ctx, th, 0.6);
  ctx.fillStyle = "#64748b";
  ctx.beginPath();
  for (let i = 0; i < 7; i++) {
    const a = (i / 7) * Math.PI * 2;
    const rr = r * (0.82 + 0.18 * Math.sin(i * 2.3));
    if (i === 0) ctx.moveTo(x + rr * Math.cos(a), y + rr * Math.sin(a));
    else ctx.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a));
  }
  ctx.closePath();
  ctx.fill();
  ctx.shadowColor = "transparent";
  ctx.fillStyle = "#94a3b8";
  ctx.beginPath();
  ctx.arc(x - r * 0.25, y - r * 0.25, r * 0.32, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

/** A fog zone's coverage: soft disc + dashed ring. */
export function zone(ctx, th, x, y, r, alpha = 1, color = null) {
  if (alpha <= 0 || r <= 0) return;
  const c = color || th.blue;
  ctx.save();
  ctx.globalAlpha *= alpha;
  const g = ctx.createRadialGradient(x, y, 0, x, y, r);
  g.addColorStop(0, rgba(c, 0.12));
  g.addColorStop(1, rgba(c, 0.04));
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.setLineDash([14, 12]);
  ctx.strokeStyle = rgba(c, 0.55);
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.restore();
}

/** Point on a quadratic Bézier from p0 to p2 with control c, at k. */
export function bez(p0, c, p2, k) {
  const u = 1 - k;
  return [u * u * p0[0] + 2 * u * k * c[0] + k * k * p2[0], u * u * p0[1] + 2 * u * k * c[1] + k * k * p2[1]];
}

/** Draw a Bézier path up to fraction `k` (dashed if dash). */
export function bezPath(ctx, p0, c, p2, k, color, width = 3, dash = null, alpha = 1) {
  if (alpha <= 0 || k <= 0) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = "round";
  if (dash) ctx.setLineDash(dash);
  ctx.beginPath();
  const steps = 60;
  for (let i = 0; i <= steps * k; i++) {
    const [x, y] = bez(p0, c, p2, i / steps);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  const [ex, ey] = bez(p0, c, p2, k);
  ctx.lineTo(ex, ey);
  ctx.stroke();
  ctx.restore();
}

/** An arrow from (x0,y0) growing to (x1,y1) by k. */
export function arrow(ctx, x0, y0, x1, y1, color, k, width = 6) {
  if (k <= 0) return;
  const x = lerp(x0, x1, k), y = lerp(y0, y1, k);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x, y);
  ctx.stroke();
  ctx.translate(x, y);
  ctx.rotate(Math.atan2(y1 - y0, x1 - x0));
  ctx.beginPath();
  ctx.moveTo(width * 1.8, 0);
  ctx.lineTo(-width * 2.2, -width * 2.3);
  ctx.lineTo(-width * 2.2, width * 2.3);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

/** A tick ✓ or a cross ✗ inside a circle. */
export function badge(ctx, x, y, r, ok, color, alpha = 1) {
  if (alpha <= 0 || r <= 0) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.fillStyle = rgba(color, 0.14);
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = color;
  ctx.lineWidth = r * 0.18;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  if (ok) {
    ctx.moveTo(x - r * 0.42, y + r * 0.02);
    ctx.lineTo(x - r * 0.1, y + r * 0.34);
    ctx.lineTo(x + r * 0.45, y - r * 0.3);
  } else {
    ctx.moveTo(x - r * 0.34, y - r * 0.34); ctx.lineTo(x + r * 0.34, y + r * 0.34);
    ctx.moveTo(x + r * 0.34, y - r * 0.34); ctx.lineTo(x - r * 0.34, y + r * 0.34);
  }
  ctx.stroke();
  ctx.restore();
}

export function cross(ctx, x, y, r, color, alpha) {
  if (alpha <= 0) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(3, r * 0.28);
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(x - r, y - r); ctx.lineTo(x + r, y + r);
  ctx.moveTo(x + r, y - r); ctx.lineTo(x - r, y + r);
  ctx.stroke();
  ctx.restore();
}

/** A small neural network (layers of nodes); `lit` 0..1 lights nodes from left to right. */
export function network(ctx, th, cx, cy, w, h, lit, alpha = 1, color = null, t = 0, nr = 14) {
  if (alpha <= 0) return;
  const c = color || th.cyan;
  const layers = [4, 6, 6, 6];
  const pos = layers.map((n, li) =>
    Array.from({ length: n }, (_, i) => [cx - w / 2 + (w * li) / (layers.length - 1), cy - h / 2 + (h * (i + 0.5)) / n]));
  ctx.save();
  ctx.globalAlpha *= alpha;
  for (let li = 0; li < layers.length - 1; li++) {
    const on = clamp(lit * layers.length - li - 0.5);
    for (const a of pos[li]) for (const b of pos[li + 1]) {
      ctx.strokeStyle = on > 0 ? rgba(c, 0.18 + on * 0.3) : rgba(th.muted, 0.22);
      ctx.lineWidth = Math.max(1, nr * 0.1);
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.stroke();
    }
  }
  pos.forEach((layer, li) => layer.forEach(([x, y], i) => {
    const on = clamp(lit * layers.length - li);
    const pulse = 0.85 + 0.15 * Math.sin(t * 4 + i + li);
    ctx.fillStyle = on > 0 ? mix(th.bg, c, on * pulse) : th.bg;
    ctx.beginPath();
    ctx.arc(x, y, nr, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = on > 0 ? c : th.line;
    ctx.lineWidth = Math.max(1.5, nr * 0.18);
    ctx.stroke();
  }));
  ctx.restore();
}

/** A round "brain" badge: circle with a tiny network inside (the agent's icon). */
export function brain(ctx, th, x, y, r, alpha = 1, t = 0, color = null) {
  if (alpha <= 0 || r <= 0) return;
  const c = color || th.cyan;
  ctx.save();
  ctx.globalAlpha *= alpha;
  shade(ctx, th, 0.6);
  ctx.fillStyle = th.bg;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.shadowColor = "transparent";
  ctx.strokeStyle = c;
  ctx.lineWidth = Math.max(2, r * 0.07);
  ctx.stroke();
  ctx.restore();
  network(ctx, th, x, y, r * 1.0, r * 0.95, 1, alpha, c, t, Math.max(2, r * 0.075));
}

/**
 * The author's photo in a circle with an optional progress ring. focus = {x, y} (0..1) is the point of the
 * picture put at the centre; zoom > 1 zooms in on it (script.yaml → photo).
 */
export function photoCircle(ctx, th, img, x, y, r, opts = {}) {
  const { ring = th.blue, ringK = 1, alpha = 1, focus = { x: 0.5, y: 0.5 }, zoom = 1 } = opts;
  if (alpha <= 0) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  shade(ctx, th, 1.2);
  ctx.fillStyle = th.bg2;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.shadowColor = "transparent";
  if (img) {
    ctx.save();
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.clip();
    const s = Math.max((2 * r) / img.width, (2 * r) / img.height) * Math.max(1, zoom);
    const dw = img.width * s, dh = img.height * s;
    // put the focus point at the centre, but never leave part of the circle uncovered
    const dx = clamp(x - focus.x * dw, x + r - dw, x - r);
    const dy = clamp(y - focus.y * dh, y + r - dh, y - r);
    ctx.drawImage(img, dx, dy, dw, dh);
    ctx.restore();
  }
  if (ringK > 0) {
    ctx.strokeStyle = ring;
    ctx.lineWidth = 7;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.arc(x, y, r + 12, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * ringK);
    ctx.stroke();
  }
  ctx.restore();
}
