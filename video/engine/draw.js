// Drawing helpers shared by every scene: timing curves, text, and the recurring objects
// (road, car, fog tower, server, cloud, task packet). Everything is a pure function of its
// arguments, so a frame depends only on (scene, t): renders are exact and repeatable.

export const W = 1920;
export const H = 1080;

// ---- timing ---------------------------------------------------------------------------------
export const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
export const lerp = (a, b, k) => a + (b - a) * k;
export const easeOut = (k) => 1 - Math.pow(1 - k, 3);
export const easeIn = (k) => k * k * k;
export const easeInOut = (k) => (k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2);
export const easeBack = (k) => {
  if (k <= 0) return 0; // exact ends: the formula leaves ~1e-16 at 0, which counts as "visible"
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
export function rgba(hex, a = 1) {
  const h = hex.replace("#", "");
  const n = parseInt(h.length === 3 ? h.split("").map((c) => c + c).join("") : h, 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

export function mix(hexA, hexB, k) {
  const p = (hex) => {
    const n = parseInt(hex.replace("#", ""), 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  };
  const a = p(hexA), b = p(hexB);
  const c = a.map((v, i) => Math.round(lerp(v, b[i], clamp(k))));
  return `#${c.map((v) => v.toString(16).padStart(2, "0")).join("")}`;
}

// ---- primitives -----------------------------------------------------------------------------
export function roundRect(ctx, x, y, w, h, r) {
  const rr = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

/**
 * Draw text. opts: size, weight, color, align, baseline, alpha, display (Inter Display face),
 * spacing (letter spacing px), maxWidth.
 */
export function text(ctx, str, x, y, opts = {}) {
  const {
    size = 32, weight = 500, color = "#fff", align = "left", baseline = "alphabetic",
    alpha = 1, display = false, spacing = 0, maxWidth,
  } = opts;
  if (alpha <= 0 || !str) return 0;
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.font = `${weight} ${size}px ${display ? '"Inter Display"' : '"Inter"'}, sans-serif`;
  ctx.letterSpacing = `${spacing}px`;
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.textBaseline = baseline;
  ctx.fillText(str, x, y, maxWidth);
  const w = ctx.measureText(str).width;
  ctx.restore();
  return w;
}

export function measure(ctx, str, size, weight = 500, display = false) {
  ctx.save();
  ctx.font = `${weight} ${size}px ${display ? '"Inter Display"' : '"Inter"'}, sans-serif`;
  const w = ctx.measureText(str).width;
  ctx.restore();
  return w;
}

/** A rounded label: filled pill with text, centred on (x, y). */
export function pill(ctx, str, x, y, th, opts = {}) {
  const { size = 26, color = th.ink, fill = th.bg2, stroke = th.line, alpha = 1, weight = 600, padX = 22, h = size * 1.9 } = opts;
  if (alpha <= 0) return;
  const w = measure(ctx, str, size, weight) + padX * 2;
  ctx.save();
  ctx.globalAlpha *= alpha;
  roundRect(ctx, x - w / 2, y - h / 2, w, h, h / 2);
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke) { ctx.lineWidth = 2; ctx.strokeStyle = stroke; ctx.stroke(); }
  ctx.restore();
  text(ctx, str, x, y + 1, { size, weight, color, align: "center", baseline: "middle", alpha });
  return w;
}

/** The step label shown top-left in the "how it works" scenes. */
export function stepLabel(ctx, str, th, alpha) {
  const w = measure(ctx, str, 28, 700) + 48;
  ctx.save();
  ctx.globalAlpha *= alpha;
  roundRect(ctx, 96, 80, w, 56, 28);
  ctx.fillStyle = rgba(th.blue, 0.16);
  ctx.fill();
  ctx.strokeStyle = rgba(th.blue, 0.55);
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.restore();
  text(ctx, str, 96 + 24, 109, { size: 28, weight: 700, color: th.ink, baseline: "middle", alpha });
}

/** A centred caption near the bottom of the frame. */
export function caption(ctx, str, th, alpha, y = 990) {
  text(ctx, str, W / 2, y, { size: 40, weight: 600, color: th.ink, align: "center", baseline: "middle", alpha });
}

export function glow(ctx, color, blur) {
  ctx.shadowColor = color;
  ctx.shadowBlur = blur;
}

// ---- background -----------------------------------------------------------------------------
export function background(ctx, th, gt) {
  ctx.fillStyle = th.bg;
  ctx.fillRect(0, 0, W, H);
  // faint drifting grid, continuous over the whole video (gt = global time)
  const step = 80;
  const off = (gt * 6) % step;
  ctx.save();
  ctx.strokeStyle = th.grid;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = -step + off; x < W + step; x += step) { ctx.moveTo(x, 0); ctx.lineTo(x, H); }
  for (let y = -step + off * 0.5; y < H + step; y += step) { ctx.moveTo(0, y); ctx.lineTo(W, y); }
  ctx.stroke();
  // vignette
  const g = ctx.createRadialGradient(W / 2, H / 2, H * 0.25, W / 2, H / 2, H * 0.95);
  g.addColorStop(0, "rgba(0,0,0,0)");
  g.addColorStop(1, "rgba(0,0,0,0.55)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, W, H);
  ctx.restore();
}

// ---- recurring objects ----------------------------------------------------------------------

/** A road band between y0 and y1; dashes move left at `speed` px/s. */
export function road(ctx, th, y0, y1, t, speed = 0, x0 = 0, x1 = W, alpha = 1) {
  if (alpha <= 0) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.fillStyle = "#121b2c";
  ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
  ctx.fillStyle = th.line;
  ctx.fillRect(x0, y0, x1 - x0, 3);
  ctx.fillRect(x0, y1 - 3, x1 - x0, 3);
  const mid = (y0 + y1) / 2;
  const dash = 60, gap = 50, per = dash + gap;
  const off = (t * speed) % per;
  ctx.fillStyle = rgba(th.muted, 0.55);
  for (let x = x0 - per - off; x < x1; x += per) ctx.fillRect(Math.max(x, x0), mid - 3, Math.max(0, Math.min(dash, x1 - x)), 6);
  ctx.restore();
}

/** A car seen from above, pointing right, centred on (x, y). */
export function car(ctx, th, x, y, s = 1, opts = {}) {
  const { body = "#e8b84a", alpha = 1, lights = true, angle = 0, ring = null } = opts;
  if (alpha <= 0) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.translate(x, y);
  ctx.rotate(angle);
  ctx.scale(s, s);
  if (ring) {
    ctx.save();
    glow(ctx, ring, 30);
    roundRect(ctx, -46, -25, 92, 50, 16);
    ctx.strokeStyle = ring;
    ctx.lineWidth = 4;
    ctx.stroke();
    ctx.restore();
  }
  if (lights) {
    const g = ctx.createLinearGradient(40, 0, 120, 0);
    g.addColorStop(0, "rgba(255,240,200,0.35)");
    g.addColorStop(1, "rgba(255,240,200,0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.moveTo(38, -14); ctx.lineTo(120, -30); ctx.lineTo(120, 30); ctx.lineTo(38, 14);
    ctx.closePath();
    ctx.fill();
  }
  ctx.fillStyle = "rgba(0,0,0,0.35)";
  roundRect(ctx, -38, -17, 80, 40, 12);
  ctx.fill();
  ctx.fillStyle = body;
  roundRect(ctx, -40, -20, 80, 40, 12);
  ctx.fill();
  ctx.fillStyle = "#1d2636";
  roundRect(ctx, -14, -15, 34, 30, 7); // cabin glass
  ctx.fill();
  ctx.fillStyle = mix(body, "#ffffff", 0.35);
  roundRect(ctx, -10, -12, 9, 24, 3); // roof shine
  ctx.fill();
  ctx.fillStyle = "#fff6d8";
  ctx.fillRect(34, -15, 5, 8);
  ctx.fillRect(34, 7, 5, 8);
  ctx.fillStyle = "#ff5a5a";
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
  ctx.strokeStyle = "#c9d3e3";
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
  // waves
  for (let i = 0; i < 3; i++) {
    const k = ((t * 0.9 + i / 3) % 1);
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
  ctx.save();
  ctx.globalAlpha *= alpha;
  roundRect(ctx, x, y, w, h, 14);
  ctx.fillStyle = th.bg2;
  ctx.fill();
  ctx.strokeStyle = th.line;
  ctx.lineWidth = 3;
  ctx.stroke();
  const pad = 14, gap = 10;
  const sh = (h - pad * 2 - gap * (n - 1)) / n;
  for (let i = 0; i < n; i++) {
    const sy = y + pad + i * (sh + gap);
    roundRect(ctx, x + pad, sy, w - pad * 2, sh, 6);
    ctx.fillStyle = "#0c1322";
    ctx.fill();
    const fill = clamp(busy - i);
    if (fill > 0) {
      ctx.save();
      glow(ctx, color, 16 * fill);
      roundRect(ctx, x + pad, sy, (w - pad * 2) * fill, sh, 6);
      ctx.fillStyle = rgba(color, 0.9);
      ctx.fill();
      ctx.restore();
    }
    ctx.fillStyle = fill >= 1 ? "#d9f99d" : "#334155";
    ctx.beginPath();
    ctx.arc(x + w - pad - 12, sy + sh / 2, 4, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
  if (label) text(ctx, label, x + w / 2, y + h + 34, { size: 24, weight: 600, color: th.muted, align: "center", alpha });
}

/** A cloud outline centred on (x, y), width ≈ 300·s. */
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
  const g = ctx.createLinearGradient(0, -110, 0, 80);
  g.addColorStop(0, rgba(c, 0.32));
  g.addColorStop(1, rgba(c, 0.1));
  ctx.fillStyle = g;
  ctx.fill();
  glow(ctx, rgba(c, 0.6), 30);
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
  glow(ctx, color, size * 1.2);
  roundRect(ctx, x - size / 2, y - size / 2, size, size, size * 0.25);
  ctx.fillStyle = color;
  ctx.fill();
  ctx.restore();
}

/** A fog zone's coverage: soft disc + dashed ring. */
export function zone(ctx, th, x, y, r, alpha = 1, color = null) {
  if (alpha <= 0) return;
  const c = color || th.blue;
  ctx.save();
  ctx.globalAlpha *= alpha;
  const g = ctx.createRadialGradient(x, y, 0, x, y, r);
  g.addColorStop(0, rgba(c, 0.13));
  g.addColorStop(1, rgba(c, 0.03));
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.setLineDash([14, 12]);
  ctx.strokeStyle = rgba(c, 0.6);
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

/** A tick mark ✓ or a cross ✗ inside a circle. */
export function badge(ctx, x, y, r, ok, color, alpha = 1) {
  if (alpha <= 0) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.fillStyle = rgba(color, 0.18);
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
      ctx.strokeStyle = rgba(on > 0 ? c : th.line, 0.18 + on * 0.25);
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.stroke();
    }
  }
  pos.forEach((layer, li) => layer.forEach(([x, y], i) => {
    const on = clamp(lit * layers.length - li);
    const pulse = 0.85 + 0.15 * Math.sin(t * 4 + i + li);
    ctx.save();
    if (on > 0) glow(ctx, c, 22 * on);
    ctx.fillStyle = on > 0 ? mix("#1e293b", c, on * pulse) : "#1e293b";
    ctx.beginPath();
    ctx.arc(x, y, nr, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    ctx.strokeStyle = on > 0 ? c : th.line;
    ctx.lineWidth = Math.max(1.5, nr * 0.18);
    ctx.beginPath();
    ctx.arc(x, y, nr, 0, Math.PI * 2);
    ctx.stroke();
  }));
  ctx.restore();
}

/** Draw an image cropped to a circle with a ring. */
export function photoCircle(ctx, img, x, y, r, ring, ringK = 1, alpha = 1) {
  if (alpha <= 0 || !img) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.save();
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.clip();
  const s = Math.max((2 * r) / img.width, (2 * r) / img.height);
  ctx.drawImage(img, x - (img.width * s) / 2, y - (img.height * s) / 2, img.width * s, img.height * s);
  ctx.restore();
  if (ringK > 0) {
    glow(ctx, ring, 24);
    ctx.strokeStyle = ring;
    ctx.lineWidth = 6;
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.arc(x, y, r + 10, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * ringK);
    ctx.stroke();
  }
  ctx.restore();
}
