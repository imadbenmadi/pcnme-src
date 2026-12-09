// One drawing function per scene: (ctx, t, env) → draws the frame at time t (seconds from the scene's start).
//
// env: th (colours), txt (the scene's words from lang/*.yaml), L (the language file: author, project, links…),
//      W, H (frame size), P (true for the 9:16 phone format), rtl (Arabic), dur (scene length), cfg (the whole
//      video config), photo (the author's image), data (training curves), footage (current footage frame),
//      geo (footage geometry), gt (time since the video started).
//
// Every scene lays itself out for both formats: `P ? portrait : landscape`. Timings are written for the
// scene's YouTube length (the number passed to T); a format that gives the scene another length stretches or
// squeezes them, so an animation never gets cut off.

import {
  clamp, lerp, prog, window_, easeOut, easeIn, easeBack, easeInOut, linear, rng, rgba, mix,
  roundRect, text, textBlock, measure, pill, card, shade, road, car, tower, server, cloud, packet,
  boulder, zone, bez, bezPath, arrow, badge, cross, network, brain, photoCircle, isArabic,
} from "./draw.js";

/** Time scaling: timings are written for the default length `base`; they stretch with the scene. */
const T = (env, base) => (x) => (x * env.dur) / base;

const CAR_COLORS = ["#f59e0b", "#3b82f6", "#ef4444", "#10b981", "#8b5cf6", "#f97316", "#0ea5e9", "#64748b"];

/** Step label in the top corner (left, or right for Arabic). */
function stepLabel(ctx, env, str, alpha) {
  if (!str || alpha <= 0) return;
  const { th, P, rtl, W } = env;
  const size = P ? 32 : 28, h = P ? 64 : 56;
  const w = measure(ctx, str, size, 700) + 48;
  const x = rtl ? W - (P ? 60 : 96) - w : P ? 60 : 96;
  const y = P ? 150 : 80;
  ctx.save();
  ctx.globalAlpha *= alpha;
  roundRect(ctx, x, y, w, h, h / 2);
  ctx.fillStyle = mix(th.bg, th.blue, 0.1);
  ctx.fill();
  ctx.strokeStyle = rgba(th.blue, 0.5);
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.restore();
  text(ctx, str, x + w / 2, y + h / 2 + 1, { size, weight: 700, color: th.ink, align: "center", baseline: "middle", alpha });
}

/** A centred caption, wrapped to the frame width. */
function caption(ctx, env, str, alpha, y, size = null) {
  const { th, W, P } = env;
  const sz = size || (P ? 52 : 42);
  textBlock(ctx, str, W / 2, y, W - (P ? 140 : 240), { size: sz, weight: 700, color: th.ink, align: "center", alpha, lineHeight: 1.25 });
}

/** A big heading. */
function heading(ctx, env, str, y, alpha, size = null) {
  const { th, W, P } = env;
  const sz = size || (P ? 62 : 60);
  textBlock(ctx, str, W / 2, y, W - (P ? 120 : 200), { size: sz, weight: 800, display: true, color: th.ink, align: "center", alpha, lineHeight: 1.15 });
}

// =============================================================================================
export const SCENES = {
  // ------------------------------------------------------------------------------------------
  title(ctx, t, env) {
    const { th, L, cfg, photo, W, P, rtl } = env;
    const s = T(env, 5.5);
    const pc = P ? [540, 620] : [rtl ? W - 560 : 560, 540];
    const pr = P ? 240 : 220;
    for (let i = 0; i < 4; i++) {
      const k = (t * 0.18 + i / 4) % 1;
      ctx.save();
      ctx.strokeStyle = rgba(th.blue, 0.2 * (1 - k));
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(pc[0], pc[1], pr + 10 + k * 700, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
    const pin = prog(t, s(0.1), s(0.9), easeBack);
    ctx.save();
    ctx.translate(pc[0], pc[1]);
    ctx.scale(lerp(0.7, 1, pin), lerp(0.7, 1, pin));
    photoCircle(ctx, th, photo, 0, 0, pr, { ringK: prog(t, s(0.3), s(1.5)), alpha: clamp(pin * 1.4), focus: cfg.photo.focus, zoom: cfg.photo.zoom });
    ctx.restore();
    const role = [L.author.role, L.author.affiliation].filter(Boolean).join(" · ");
    const a = (t0) => prog(t, s(t0), s(t0 + 0.6), easeOut);
    if (P) {
      const x = 540;
      text(ctx, L.project.name, x, 1090 + (1 - a(0.4)) * 40, { size: 160, weight: 800, display: true, color: th.ink, align: "center", alpha: a(0.4), spacing: 4 });
      text(ctx, L.project.full_name, x, 1160, { size: 38, weight: 500, color: th.muted, align: "center", alpha: a(0.8), maxWidth: 960 });
      ctx.save();
      ctx.globalAlpha *= a(1.3);
      ctx.fillStyle = th.blue;
      roundRect(ctx, x - 70 * a(1.3), 1205, 140 * a(1.3), 6, 3);
      ctx.fill();
      ctx.restore();
      text(ctx, L.author.name, x, 1300 + (1 - a(1.6)) * 30, { size: 58, weight: 700, color: th.ink, align: "center", alpha: a(1.6), maxWidth: 980 });
      textBlock(ctx, role, x, 1360, 960, { size: 34, weight: 500, color: th.muted, align: "center", alpha: a(1.9) });
      return;
    }
    const x = rtl ? W - 880 : 880;
    const al = rtl ? "right" : "left";
    const dir = rtl ? -1 : 1;
    text(ctx, L.project.name, x + dir * (1 - a(0.4)) * 60, 470, { size: 168, weight: 800, display: true, color: th.ink, align: al, alpha: a(0.4), spacing: 4 });
    text(ctx, L.project.full_name, x + dir * (1 - a(0.8)) * 40, 535, { size: 40, weight: 500, color: th.muted, align: al, alpha: a(0.8) });
    ctx.save();
    ctx.globalAlpha *= a(1.3);
    ctx.fillStyle = th.blue;
    roundRect(ctx, rtl ? x - 140 * a(1.3) : x, 585, 140 * a(1.3), 6, 3);
    ctx.fill();
    ctx.restore();
    text(ctx, L.author.name, x + dir * (1 - a(1.6)) * 40, 668, { size: 52, weight: 700, color: th.ink, align: al, alpha: a(1.6) });
    text(ctx, role, x + dir * (1 - a(1.9)) * 40, 722, { size: 30, weight: 500, color: th.muted, align: al, alpha: a(1.9) });
  },

  // ------------------------------------------------------------------------------------------
  hook(ctx, t, env) {
    const { th, txt, W, P } = env;
    const s = T(env, 9);
    const speed = 520;
    const y0 = P ? 1120 : 560, y1 = y0 + 200, cy = y0 + 100;
    const r = rng(7);
    const trees = Array.from({ length: 18 }, () => [r() * (W + 600), r() < 0.5 ? y0 - 70 - r() * 70 : y1 + 60 + r() * 70, 0.7 + r() * 0.7]);
    for (const [px, py, sz] of trees) {
      const x = ((px - t * speed * 0.9) % (W + 600) + W + 600) % (W + 600) - 300;
      tree(ctx, th, x, py, 26 * sz);
    }
    road(ctx, th, y0, y1, t, speed);
    const cx = lerp(-200, P ? 250 : 720, prog(t, 0, s(1.4), easeOut));
    const fov = prog(t, s(1.0), s(1.8));
    const reach = P ? 820 : 1000;
    if (fov > 0) {
      ctx.save();
      ctx.globalAlpha *= fov;
      const g = ctx.createLinearGradient(cx + 80, 0, cx + reach, 0);
      g.addColorStop(0, rgba(th.blue, 0.3));
      g.addColorStop(1, rgba(th.blue, 0));
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.moveTo(cx + 80, cy - 14);
      ctx.lineTo(cx + reach, cy - 300);
      ctx.lineTo(cx + reach, cy + 300);
      ctx.lineTo(cx + 80, cy + 14);
      ctx.closePath();
      ctx.fill();
      const sweep = (t * 1.6) % 1;
      ctx.strokeStyle = rgba(th.blue, 0.7 * (1 - sweep));
      ctx.lineWidth = 3;
      ctx.beginPath();
      const sx = cx + 80 + sweep * (reach - 80);
      const half = 14 + (286 * (sx - cx - 80)) / (reach - 80);
      ctx.moveTo(sx, cy - half);
      ctx.lineTo(sx, cy + half);
      ctx.stroke();
      ctx.restore();
    }
    car(ctx, th, cx, cy, P ? 2.1 : 2.3);
    const start = s(1.8), every = s(0.22);
    for (let i = 0; i < 40; i++) {
      const t0 = start + i * every;
      const k = (t - t0) / s(1.5);
      if (k <= 0 || k > 1) continue;
      const e = easeInOut(k);
      const target = P ? [330 + (i % 5) * 105, 520 + (i % 3) * 60] : [1500 + (i % 5) * 70, 260 + (i % 3) * 40];
      const p = bez([cx + 10, cy - 60], P ? [cx + 200, 420] : [cx + 260, 80], target, e);
      const a = Math.min(1, k * 4) * (1 - easeIn(clamp((k - 0.75) / 0.25)));
      frameCard(ctx, th, p[0], p[1], lerp(0.35, P ? 0.9 : 0.8, e), a, i);
    }
    caption(ctx, env, txt.caption, window_(t, s(3.2), s(9), 0.6), P ? 330 : 150);
  },

  // ------------------------------------------------------------------------------------------
  deadline(ctx, t, env) {
    const { th, txt, P } = env;
    const s = T(env, 12);
    const p1 = 1 - prog(t, s(5.2), s(5.9), easeIn);
    if (p1 > 0) {
      ctx.save();
      ctx.globalAlpha *= p1;
      const f = P ? { x: 90, y: 300, w: 900, h: 506 } : { x: 230, y: 260, w: 760, h: 428 };
      const pin = prog(t, 0, s(0.8), easeOut);
      ctx.translate(f.x + f.w / 2, f.y + f.h / 2);
      ctx.scale(lerp(0.85, 1, pin), lerp(0.85, 1, pin));
      ctx.translate(-(f.x + f.w / 2), -(f.y + f.h / 2));
      streetFrame(ctx, th, f.x, f.y, f.w, f.h, t, [s(1.1), s(1.6), s(2.1)], txt.labels || ["car", "person", "sign"]);
      ctx.restore();
      const [rx, ry] = P ? [540, 1170] : [1390, 474];
      const R = P ? 200 : 190;
      const k = prog(t, s(1.0), s(5.0), linear);
      const col = k < 0.55 ? mix(th.green, th.amber, k / 0.55) : mix(th.amber, th.red, (k - 0.55) / 0.45);
      const aR = p1 * prog(t, s(0.4), s(1.0), easeOut);
      ctx.save();
      ctx.globalAlpha *= aR;
      ctx.lineWidth = 24;
      ctx.strokeStyle = th.track;
      ctx.beginPath();
      ctx.arc(rx, ry, R, 0, Math.PI * 2);
      ctx.stroke();
      ctx.strokeStyle = col;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.arc(rx, ry, R, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * (1 - k) + 0.0001);
      ctx.stroke();
      ctx.restore();
      text(ctx, txt.budget, rx, ry + 4, { size: 80, weight: 800, display: true, color: th.ink, align: "center", baseline: "middle", alpha: p1 * prog(t, s(0.5), s(1.1), easeOut) });
      text(ctx, txt.budget_sub, rx, ry + 72, { size: 30, weight: 500, color: th.muted, align: "center", baseline: "middle", alpha: p1 * prog(t, s(0.8), s(1.4), easeOut) });
    }
    const p2 = prog(t, s(5.6), s(6.3), easeOut);
    if (p2 <= 0) return;
    ctx.save();
    ctx.globalAlpha *= p2;
    const y0 = P ? 1300 : 800;
    road(ctx, th, y0, y0 + 140, t, 0);
    const cx = P ? 540 : 700, cy = y0 + 70;
    car(ctx, th, cx, cy, 2.2, { lights: false });
    const load = prog(t, s(6.0), s(7.6), easeOut) * 1.25;
    const mw = P ? 440 : 360, mh = 26, mx = cx - mw / 2, my = P ? 640 : 440;
    text(ctx, txt.overload, cx, my - 30, { size: P ? 36 : 30, weight: 600, color: th.ink, align: "center", alpha: prog(t, s(6.2), s(6.8)), maxWidth: P ? 960 : 700 });
    roundRect(ctx, mx, my, mw, mh, 13);
    ctx.fillStyle = th.track;
    ctx.fill();
    const lc = load > 1 ? th.red : mix(th.green, th.amber, load);
    roundRect(ctx, mx, my, mw * Math.min(load, 1), mh, 13);
    ctx.fillStyle = lc;
    ctx.fill();
    ctx.restore();
    const fly0 = s(8.2);
    for (let i = 0; i < 9; i++) {
      const tin = s(6.1) + i * s(0.2);
      const kin = prog(t, tin, tin + s(0.35), easeOut);
      if (kin <= 0) continue;
      const sx = cx + ((i % 3) - 1) * 120;
      const sy = y0 - 30 - Math.floor(i / 3) * 92;
      const tfly = fly0 + i * s(0.07);
      const kf = prog(t, tfly, tfly + s(1.4), easeInOut);
      const p = kf > 0 ? bez([sx, sy], P ? [900, 1150] : [1100, 250], P ? [1350, 950] : [2100, 500], kf) : [sx, lerp(sy - 160, sy, kin)];
      const wob = kf > 0 ? 0 : Math.sin(t * 9 + i) * 0.04 * prog(t, s(7.0), s(7.6));
      ctx.save();
      ctx.translate(p[0], p[1]);
      ctx.rotate(wob);
      frameCard(ctx, th, 0, 0, 0.62, p2 * kin, i);
      ctx.restore();
    }
    const aSend = window_(t, s(8.3), s(12), 0.5);
    if (aSend > 0) {
      const [tx, ty] = P ? [540, 380] : [1380, 560];
      text(ctx, txt.send, tx, ty, { size: P ? 58 : 52, weight: 700, color: th.ink, align: "center", alpha: aSend });
      arrow(ctx, tx - 150, ty + 60, tx + 150, ty + 60, th.blue, aSend * prog(t, s(8.4), s(9.2), easeOut));
    }
  },

  // ------------------------------------------------------------------------------------------
  where(ctx, t, env) {
    const { th, txt, P, rtl } = env;
    const s = T(env, 14);
    const Lg = P
      ? { y0: 1430, car: [170, 1490], tw: [420, 1425], zr: 330, srv: { x: 470, y: 1060, w: 150, h: 240 }, cl: [640, 470], clS: 1.05 }
      : { y0: 850, car: [330, 910], tw: [640, 845], zr: 380, srv: { x: 720, y: 520, w: 150, h: 240 }, cl: [1560, 330], clS: 1.05 };
    road(ctx, th, Lg.y0, Lg.y0 + 120, t, 30);
    const [carX, carY] = Lg.car;
    car(ctx, th, carX, carY, 1.6, { lights: false });
    const aFog = prog(t, s(0.3), s(1.2), easeOut);
    zone(ctx, th, Lg.tw[0], carY, Lg.zr * aFog, aFog * 0.8);
    tower(ctx, th, Lg.tw[0], Lg.tw[1], 1.1, t, aFog);
    const srv = Lg.srv;
    const busy = prog(t, s(2.4), s(2.9)) + prog(t, s(3.2), s(3.6)) + prog(t, s(3.6), s(4.0)) + prog(t, s(4.0), s(4.4));
    server(ctx, th, srv.x, srv.y, srv.w, srv.h, 4, busy, { alpha: aFog });
    // labels: right of the server, or left of it for Arabic
    const lx = rtl ? srv.x - 40 : srv.x + srv.w + 40, la = rtl ? "right" : "left";
    text(ctx, txt.fog, lx, srv.y + 70, { size: 48, weight: 700, color: th.ink, align: la, alpha: prog(t, s(1.2), s(1.8), easeOut), maxWidth: P ? 380 : 520 });
    text(ctx, txt.fog_sub, lx, srv.y + 118, { size: 30, weight: 500, color: th.muted, align: la, alpha: prog(t, s(1.5), s(2.1), easeOut), maxWidth: P ? 380 : 520 });
    const k1 = prog(t, s(1.8), s(2.5), easeInOut);
    if (k1 > 0 && k1 < 1) {
      const p = bez([carX + 40, carY - 30], [carX + 230, srv.y + 80], [srv.x + 20, srv.y + 40], k1);
      packet(ctx, p[0], p[1], 26, th.blue);
    }
    [3.0, 3.4, 3.8].forEach((t0, i) => {
      const k = prog(t, s(t0), s(t0 + 0.4), easeInOut);
      if (k > 0 && k < 1) {
        const p = bez([-40, srv.y - 140 + i * 90], [srv.x - 300, srv.y - 100], [srv.x + 20, srv.y + 80 + i * 50], k);
        packet(ctx, p[0], p[1], 22, th.blue);
      }
    });
    if (busy >= 3.99) pill(ctx, txt.full, srv.x + srv.w / 2, srv.y - 34, th, { size: 22, color: th.red, fill: mix(th.bg, th.red, 0.08), stroke: rgba(th.red, 0.6), alpha: prog(t, s(4.4), s(4.8)) });
    const aC = prog(t, s(5.0), s(6.0), easeBack);
    const [cx, cy] = Lg.cl;
    cloud(ctx, th, cx, cy, lerp(0.5, Lg.clS, aC), clamp(aC));
    if (aC > 0) {
      ctx.save();
      ctx.globalAlpha *= clamp(aC);
      for (let i = 0; i < 18; i++) {
        const gx = cx - 105 + (i % 6) * 38, gy = cy - 40 + Math.floor(i / 6) * 34;
        roundRect(ctx, gx, gy, 28, 22, 5);
        ctx.fillStyle = rgba(th.violet, 0.25 + 0.3 * ((i * 7) % 3 === 0 ? 1 : 0));
        ctx.fill();
      }
      ctx.restore();
    }
    text(ctx, txt.cloud, cx, cy + 170, { size: 48, weight: 700, color: th.ink, align: "center", alpha: prog(t, s(5.6), s(6.2), easeOut) });
    text(ctx, txt.cloud_sub, cx, cy + 215, { size: 30, weight: 500, color: th.muted, align: "center", alpha: prog(t, s(5.8), s(6.4), easeOut) });
    const p0 = [carX + 40, carY - 30], c0 = P ? [100, 700] : [520, 160], p2 = [cx - 190, cy + 10];
    bezPath(ctx, p0, c0, p2, prog(t, s(7.2), s(7.9)), rgba(th.violet, 0.7), 3, [10, 12]);
    const ktrip = prog(t, s(7.6), s(11.4), linear);
    if (ktrip > 0) {
      const ms = Math.round(ktrip * 180);
      const p = bez(p0, c0, p2, easeInOut(ktrip));
      const late = ms > 100;
      if (ktrip < 1) packet(ctx, p[0], p[1], 26, late ? th.red : th.blue);
      pill(ctx, `${ms} ms`, p[0] + 10, p[1] - 56, th, {
        size: 26, color: late ? th.red : th.ink, fill: late ? mix(th.bg, th.red, 0.08) : th.bg,
        stroke: late ? rgba(th.red, 0.7) : th.line, alpha: ktrip < 1 ? 1 : 1 - prog(t, s(11.4), s(11.8)),
      });
    }
    const aLate = clamp(prog(t, s(11.4), s(11.9), easeBack));
    if (aLate > 0) {
      badge(ctx, p2[0] - 10, p2[1] - 70, 38 * aLate, false, th.red, aLate);
      text(ctx, txt.late, p2[0] - 64, p2[1] - 56, { size: 40, weight: 700, color: th.red, align: "right", alpha: aLate });
    }
  },

  // ------------------------------------------------------------------------------------------
  harder(ctx, t, env) {
    const { th, txt, W, P } = env;
    const s = T(env, 12.5);
    const a1 = 1 - prog(t, s(5.4), s(6.0), easeIn);
    if (a1 > 0) {
      ctx.save();
      ctx.globalAlpha *= a1;
      const y0 = P ? 1250 : 700;
      road(ctx, th, y0, y0 + 200, t, 0);
      const r = rng(11);
      const cars = Array.from({ length: P ? 7 : 9 }, (_, i) => ({ x0: r() * (W + 300), v: 120 + r() * 140, lane: i % 2, c: CAR_COLORS[i % CAR_COLORS.length] }));
      const pos = cars.map((c) => [((c.x0 + t * c.v) % (W + 400)) - 200, c.lane ? y0 + 145 : y0 + 55]);
      pos.forEach((p, i) => car(ctx, th, p[0], p[1], 1.15, { body: cars[i].c, lights: false }));
      const tx = W / 2, srvX = P ? 600 : 1010, srvY = P ? 760 : 300;
      zone(ctx, th, tx, y0 + 100, P ? 480 : 520, 0.6);
      tower(ctx, th, tx, y0 - 10, 1.0, t);
      server(ctx, th, srvX, srvY, 130, 200, 4, 4, {});
      const qn = Math.floor(prog(t, s(0.8), s(4.6), linear) * 14);
      for (let i = 0; i < 16; i++) {
        const t0 = s(0.5) + i * s(0.27);
        const k = prog(t, t0, t0 + s(0.6), easeInOut);
        if (k <= 0 || k >= 1) continue;
        const src = pos[i % pos.length];
        const p = bez([src[0], src[1] - 20], [tx, srvY + 200], [srvX - 30 - Math.min(i, 13) * 34, srvY + 100], k);
        packet(ctx, p[0], p[1], 20, th.blue);
      }
      for (let i = 0; i < qn; i++) packet(ctx, srvX - 34 - i * 34, srvY + 100, 24, i >= 8 ? th.red : i >= 5 ? th.amber : th.blue);
      heading(ctx, env, txt.queue, P ? 330 : 170, prog(t, s(2.2), s(2.9), easeOut), P ? 58 : 52);
      ctx.restore();
    }
    const a2 = prog(t, s(5.8), s(6.5), easeOut);
    if (a2 <= 0) return;
    ctx.save();
    ctx.globalAlpha *= a2;
    const G = P
      ? { y0: 1180, A: 300, B: 780, zr: 260, srvY: 850, lab: 1480, c0: 100, c1: 980, via: [540, 560] }
      : { y0: 640, A: 620, B: 1300, zr: 360, srvY: 330, lab: 1010, c0: 380, c1: 1500, via: [960, 60] };
    road(ctx, th, G.y0, G.y0 + 120, t, 0);
    zone(ctx, th, G.A, G.y0 + 60, G.zr, 1);
    zone(ctx, th, G.B, G.y0 + 60, G.zr, 1, th.cyan);
    tower(ctx, th, G.A, G.y0 - 10, 0.9, t);
    tower(ctx, th, G.B, G.y0 - 10, 0.9, t, 1, th.cyan);
    server(ctx, th, G.A + 40, G.srvY, 110, 170, 3, 1 + prog(t, s(6.4), s(9.0), linear), {});
    server(ctx, th, G.B + 40, G.srvY, 110, 170, 3, 1, { color: th.cyan });
    text(ctx, txt.zone_a, G.A, G.lab, { size: 30, weight: 600, color: th.muted, align: "center" });
    text(ctx, txt.zone_b, G.B, G.lab, { size: 30, weight: 600, color: th.muted, align: "center" });
    const kc = prog(t, s(6.4), s(10.6), easeInOut);
    const got = prog(t, s(10.9), s(11.2));
    car(ctx, th, lerp(G.c0, G.c1, kc), G.y0 + 60, 1.4, { ring: got > 0 ? rgba(th.green, got) : null });
    const kr = prog(t, s(9.0), s(10.9), easeInOut);
    if (kr > 0 && kr < 1) {
      const from = [G.A + 95, G.srvY], to = [lerp(G.c0, G.c1, prog(s(10.9), s(6.4), s(10.6), easeInOut)), G.y0 + 40];
      bezPath(ctx, from, G.via, to, 1, rgba(th.green, 0.4), 3, [8, 10]);
      const p = bez(from, G.via, to, kr);
      packet(ctx, p[0], p[1], 26, th.green);
    }
    heading(ctx, env, txt.moving, P ? 330 : 170, prog(t, s(6.6), s(7.3), easeOut), P ? 58 : 52);
    ctx.restore();
  },

  // ------------------------------------------------------------------------------------------
  twoways(ctx, t, env) {
    const { th, txt, P } = env;
    const s = T(env, 16);
    const aDiv = prog(t, s(0.2), s(1.0));
    ctx.save();
    ctx.globalAlpha *= aDiv;
    ctx.fillStyle = th.line;
    if (P) ctx.fillRect(120, 778, 840 * aDiv, 4);
    else ctx.fillRect(958, 120, 4, 840 * aDiv);
    ctx.restore();
    const half = (i) => (P
      ? { cx: 540, title: 200 + i * 660, sub: 248 + i * 660, panel: { x: 130, y: 290 + i * 660, w: 820, h: 280 }, chips: [650 + i * 660, 728 + i * 660] }
      : { cx: 480 + i * 960, title: 190, sub: 238, panel: { x: 170 + i * 960, y: 300, w: 620, h: 360 }, chips: [730, 815] });
    // the optimiser
    const Lh = half(0);
    const dimL = 1 - 0.45 * prog(t, s(7.2), s(8.0));
    ctx.save();
    ctx.globalAlpha *= dimL;
    const aL = prog(t, s(0.4), s(1.2), easeOut);
    text(ctx, txt.left_title, Lh.cx, Lh.title, { size: 56, weight: 800, display: true, color: th.amber, align: "center", alpha: aL });
    text(ctx, txt.left_sub, Lh.cx, Lh.sub, { size: 28, weight: 500, color: th.muted, align: "center", alpha: aL });
    const box = Lh.panel;
    card(ctx, th, box.x, box.y, box.w, box.h, { r: 22, fill: th.bg2, alpha: aL });
    const r = rng(5);
    const pts = Array.from({ length: 46 }, () => ({ x: r(), y: r(), u: r(), n: r() }));
    const conv = prog(t, s(1.4), s(5.8), easeInOut);
    pts.forEach((p) => {
      const fx = 0.08 + p.u * 0.84;
      const fy = 0.1 + 0.75 * Math.pow(1 - p.u, 2.2);
      const x = box.x + 30 + (box.w - 60) * lerp(p.x, fx + (p.n - 0.5) * 0.04, conv);
      const y = box.y + box.h - 30 - (box.h - 60) * lerp(p.y, fy + (p.n - 0.5) * 0.04, conv);
      ctx.save();
      ctx.globalAlpha *= aL;
      ctx.fillStyle = mix(th.grey, th.amber, conv);
      ctx.beginPath();
      ctx.arc(x, y, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    });
    hourglass(ctx, th, box.x + box.w - 50, box.y + 50, 0.9, t, prog(t, s(1.4), s(2.0)) * (1 - prog(t, s(6.4), s(7.0))));
    chip(ctx, th, txt.left_good, Lh.cx, Lh.chips[0], true, prog(t, s(2.8), s(3.4), easeOut), P ? 34 : 32);
    chip(ctx, th, txt.left_bad, Lh.cx, Lh.chips[1], false, prog(t, s(4.4), s(5.0), easeOut), P ? 34 : 32);
    ctx.restore();
    // the learning agent
    const Rh = half(1);
    const aR = prog(t, s(7.2), s(8.0), easeOut);
    text(ctx, txt.right_title, Rh.cx, Rh.title, { size: 56, weight: 800, display: true, color: th.cyan, align: "center", alpha: aR });
    text(ctx, txt.right_sub, Rh.cx, Rh.sub, { size: 28, weight: 500, color: th.muted, align: "center", alpha: aR });
    const rb = Rh.panel;
    card(ctx, th, rb.x, rb.y, rb.w, rb.h, { r: 22, fill: th.bg2, alpha: aR });
    const kc = prog(t, s(8.2), s(13.6), linear);
    const curve = (u) => 0.12 + 0.76 * (1 - Math.exp(-u * 3.2));
    ctx.save();
    ctx.globalAlpha *= aR;
    ctx.strokeStyle = th.cyan;
    ctx.lineWidth = 5;
    ctx.lineJoin = "round";
    ctx.beginPath();
    for (let i = 0; i <= 100 * kc; i++) {
      const u = i / 100;
      const x = rb.x + 30 + (rb.w - 60) * u, y = rb.y + rb.h - 30 - (rb.h - 60) * curve(u);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
    const rr = rng(21);
    for (let i = 0; i < 26; i++) {
      const u = Math.pow(rr(), 1.8) * 0.6, yy = rr();
      if (u > kc) continue;
      const appear = prog(t, s(8.2) + u * s(5.4), s(8.5) + u * s(5.4));
      const x = rb.x + 30 + (rb.w - 60) * u, y = rb.y + rb.h - 40 - (rb.h - 80) * curve(u) * yy * 0.9;
      cross(ctx, x, y, 9, th.red, aR * appear);
    }
    bolt(ctx, th, rb.x + rb.w - 52, rb.y + 50, 1, aR * prog(t, s(8.0), s(8.6)));
    chip(ctx, th, txt.right_good, Rh.cx, Rh.chips[0], true, prog(t, s(8.6), s(9.2), easeOut), P ? 34 : 32);
    chip(ctx, th, txt.right_bad, Rh.cx, Rh.chips[1], false, prog(t, s(10.4), s(11.0), easeOut), P ? 34 : 32);
  },

  // ------------------------------------------------------------------------------------------
  idea(ctx, t, env) {
    const { th, txt, L, P } = env;
    const s = T(env, 8);
    const A = P ? [540, 540] : [600, 520], B = P ? [540, 1050] : [1320, 520];
    const a = clamp(prog(t, s(0.2), s(1.0), easeBack));
    const b = clamp(prog(t, s(0.5), s(1.3), easeBack));
    node(ctx, th, A[0], A[1], 130 * a, th.amber, a);
    miniFront(ctx, th, A[0], A[1], a);
    node(ctx, th, B[0], B[1], 130 * b, th.cyan, b);
    network(ctx, th, B[0], B[1], 150, 140, prog(t, s(2.0), s(5.0)), b, th.cyan, t, 8);
    if (P) {
      text(ctx, txt.teacher, A[0], A[1] - 165, { size: 40, weight: 700, color: th.amber, align: "center", alpha: a, maxWidth: 900 });
      text(ctx, txt.student, B[0], B[1] + 200, { size: 40, weight: 700, color: th.cyan, align: "center", alpha: b, maxWidth: 900 });
    } else {
      text(ctx, txt.teacher, A[0], A[1] + 200, { size: 40, weight: 700, color: th.amber, align: "center", alpha: a, maxWidth: 560 });
      text(ctx, txt.student, B[0], B[1] + 200, { size: 40, weight: 700, color: th.cyan, align: "center", alpha: b, maxWidth: 560 });
    }
    const flow = window_(t, s(1.4), s(7.6), 0.5);
    if (t >= s(1.4)) {
      for (let i = 0; i < 26; i++) {
        const k = ((t - s(1.4)) * 0.55 * (8 / env.dur) + i / 26) % 1;
        const p = P
          ? bez([A[0], A[1] + 140], [A[0] - 260 + (i % 5) * 130, 795], [B[0], B[1] - 140], k)
          : bez([A[0] + 140, A[1]], [960, A[1] - 210 + (i % 5) * 50], [B[0] - 140, B[1]], k);
        packet(ctx, p[0], p[1], 12, mix(th.amber, th.cyan, k), flow * Math.sin(Math.PI * k));
      }
    }
    heading(ctx, env, txt.line, P ? 230 : 210, prog(t, s(2.2), s(3.0), easeOut), P ? 56 : 60);
    const aw = prog(t, s(4.4), s(5.2), easeOut);
    text(ctx, L.project.name, env.W / 2, P ? 1420 : 900, { size: P ? 110 : 96, weight: 800, display: true, color: th.blue, align: "center", alpha: aw, spacing: 6 });
  },

  // ------------------------------------------------------------------------------------------
  overview(ctx, t, env) {
    const { th, txt, P, rtl } = env;
    const s = T(env, 16.5);
    const M = P ? { x: 160, y: 190, s: 760 } : { x: 120, y: 120, s: 700 };
    const aMap = prog(t, s(0.2), s(1.6), easeOut);
    cityMap(ctx, th, M, t, aMap);
    const zr = M.s * 0.3;
    const zc = [[0.27, 0.27], [0.73, 0.27], [0.27, 0.73], [0.73, 0.73]].map(([u, v]) => [M.x + u * M.s, M.y + v * M.s]);
    zc.forEach(([x, y], i) => {
      const a = clamp(prog(t, s(1.8) + i * s(0.45), s(2.5) + i * s(0.45), easeBack));
      zone(ctx, th, x, y, zr * a, a);
      zoneIcons(ctx, th, x, y, a, t, i === 0 ? prog(t, s(4.4), s(7.8)) : 0);
    });
    pill(ctx, txt.zone, zc[0][0], zc[0][1] - zr - 10, th, { size: 26, alpha: window_(t, s(3.0), s(16.5), 0.4), color: th.blue, stroke: rgba(th.blue, 0.5) });
    // what one zone holds
    const parts = txt.parts || [];
    const Pc = P ? { x: 80, y: 990, w: 920, h: 110 } : { x: 900, y: 150, w: 460, h: 300 };
    const aP = prog(t, s(4.2), s(4.8), easeOut);
    card(ctx, th, Pc.x, Pc.y, Pc.w, Pc.h, { alpha: aP, r: 20 });
    parts.forEach((name, i) => {
      const ai = prog(t, s(4.6) + i * s(1.0), s(5.1) + i * s(1.0), easeOut);
      const [ix, iy] = P ? [Pc.x + 70 + i * 305, Pc.y + Pc.h / 2] : [Pc.x + 60, Pc.y + 60 + i * 90];
      partIcon(ctx, th, i, ix, iy, ai, t);
      if (P) text(ctx, name, ix + 46, iy + 10, { size: 26, weight: 600, color: th.ink, alpha: ai, maxWidth: 210 });
      else text(ctx, name, ix + 56, iy + 11, { size: 32, weight: 600, color: th.ink, alpha: ai, maxWidth: 360 });
    });
    if (!P) bezPath(ctx, [zc[1][0] + 30, zc[1][1] - 40], [860, 200], [Pc.x, Pc.y + 90], aP, rgba(th.blue, 0.4), 3, [6, 8]);
    // broker and cloud
    const Bk = P ? [300, 1240] : [1120, 620];
    const Cl = P ? [790, 1225] : [1640, 560];
    const aB = prog(t, s(8.2), s(9.0), easeBack);
    const kl = prog(t, s(8.6), s(10.0));
    zc.forEach(([x, y], i) => {
      bezPath(ctx, [x, y], [(x + Bk[0]) / 2, (y + Bk[1]) / 2 + 40], Bk, kl, rgba(th.ink2, 0.35), 2.5, [6, 8]);
      if (kl >= 1) {
        const k = (t * 0.45 + i * 0.27) % 1;
        const p = bez([x, y], [(x + Bk[0]) / 2, (y + Bk[1]) / 2 + 40], Bk, k);
        packet(ctx, p[0], p[1], 10, th.ink2, Math.sin(Math.PI * k) * prog(t, s(10.0), s(10.5)));
      }
    });
    brokerBox(ctx, th, Bk[0], Bk[1], txt.broker, txt.broker_sub, clamp(aB));
    const aC = clamp(prog(t, s(10.4), s(11.2), easeBack));
    const kw = prog(t, s(10.8), s(11.8));
    if (kw > 0) {
      ctx.save();
      ctx.strokeStyle = th.violet;
      ctx.lineWidth = 5;
      ctx.lineCap = "round";
      ctx.beginPath();
      const bx0 = Bk[0] + Math.max(220, measure(ctx, txt.broker, 28, 700) + 110) / 2;
      ctx.moveTo(bx0, Bk[1]);
      ctx.lineTo(lerp(bx0, Cl[0] - 110, kw), lerp(Bk[1], Cl[1] + 10, kw));
      ctx.stroke();
      ctx.restore();
      text(ctx, txt.wan, (Bk[0] + Cl[0]) / 2 + 10, (Bk[1] + Cl[1]) / 2 - 22, { size: 24, weight: 600, color: th.violet, align: "center", alpha: prog(t, s(11.2), s(11.8)) });
    }
    cloud(ctx, th, Cl[0], Cl[1], P ? 0.55 : 0.75, aC);
    text(ctx, txt.cloud, Cl[0], Cl[1] + (P ? 95 : 125), { size: 32, weight: 700, color: th.ink, align: "center", alpha: aC });
    // the three steps
    const steps = txt.steps || [];
    steps.forEach((name, i) => {
      const a = prog(t, s(12.4) + i * s(0.55), s(13.0) + i * s(0.55), easeOut);
      if (a <= 0) return;
      const b = P ? { x: 80, y: 1350 + i * 100, w: 920, h: 82 } : { x: 120 + i * 573, y: 880, w: 533, h: 110 };
      const col = [th.amber, th.cyan, th.blue][i];
      const dy = (1 - a) * 30;
      card(ctx, th, b.x, b.y + dy, b.w, b.h, { alpha: a, r: 18, stroke: rgba(col, 0.6), lw: 3 });
      const nx = rtl ? b.x + b.w - 52 : b.x + 52;
      ctx.save();
      ctx.globalAlpha *= a;
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(nx, b.y + dy + b.h / 2, 26, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      text(ctx, String(i + 1), nx, b.y + dy + b.h / 2 + 1, { size: 30, weight: 800, color: "#ffffff", align: "center", baseline: "middle", alpha: a });
      text(ctx, name, rtl ? nx - 46 : nx + 46, b.y + dy + b.h / 2 + 1, { size: P ? 32 : 30, weight: 700, color: th.ink, align: rtl ? "right" : "left", baseline: "middle", alpha: a, maxWidth: b.w - 130 });
    });
  },

  // ------------------------------------------------------------------------------------------
  offline(ctx, t, env) {
    const { th, txt, P } = env;
    const s = T(env, 13);
    stepLabel(ctx, env, txt.step, prog(t, s(0.1), s(0.6)));
    const aW = prog(t, s(0.3), s(1.0), easeOut);
    const wb = P ? { x: 140, y: 270, w: 800, h: 280 } : { x: 110, y: 380, w: 480, h: 300 };
    card(ctx, th, wb.x, wb.y, wb.w, wb.h, { alpha: aW, r: 22, fill: th.bg2 });
    ctx.save();
    roundRect(ctx, wb.x, wb.y, wb.w, wb.h, 22);
    ctx.clip();
    const ry = wb.y + wb.h * 0.42;
    road(ctx, th, ry, ry + 70, t, 0, wb.x, wb.x + wb.w, aW);
    const r = rng(3);
    for (let i = 0; i < (P ? 7 : 5); i++) {
      const x = wb.x + ((r() * 900 + t * (80 + r() * 60)) % (wb.w + 80)) - 40;
      car(ctx, th, x, ry + 16 + (i % 2) * 38, 0.55, { alpha: aW, lights: false, body: CAR_COLORS[i] });
    }
    for (let i = 0; i < (P ? 20 : 12); i++) {
      const x = wb.x + 30 + i * 37, k = (t * 1.3 + i * 0.37) % 1;
      packet(ctx, x, ry - 50 - k * 30, 12, th.blue, aW * (1 - k));
    }
    ctx.restore();
    text(ctx, txt.window, wb.x + wb.w / 2, wb.y + wb.h + 46, { size: 28, weight: 500, color: th.muted, align: "center", alpha: aW });
    const aA = prog(t, s(1.0), s(1.6), easeOut);
    if (P) arrow(ctx, 540, wb.y + wb.h + 80, 540, wb.y + wb.h + 160, th.amber, aA);
    else arrow(ctx, wb.x + wb.w + 30, wb.y + wb.h / 2, 790, wb.y + wb.h / 2, th.amber, aA);
    const pb = P ? { x: 190, y: 760, w: 800, h: 620 } : { x: 860, y: 200, w: 900, h: 680 };
    const aP = prog(t, s(1.0), s(1.8), easeOut);
    axes(ctx, th, pb, txt.x_axis, txt.y_axis, txt.better, aP);
    const front = (u) => 0.08 + 0.82 * Math.pow(1 - u, 2.6);
    const rp = rng(17);
    const pts = Array.from({ length: 40 }, () => ({ x: 0.3 + rp() * 0.68, y: 0.35 + rp() * 0.6, u: 0.04 + rp() * 0.92, n1: rp(), n2: rp() }));
    const gens = 6;
    const gk = prog(t, s(1.8), s(8.2), linear) * gens;
    const g = Math.floor(gk), gf = easeInOut(gk - g);
    const posAt = (p, gi) => {
      const c = 1 - Math.pow(0.55, gi);
      const noise = Math.pow(0.55, gi) * 0.25;
      return [lerp(p.x, p.u, c) + (p.n1 - 0.5) * noise, lerp(p.y, front(p.u), c) + (p.n2 - 0.5) * noise];
    };
    pts.forEach((p) => {
      const a0 = posAt(p, g), a1 = posAt(p, Math.min(g + 1, gens));
      const x = lerp(a0[0], a1[0], gf), y = lerp(a0[1], a1[1], gf);
      const onFront = Math.abs(y - front(x)) < 0.05;
      ctx.save();
      ctx.globalAlpha *= aP;
      ctx.fillStyle = onFront ? th.amber : rgba(th.grey, 0.9);
      ctx.beginPath();
      ctx.arc(pb.x + clamp(x) * pb.w, pb.y + pb.h - clamp(y) * pb.h, 9, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    });
    text(ctx, `${txt.generation} ${Math.min(gens, g + 1)}`, pb.x + pb.w, pb.y - 24, { size: 26, weight: 600, color: th.muted, align: "right", alpha: aP * (1 - prog(t, s(8.4), s(8.8))) });
    const kf = prog(t, s(8.2), s(9.4));
    if (kf > 0) {
      ctx.save();
      ctx.strokeStyle = th.amber;
      ctx.lineWidth = 4;
      ctx.beginPath();
      for (let i = 0; i <= 100 * kf; i++) {
        const u = 0.04 + (0.92 * i) / 100;
        const x = pb.x + u * pb.w, y = pb.y + pb.h - front(u) * pb.h;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    }
    const ku = 0.3;
    const kx = pb.x + ku * pb.w, ky = pb.y + pb.h - front(ku) * pb.h;
    const ak = clamp(prog(t, s(9.4), s(10.0), easeBack));
    if (ak > 0) {
      const pulse = 1 + 0.12 * Math.sin(t * 6);
      ctx.save();
      ctx.strokeStyle = th.amber;
      ctx.lineWidth = 5;
      ctx.beginPath();
      ctx.arc(kx, ky, 28 * ak * pulse, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = th.ink;
      ctx.beginPath();
      ctx.arc(kx, ky, 11, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      const lx = kx + (P ? 230 : 250), ly = ky - 90;
      bezPath(ctx, [kx + 30, ky - 25], [kx + 80, ly], [lx - 120, ly], ak, th.amber, 3);
      pill(ctx, txt.knee, lx, ly, th, { size: 30, color: "#ffffff", fill: th.amber, stroke: null, alpha: ak });
    }
  },

  // ------------------------------------------------------------------------------------------
  learn(ctx, t, env) {
    const { th, txt, P } = env;
    const s = T(env, 12.5);
    stepLabel(ctx, env, txt.step, prog(t, s(0.1), s(0.6)));
    const n = 6;
    const C = P ? { x: 330, y: 260, dx: 16, dy: 30 } : { x: 230, y: 330, dx: 16, dy: 34 };
    for (let i = 0; i < n; i++) {
      const a = clamp(prog(t, s(0.4) + i * s(0.25), s(0.9) + i * s(0.25), easeBack));
      if (a > 0) demoCard(ctx, th, C.x + i * C.dx, C.y + i * C.dy, a, i, i === n - 1 ? txt : null);
    }
    const lab = P ? [540, 640] : [400, 820];
    text(ctx, txt.demos, lab[0], lab[1], { size: 36, weight: 700, color: th.amber, align: "center", alpha: prog(t, s(1.0), s(1.6), easeOut), maxWidth: P ? 960 : 600 });
    const flow = window_(t, s(2.6), s(9.4), 0.5);
    const NW = P ? { x: 540, y: 980, w: 560, h: 320 } : { x: 1400, y: 500, w: 480, h: 400 };
    if (t >= s(2.6)) {
      for (let i = 0; i < 30; i++) {
        const k = ((t - s(2.6)) * 0.6 * (12.5 / env.dur) + i / 30) % 1;
        const p = P
          ? bez([300 + (i % 6) * 90, 690], [200 + (i % 4) * 220, 760], [NW.x - NW.w / 2 + (i % 5) * 140, NW.y - NW.h / 2], k)
          : bez([620, 470 + (i % 6) * 30], [880, 300 + (i % 4) * 120], [1130, 400 + (i % 5) * 70], k);
        packet(ctx, p[0], p[1], 14, mix(th.amber, th.cyan, k), flow * Math.sin(Math.PI * k));
      }
    }
    network(ctx, th, NW.x, NW.y, NW.w, NW.h, prog(t, s(2.8), s(8.8), linear), prog(t, s(1.6), s(2.4), easeOut), th.cyan, t);
    const bw = P ? 600 : 480, bx = P ? 240 : 1160, by = P ? 1240 : 790;
    const aB = prog(t, s(2.4), s(3.0));
    text(ctx, txt.skill, bx, by - 18, { size: 26, weight: 600, color: th.muted, alpha: aB });
    ctx.save();
    ctx.globalAlpha *= aB;
    roundRect(ctx, bx, by, bw, 22, 11);
    ctx.fillStyle = th.track;
    ctx.fill();
    roundRect(ctx, bx, by, bw * 0.9 * prog(t, s(2.8), s(9.0), easeOut), 22, 11);
    ctx.fillStyle = th.cyan;
    ctx.fill();
    ctx.restore();
    const ar = clamp(prog(t, s(9.4), s(10.0), easeBack));
    if (ar > 0) {
      badge(ctx, bx + 24, by + 90, 26, true, th.green, ar);
      text(ctx, txt.ready, bx + 66, by + 101, { size: 34, weight: 700, color: th.ink, alpha: ar, maxWidth: P ? 700 : 620 });
    }
  },

  // ------------------------------------------------------------------------------------------
  sort(ctx, t, env) {
    const { th, txt, P } = env;
    const s = T(env, 13);
    stepLabel(ctx, env, txt.step, prog(t, s(0.1), s(0.6)));
    const G = P
      ? { y: 980, gx: 330, ag: [850, 980], cl: [720, 500], clS: 0.75, ruleW: 420, ex: [[540, 1330], [540, 1440]] }
      : { y: 600, gx: 760, ag: [1460, 600], cl: [1180, 230], clS: 0.75, ruleW: 560, ex: [[520, 930], [1360, 930]] };
    const aC = prog(t, s(0.2), s(0.9), easeOut);
    ctx.save();
    ctx.globalAlpha *= aC;
    ctx.fillStyle = th.track;
    roundRect(ctx, -20, G.y - 26, G.gx - 70, 52, 26);
    ctx.fill();
    ctx.restore();
    const aG = clamp(prog(t, s(0.6), s(1.3), easeBack));
    const tilt = prog(t, s(4.6), s(5.1), easeOut) * (1 - prog(t, s(6.4), s(7.0)));
    gate(ctx, th, G.gx, G.y, aG, tilt);
    textBlock(ctx, txt.rule, G.gx, G.y + 135, G.ruleW, { size: 28, weight: 700, color: th.ink, align: "center", alpha: aG });
    const aA = clamp(prog(t, s(1.3), s(2.0), easeBack));
    brain(ctx, th, G.ag[0], G.ag[1], 72 * aA, aA, t);
    text(ctx, txt.agent, G.ag[0], G.ag[1] + 118, { size: 32, weight: 700, color: th.cyan, align: "center", alpha: aA });
    const aCl = clamp(prog(t, s(5.4), s(6.2), easeBack));
    cloud(ctx, th, G.cl[0], G.cl[1], G.clS * lerp(0.6, 1, aCl), aCl);
    // pebbles: a steady stream through the gate to the agent (paused while the boulder is checked)
    const times = [];
    for (let k = s(1.6); k < env.dur; k += s(0.55)) if (k < s(3.4) || k > s(7.4)) times.push(k);
    times.forEach((t0) => {
      const k1 = prog(t, t0, t0 + s(0.9), linear);
      const k2 = prog(t, t0 + s(0.9), t0 + s(1.8), easeInOut);
      if (k1 <= 0 || k2 >= 1) return;
      const x = k2 > 0 ? lerp(G.gx + 100, G.ag[0] - 80, k2) : lerp(-30, G.gx - 100, k1);
      packet(ctx, x, G.y, 22, th.blue);
    });
    // the boulder: rolls in, the balance tips, it goes up to the cloud
    const kb1 = prog(t, s(3.4), s(4.6), easeOut);
    const kb2 = prog(t, s(6.0), s(7.4), easeInOut);
    if (kb1 > 0 && kb2 < 1) {
      const p = kb2 > 0
        ? bez([G.gx - 140, G.y], P ? [G.gx, 560] : [900, 300], [G.cl[0] - 100, G.cl[1] + 30], kb2)
        : [lerp(-60, G.gx - 140, kb1), G.y - 6 + Math.sin(t * 20) * 2 * (1 - kb1)];
      boulder(ctx, th, p[0], p[1], 40);
    }
    const pB = P ? [470, 690] : [930, 360];
    pill(ctx, txt.boulder, pB[0], pB[1], th, { size: 30, color: th.ink, alpha: window_(t, s(6.0), s(13), 0.4), stroke: rgba(th.violet, 0.6) });
    const pP = P ? [600, 880] : [1110, 520];
    pill(ctx, txt.pebble, pP[0], pP[1], th, { size: 30, color: th.ink, alpha: window_(t, s(8.0), s(13), 0.4), stroke: rgba(th.blue, 0.6) });
    [[txt.ex_pebble, false], [txt.ex_boulder, true]].forEach(([str, big], i) => {
      const a = prog(t, s(9.0) + i * s(0.6), s(9.6) + i * s(0.6), easeOut);
      if (a <= 0 || !str) return;
      const [x, y] = G.ex[i];
      const w = measure(ctx, str, 28, 600) + 110;
      card(ctx, th, x - w / 2, y - 38, w, 76, { alpha: a, r: 38 });
      if (big) boulder(ctx, th, x - w / 2 + 44, y, 18, a);
      else packet(ctx, x - w / 2 + 44, y, 20, th.blue, a);
      text(ctx, str, x - w / 2 + 80, y + 2, { size: 28, weight: 600, color: th.ink, baseline: "middle", alpha: a });
    });
  },

  // ------------------------------------------------------------------------------------------
  decide(ctx, t, env) {
    const { th, txt, P, rtl } = env;
    const s = T(env, 20);
    stepLabel(ctx, env, txt.title, prog(t, s(0.1), s(0.6)));
    // what the agent sees
    const Pn = P ? { x: 60, y: 240, w: 960, h: 440 } : { x: 96, y: 170, w: 560, h: 700 };
    const aP = prog(t, s(0.4), s(1.2), easeOut);
    card(ctx, th, Pn.x, Pn.y, Pn.w, Pn.h, { alpha: aP, r: 24 });
    text(ctx, txt.inputs, Pn.x + Pn.w / 2, Pn.y + (P ? 66 : 78), { size: P ? 50 : 54, weight: 800, display: true, color: th.ink, align: "center", alpha: prog(t, s(0.8), s(1.4), easeOut) });
    const groups = txt.groups || [];
    const counts = (txt.counts || []).map(Number);
    const colors = [th.blue, th.amber, th.green, th.violet];
    const rowH = P ? 86 : 130, top = Pn.y + (P ? 110 : 140);
    groups.forEach((g, i) => {
      const a = prog(t, s(1.0) + i * s(1.1), s(1.6) + i * s(1.1), easeOut);
      if (a <= 0) return;
      const y = top + i * rowH;
      const lx = rtl ? Pn.x + Pn.w - 36 : Pn.x + 36;
      const nBars = Math.min(counts[i] || 1, 18);
      if (P) {
        text(ctx, g, lx, y + 30, { size: 26, weight: 600, color: th.ink, align: rtl ? "right" : "left", alpha: a, maxWidth: 470 });
        bars(ctx, th, rtl ? Pn.x + 110 : Pn.x + 520, y + 4, 300, 40, nBars, colors[i], a, t, i);
        pill(ctx, String(counts[i] ?? ""), rtl ? Pn.x + 60 : Pn.x + Pn.w - 60, y + 24, th, { size: 22, alpha: a, color: colors[i], padX: 14, shadow: false });
      } else {
        text(ctx, g, lx, y + 26, { size: 26, weight: 600, color: th.ink, align: rtl ? "right" : "left", alpha: a, maxWidth: 400 });
        pill(ctx, String(counts[i] ?? ""), rtl ? Pn.x + 60 : Pn.x + Pn.w - 60, y + 18, th, { size: 22, alpha: a, color: colors[i], padX: 14, shadow: false });
        bars(ctx, th, Pn.x + 36, y + 48, Pn.w - 72, 56, nBars, colors[i], a, t, i);
      }
    });
    // into the agent
    const B = P ? [540, 830] : [900, 520];
    const aB = clamp(prog(t, s(4.6), s(5.3), easeBack));
    const flow = window_(t, s(5.0), s(7.4), 0.4);
    if (t >= s(5.0)) {
      for (let i = 0; i < 18; i++) {
        const k = ((t - s(5.0)) * 0.9 * (20 / env.dur) + i / 18) % 1;
        const p = P
          ? bez([Pn.x + 100 + (i % 6) * 160, Pn.y + Pn.h], [540, Pn.y + Pn.h + 40], [B[0], B[1] - 90], k)
          : bez([Pn.x + Pn.w, Pn.y + 150 + (i % 6) * 90], [760, B[1]], [B[0] - 100, B[1]], k);
        packet(ctx, p[0], p[1], 10, colors[i % 4], flow * Math.sin(Math.PI * k));
      }
    }
    brain(ctx, th, B[0], B[1], (P ? 105 : 115) * aB, aB, t);
    text(ctx, txt.agent, B[0], B[1] + (P ? 150 : 160), { size: 30, weight: 700, color: th.cyan, align: "center", alpha: aB * (1 - prog(t, s(15.6), s(16.2))) });
    // the six options
    const opts = txt.options || [];
    const masked = new Set(txt.masked || []);
    const pick = txt.pick ?? 0;
    const cw = P ? 290 : 280, ch = P ? 140 : 150;
    const cellC = (i) => (P ? [210 + (i % 3) * 330, 1100 + Math.floor(i / 3) * 175] : [1180 + (i % 2) * 320, 260 + Math.floor(i / 2) * 200]);
    const scan = prog(t, s(10.0), s(12.4), linear);
    const chosen = prog(t, s(12.5), s(13.0));
    let mi = 0;
    opts.forEach((name, i) => {
      const a = clamp(prog(t, s(6.4) + i * s(0.15), s(6.9) + i * s(0.15), easeBack));
      const isM = masked.has(i);
      const reason = isM ? (txt.reasons || [])[mi] : null;
      const m = isM ? prog(t, s(8.0) + mi * s(0.5), s(8.5) + mi * s(0.5)) : 0;
      if (isM) mi++;
      if (a <= 0) return;
      const [cx, cy] = cellC(i);
      const pk = i === pick ? chosen : 0;
      const scanning = scan > 0 && scan < 1 && Math.abs(scan * opts.length - i - 0.5) < 0.6 && !isM;
      ctx.save();
      ctx.translate(cx, cy);
      const sc = lerp(0.8, 1, a) * (1 + 0.06 * pk);
      ctx.scale(sc, sc);
      card(ctx, th, -cw / 2, -ch / 2, cw, ch, {
        alpha: a * (1 - 0.5 * m), r: 18, lw: pk > 0 || scanning ? 4 : 2,
        fill: pk > 0 ? mix(th.bg, th.green, 0.1 * pk) : th.bg,
        stroke: pk > 0 ? th.green : scanning ? th.cyan : th.line, dash: m > 0 ? [8, 8] : null,
      });
      ctx.restore();
      const ic = i === 0 ? "here" : i === opts.length - 1 ? "cloud" : "zone";
      optionIcon(ctx, th, ic, cx, cy - 30, a * (1 - 0.5 * m));
      text(ctx, name, cx, cy + 20, { size: 28, weight: 700, color: th.ink, align: "center", alpha: a * (1 - 0.5 * m), maxWidth: cw - 30 });
      if (!isM) {
        const val = [0.55, 0, 0.92, 0.48, 0, 0.36][i % 6];
        const bk = prog(t, s(10.0) + i * s(0.3), s(10.6) + i * s(0.3), easeOut);
        ctx.save();
        ctx.globalAlpha *= a;
        roundRect(ctx, cx - cw / 2 + 28, cy + ch / 2 - 34, cw - 56, 12, 6);
        ctx.fillStyle = th.track;
        ctx.fill();
        roundRect(ctx, cx - cw / 2 + 28, cy + ch / 2 - 34, (cw - 56) * val * bk, 12, 6);
        ctx.fillStyle = i === pick ? th.green : th.cyan;
        ctx.fill();
        ctx.restore();
      } else if (m > 0) {
        cross(ctx, cx, cy - 36, 18 * m, th.red, m);
        text(ctx, reason, cx, cy + ch / 2 - 22, { size: 24, weight: 700, color: th.red, align: "center", alpha: m });
      }
      if (pk > 0) pill(ctx, txt.best, cx, cy - ch / 2 - 6, th, { size: 22, color: "#ffffff", fill: th.green, stroke: null, alpha: pk, padX: 16 });
      if (scanning) {
        ctx.save();
        ctx.strokeStyle = rgba(th.cyan, 0.5);
        ctx.lineWidth = 3;
        ctx.setLineDash([6, 8]);
        ctx.beginPath();
        ctx.moveTo(B[0], B[1]);
        ctx.lineTo(cx, cy);
        ctx.stroke();
        ctx.restore();
      }
    });
    // the task goes to the chosen option, its result comes back as a lesson
    const PC = cellC(pick);
    const kgo = prog(t, s(13.2), s(14.4), easeInOut);
    if (kgo > 0 && kgo < 1) {
      const p = bez(B, [(B[0] + PC[0]) / 2, Math.min(B[1], PC[1]) - 120], PC, kgo);
      packet(ctx, p[0], p[1], 26, th.blue);
    }
    const kback = prog(t, s(15.2), s(16.4), easeInOut);
    if (kback > 0 && kback < 1) {
      const p = bez(PC, [(B[0] + PC[0]) / 2, Math.max(B[1], PC[1]) + 120], B, kback);
      packet(ctx, p[0], p[1], 24, th.green);
    }
    const al = prog(t, s(16.2), s(17.0), easeOut);
    if (al > 0) {
      const R = (P ? 105 : 115) + 22;
      ctx.save();
      ctx.globalAlpha *= al;
      ctx.strokeStyle = th.green;
      ctx.lineWidth = 6;
      const a0 = t * 2.4;
      ctx.beginPath();
      ctx.arc(B[0], B[1], R, a0, a0 + Math.PI * 1.5);
      ctx.stroke();
      ctx.fillStyle = th.green;
      ctx.beginPath();
      ctx.arc(B[0] + R * Math.cos(a0 + Math.PI * 1.5), B[1] + R * Math.sin(a0 + Math.PI * 1.5), 10, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      const lp = P ? [540, 1470] : [B[0] - 90, B[1] + 190];
      pill(ctx, txt.learning, lp[0], lp[1], th, { size: P ? 32 : 30, color: th.ink, fill: mix(th.bg, th.green, 0.1), stroke: rgba(th.green, 0.6), alpha: al });
    }
  },

  // ------------------------------------------------------------------------------------------
  follow(ctx, t, env) {
    const { th, txt, P } = env;
    const s = T(env, 16);
    const G = P
      ? { y0: 1300, A: 300, B: 780, zr: 260, srvY: 900, bk: [540, 560], c0: 60, c1: 960, brainA: [430, 990] }
      : { y0: 760, A: 620, B: 1300, zr: 330, srvY: 420, bk: [960, 150], c0: 300, c1: 1460, brainA: [770, 510] };
    const a0 = prog(t, s(0.2), s(1.0), easeOut);
    const cy = G.y0 + 50;
    road(ctx, th, G.y0, G.y0 + 100, t, 0, 0, 99999, a0);
    zone(ctx, th, G.A, cy, G.zr * a0, a0);
    zone(ctx, th, G.B, cy, G.zr * a0, a0, th.cyan);
    tower(ctx, th, G.A, G.y0 - 8, 0.8, t, a0);
    tower(ctx, th, G.B, G.y0 - 8, 0.8, t, a0, th.cyan);
    const busyB = prog(t, s(8.6), s(11.2), linear);
    server(ctx, th, G.A - 60, G.srvY, 120, 170, 3, 1, { alpha: a0 });
    server(ctx, th, G.B - 60, G.srvY, 120, 170, 3, busyB, { alpha: a0, color: th.cyan });
    brain(ctx, th, G.brainA[0], G.brainA[1], 40 * a0, a0, t);
    text(ctx, txt.zone_a, G.A, cy + G.zr * 0.62, { size: 30, weight: 700, color: th.blue, align: "center", alpha: a0 });
    text(ctx, txt.zone_b, G.B, cy + G.zr * 0.62, { size: 30, weight: 700, color: th.cyan, align: "center", alpha: a0 });
    brokerBox(ctx, th, G.bk[0], G.bk[1], txt.broker, "MQTT", clamp(prog(t, s(0.6), s(1.4), easeBack)));
    // the car drives through both zones
    const carAt = (tt) => lerp(G.c0, G.c1, prog(tt, s(0.6), s(14.2), linear));
    const carX = carAt(t);
    const got = prog(t, s(14.4), s(14.8));
    car(ctx, th, carX, cy, 1.3, { ring: got > 0 ? rgba(th.green, got) : null, lights: false });
    // GPS pings to the zone that owns the task
    const aG = window_(t, s(1.4), s(6.6), 0.4);
    if (aG > 0) {
      const k = (t * 1.6) % 1;
      ctx.save();
      ctx.strokeStyle = rgba(th.blue, (1 - k) * 0.7 * aG);
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(carX, cy, 30 + k * 60, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
      bezPath(ctx, [carX, cy - 20], [(carX + G.A) / 2, G.y0 - 140], [G.A, G.y0 - 136], 1, rgba(th.blue, 0.5), 2.5, [5, 7], aG);
      pill(ctx, txt.gps, P ? G.A : G.A - 120, P ? cy + G.zr * 0.62 + 70 : cy + 120, th, { size: 24, color: th.ink, alpha: aG });
    }
    // the prediction: when the car leaves zone A and where it goes next
    const aPr = window_(t, s(3.8), s(9.4), 0.4);
    if (aPr > 0) {
      const edge = G.A + G.zr;
      const k = prog(t, s(3.8), s(4.8), easeOut);
      ctx.save();
      ctx.globalAlpha *= aPr;
      ctx.strokeStyle = th.amber;
      ctx.lineWidth = 4;
      ctx.setLineDash([12, 10]);
      ctx.beginPath();
      ctx.moveTo(carX + 60, cy);
      ctx.lineTo(lerp(carX + 60, edge, k), cy);
      ctx.stroke();
      ctx.restore();
      packet(ctx, edge, cy, 14, th.amber, aPr * k);
      pill(ctx, txt.predict, P ? 540 : edge, G.y0 - (P ? 170 : 50), th, { size: 26, color: th.ink, stroke: rgba(th.amber, 0.7), alpha: aPr * k });
    }
    // the task is sent ahead, to zone B
    const kt1 = prog(t, s(6.2), s(7.0), easeInOut);
    const kt2 = prog(t, s(7.2), s(8.6), easeInOut);
    if (kt1 > 0 && kt2 < 1) {
      const startX = carAt(s(6.2));
      const p = kt2 > 0
        ? bez(G.brainA, [(G.brainA[0] + G.B) / 2, G.srvY - 160], [G.B, G.srvY + 30], kt2)
        : bez([startX, cy - 20], [startX, G.brainA[1]], G.brainA, kt1);
      packet(ctx, p[0], p[1], 24, th.blue);
    }
    pill(ctx, txt.placed, G.B, G.srvY - 50, th, { size: 26, color: th.ink, stroke: rgba(th.cyan, 0.7), alpha: window_(t, s(7.6), s(11.6), 0.4) });
    // the result: published once, the broker brings it to the car
    const kr1 = prog(t, s(11.4), s(12.6), easeInOut);
    const kr2 = prog(t, s(12.7), s(14.4), easeInOut);
    if (kr1 > 0 && kr2 < 1) {
      const p = kr2 > 0
        ? bez(G.bk, [G.c1 - 60, G.bk[1] + 60], [carAt(s(14.4)), cy - 20], kr2)
        : bez([G.B, G.srvY], [G.B, G.bk[1] + 40], G.bk, kr1);
      packet(ctx, p[0], p[1], 26, th.green);
    }
    const aRes = window_(t, s(12.0), s(16), 0.4);
    if (aRes > 0) pill(ctx, txt.result, G.bk[0], G.bk[1] + (P ? 110 : 100), th, { size: P ? 26 : 28, color: th.ink, stroke: rgba(th.green, 0.7), fill: mix(th.bg, th.green, 0.08), alpha: aRes });
  },

  // ------------------------------------------------------------------------------------------
  footage(ctx, t, env) {
    const { th, txt, footage, geo, P, cfg } = env;
    const s = T(env, 13);
    const a = prog(t, 0, s(0.9), easeOut);
    const hi = cfg.assets;
    const hiA = (span) => (span ? window_(t, span[0] * env.dur, span[1] * env.dur, 0.35) : 0);
    const vw = geo ? geo.viewport[0] : 1600, vh = geo ? geo.viewport[1] : 900;
    const sx = footage ? footage.width / vw : 1;
    const panes = geo ? geo.panes : [];
    const statBox = (pane, k) => (pane && pane.stats ? pane.stats[k] : null);
    if (!P) {
      const fw = 1500, fh = Math.round((fw * vh) / vw);
      const x = (env.W - fw) / 2, y = 180;
      ctx.save();
      ctx.translate(env.W / 2, y + fh / 2);
      const sc = lerp(0.94, 1, a);
      ctx.scale(sc, sc);
      ctx.translate(-env.W / 2, -(y + fh / 2));
      card(ctx, th, x - 2, y - 46, fw + 4, fh + 48, { r: 18, fill: th.bg2 });
      ["#ef4444", "#f59e0b", "#22c55e"].forEach((c, i) => {
        ctx.fillStyle = c;
        ctx.beginPath();
        ctx.arc(x + 26 + i * 26, y - 23, 7, 0, Math.PI * 2);
        ctx.fill();
      });
      const site = (cfg.links.find((l) => l.key === "website") || {}).url || "";
      text(ctx, site, x + fw / 2, y - 16, { size: 20, weight: 500, color: th.muted, align: "center" });
      ctx.save();
      roundRect(ctx, x, y, fw, fh, 4);
      ctx.clip();
      if (footage) ctx.drawImage(footage, x, y, fw, fh);
      ctx.restore();
      const k = fw / vw;
      const mark = (box, col, label, alpha) => {
        if (!box || alpha <= 0) return;
        const [x0, y0, x1, y1] = box;
        ctx.save();
        ctx.globalAlpha *= alpha;
        ctx.strokeStyle = col;
        ctx.lineWidth = 4;
        roundRect(ctx, x + x0 * k - 8, y + y0 * k - 6, (x1 - x0) * k + 16, (y1 - y0) * k + 12, 10);
        ctx.stroke();
        ctx.restore();
        pill(ctx, label, x + ((x0 + x1) / 2) * k, y + y1 * k + 46, th, { size: 26, color: "#ffffff", fill: col, stroke: null, alpha });
      };
      mark(statBox(panes[1], "dropped"), th.red, txt.greedy_drops, hiA(hi.greedy_drops));
      mark(statBox(panes[0], "onTime"), th.green, txt.pcnme_steady, hiA(hi.pcnme_steady));
      ctx.restore();
      caption(ctx, env, txt.caption, prog(t, s(0.6), s(1.3), easeOut), 100, 40);
      return;
    }
    // phone: the two panes stacked, each with its live figures on top and its city below
    caption(ctx, env, txt.caption, prog(t, s(0.6), s(1.3), easeOut), 170, 44);
    const marks = [[txt.pcnme_steady, th.green, "onTime", hi.pcnme_steady], [txt.greedy_drops, th.red, "dropped", hi.greedy_drops]];
    panes.slice(0, 2).forEach((pane, i) => {
      const ai = prog(t, s(0.2) + i * s(0.3), s(1.0) + i * s(0.3), easeOut);
      const y0 = 250 + i * 690;
      const dy = (1 - ai) * 30;
      card(ctx, th, 60, y0 + dy, 960, 660, { alpha: ai, r: 24 });
      const [label, col, key, span] = marks[i];
      text(ctx, pane.title, 100, y0 + 88 + dy, { size: 46, weight: 800, display: true, color: i === 0 ? th.blue : th.ink2, alpha: ai });
      if (!footage) return;
      ctx.save();
      ctx.globalAlpha *= ai;
      const st = pane.stats || {};
      const s0 = st.onTime, s1 = st.dropped;
      if (s0 && s1) {
        // its live "on time" and "dropped" figures, enlarged from the recording
        const src = [s0[0] - 6, s0[1] - 4, s1[2] + 6, s1[3] + 4];
        const kk = 128 / (src[3] - src[1]);
        const dw = (src[2] - src[0]) * kk, dh = (src[3] - src[1]) * kk;
        const dx = 1000 - 40 - dw, dyy = y0 + 18 + dy;
        ctx.drawImage(footage, src[0] * sx, src[1] * sx, (src[2] - src[0]) * sx, (src[3] - src[1]) * sx, dx, dyy, dw, dh);
        const al = hiA(span);
        if (al > 0) {
          const b = key === "onTime" ? s0 : s1;
          ctx.save();
          ctx.globalAlpha *= al;
          ctx.strokeStyle = col;
          ctx.lineWidth = 5;
          roundRect(ctx, dx + (b[0] - src[0]) * kk - 6, dyy - 4, (b[2] - b[0]) * kk + 12, dh + 8, 12);
          ctx.stroke();
          ctx.restore();
        }
      }
      const c = pane.city;
      const cw = c[2] - c[0], chh = c[3] - c[1];
      const kc = Math.min(900 / cw, 450 / chh);
      const dw = cw * kc, dh = chh * kc;
      ctx.drawImage(footage, c[0] * sx, c[1] * sx, cw * sx, chh * sx, 540 - dw / 2, y0 + 165 + dy, dw, dh);
      ctx.restore();
      pill(ctx, label, 540, y0 + 632 + dy, th, { size: 26, color: "#ffffff", fill: col, stroke: null, alpha: hiA(span) * ai });
    });
  },

  // ------------------------------------------------------------------------------------------
  results(ctx, t, env) {
    const { th, txt, cfg, L, P, rtl } = env;
    const s = T(env, 16);
    const rows = cfg.results.rows;
    const name = (r) => (L.results.methods || {})[r.key] || r.key;
    heading(ctx, env, txt.title, P ? 230 : 150, prog(t, s(0.2), s(0.9), easeOut), 64);
    text(ctx, txt.subtitle, env.W / 2, P ? 290 : 205, { size: 28, weight: 500, color: th.muted, align: "center", alpha: prog(t, s(0.5), s(1.1), easeOut) });
    const lo = 80, hi = 100;
    const G = P
      ? { x0: 90, wmax: 760, ys: [450, 620, 790], bh: 64, tickTop: 390, tickBot: 830, tickLab: 870 }
      : { x0: 560, wmax: 1040, ys: [340, 470, 600], bh: 76, tickTop: 270, tickBot: 650, tickLab: 690 };
    const aAx = prog(t, s(0.8), s(1.4));
    ctx.save();
    ctx.globalAlpha *= aAx;
    for (const v of [80, 85, 90, 95, 100]) {
      const x = G.x0 + ((v - lo) / (hi - lo)) * G.wmax;
      ctx.strokeStyle = th.grid;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x, G.tickTop);
      ctx.lineTo(x, G.tickBot);
      ctx.stroke();
      text(ctx, `${v} %`, x, G.tickLab, { size: 22, weight: 500, color: th.muted, align: "center" });
    }
    ctx.restore();
    rows.forEach((row, i) => {
      const t0 = s(1.2) + i * s(0.9);
      const k = prog(t, t0, t0 + s(1.6), easeOut);
      const col = row.highlight ? th.blue : th.grey;
      const y = G.ys[i];
      const aN = prog(t, t0 - s(0.2), t0 + s(0.3));
      if (P) text(ctx, name(row), G.x0, y - G.bh / 2 - 14, { size: 30, weight: row.highlight ? 800 : 600, color: row.highlight ? th.ink : th.ink2, alpha: aN, maxWidth: 900 });
      else text(ctx, name(row), G.x0 - 30, y + 12, { size: 34, weight: row.highlight ? 800 : 600, color: row.highlight ? th.ink : th.ink2, align: "right", alpha: aN, maxWidth: 470 });
      const v = lerp(lo, row.on_time, k);
      const w = ((v - lo) / (hi - lo)) * G.wmax;
      if (k > 0) {
        roundRect(ctx, G.x0, y - G.bh / 2, Math.max(w, 8), G.bh, 14);
        ctx.fillStyle = col;
        ctx.fill();
        text(ctx, `${v.toFixed(1)} %`, G.x0 + w + 18, y + 14, { size: P ? 36 : 40, weight: 800, display: true, color: row.highlight ? th.ink : th.ink2, alpha: clamp(k * 3) });
      }
    });
    text(ctx, txt.axis_note, G.x0, G.tickLab + 32, { size: 20, weight: 500, color: th.muted, alpha: aAx });
    // dropped tasks and energy, side by side for the same methods
    const aT = prog(t, s(8.4), s(9.2), easeOut);
    const T2 = P
      ? { head: 980, rows: [[txt.dropped, 1060, 1120], [txt.energy, 1220, 1280]], cols: [230, 540, 850] }
      : { head: 790, rows: [[txt.dropped, 870, 870], [txt.energy, 960, 960]], cols: [820, 1180, 1540] };
    rows.forEach((row, j) => text(ctx, name(row), T2.cols[j], T2.head, { size: 22, weight: 700, color: row.highlight ? th.blue : th.muted, align: "center", alpha: aT, maxWidth: P ? 290 : 330 }));
    T2.rows.forEach(([label, ly, vy], ri) => {
      const ar = prog(t, s(9.0) + ri * s(1.2), s(9.6) + ri * s(1.2), easeOut);
      if (P) text(ctx, label, rtl ? 990 : 90, ly, { size: 28, weight: 700, color: th.ink, align: rtl ? "right" : "left", alpha: ar });
      else text(ctx, label, 600, ly + 10, { size: 30, weight: 700, color: th.ink, align: "right", alpha: ar });
      rows.forEach((row, j) => {
        const v = ri === 0 ? `${row.dropped.toFixed(1)} %` : `${row.energy.toFixed(2)} J`;
        const aj = clamp(prog(t, s(9.2) + ri * s(1.2) + j * s(0.2), s(9.7) + ri * s(1.2) + j * s(0.2), easeBack));
        pill(ctx, v, T2.cols[j], vy, th, {
          size: 28, alpha: aj, color: row.highlight ? "#ffffff" : th.ink2, fill: row.highlight ? th.green : th.bg,
          stroke: row.highlight ? null : th.line, weight: 700,
        });
      });
    });
  },

  // ------------------------------------------------------------------------------------------
  coldstart(ctx, t, env) {
    const { th, txt, data, cfg, P, rtl } = env;
    const s = T(env, 12.5);
    heading(ctx, env, txt.title, P ? 230 : 140, prog(t, s(0.2), s(0.9), easeOut), P ? 58 : 56);
    const pb = P ? { x: 150, y: 360, w: 840, h: 720 } : { x: 300, y: 230, w: 1100, h: 600 };
    const lo = 75, hi = 100;
    const aAx = prog(t, s(0.5), s(1.2));
    ctx.save();
    ctx.globalAlpha *= aAx;
    for (const v of [75, 80, 85, 90, 95, 100]) {
      const y = pb.y + pb.h - ((v - lo) / (hi - lo)) * pb.h;
      ctx.strokeStyle = th.grid;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(pb.x, y);
      ctx.lineTo(pb.x + pb.w, y);
      ctx.stroke();
      text(ctx, `${v} %`, pb.x - 20, y + 8, { size: 22, weight: 500, color: th.muted, align: "right" });
    }
    ctx.restore();
    text(ctx, txt.y_axis, pb.x - 20, pb.y - 30, { size: 24, weight: 600, color: th.muted, align: "right", alpha: aAx });
    text(ctx, txt.x_axis, pb.x + pb.w, pb.y + pb.h + 50, { size: 24, weight: 600, color: th.muted, align: "right", alpha: aAx });
    text(ctx, txt.first, pb.x, pb.y + pb.h + 50, { size: 24, weight: 600, color: th.muted, alpha: aAx });
    text(ctx, txt.note, pb.x + pb.w / 2, pb.y + pb.h + (P ? 100 : 50), { size: 22, weight: 500, color: th.muted, align: "center", alpha: aAx });
    const tr = data.training;
    const series = [
      { key: "scratch", color: th.grey, label: txt.scratch, first: cfg.results.first_episode.scratch },
      { key: "pcnme", color: th.blue, label: txt.pcnme, first: cfg.results.first_episode.pcnme },
    ];
    const k = prog(t, s(1.4), s(8.0), easeInOut);
    series.forEach((se, si) => {
      const ys = tr ? trailing(tr[se.key], 8) : [];
      if (!ys.length) return;
      const n = Math.max(tr.pcnme.length, tr.scratch.length);
      const px = (i) => pb.x + (i / (n - 1)) * pb.w;
      const py = (v) => pb.y + pb.h - ((clamp(v * 100, lo, hi) - lo) / (hi - lo)) * pb.h;
      ctx.save();
      ctx.strokeStyle = se.color;
      ctx.lineWidth = si ? 6 : 5;
      ctx.lineJoin = "round";
      ctx.beginPath();
      const last = Math.floor(k * (ys.length - 1));
      for (let i = 0; i <= last; i++) {
        if (i === 0) ctx.moveTo(px(i), py(ys[i])); else ctx.lineTo(px(i), py(ys[i]));
      }
      ctx.stroke();
      ctx.restore();
      const a = clamp(prog(t, s(1.6) + si * s(0.6), s(2.2) + si * s(0.6), easeBack));
      ctx.save();
      ctx.globalAlpha *= a;
      ctx.fillStyle = se.color;
      ctx.beginPath();
      ctx.arc(px(0), py(ys[0]), 12, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      pill(ctx, `${se.first.toFixed(1)} %`, px(0) + 110, py(ys[0]) + (si ? -46 : 46), th, {
        size: 30, color: si ? "#ffffff" : th.ink, fill: si ? th.blue : th.bg, stroke: si ? null : se.color, alpha: a,
      });
      const al = prog(t, s(7.6), s(8.4), easeOut);
      if (P) {
        const ly = pb.y + pb.h + 170 + (1 - si) * 60;
        const lx = rtl ? 930 : 150;
        ctx.save();
        ctx.globalAlpha *= al;
        ctx.fillStyle = se.color;
        roundRect(ctx, rtl ? lx - 40 : lx, ly - 14, 40, 10, 5);
        ctx.fill();
        ctx.restore();
        text(ctx, se.label, rtl ? lx - 56 : lx + 56, ly, { size: 30, weight: 700, color: si ? th.ink : th.ink2, align: rtl ? "right" : "left", alpha: al });
      } else {
        text(ctx, se.label, px(ys.length - 1) + 24, py(ys[ys.length - 1]) + 10, { size: 28, weight: 700, color: si ? th.ink : th.ink2, alpha: al, maxWidth: 420 });
      }
    });
  },

  // ------------------------------------------------------------------------------------------
  scope(ctx, t, env) {
    const { th, txt, W, P } = env;
    const s = T(env, 11);
    const tiles = txt.tiles || [];
    const tw = P ? 420 : 300, tileH = P ? 300 : 360, gap = P ? 40 : 36;
    const pos = (i) => {
      if (!P) return [(W - (tiles.length * tw + (tiles.length - 1) * gap)) / 2 + i * (tw + gap), 360];
      const row = Math.floor(i / 2), last = i === tiles.length - 1 && tiles.length % 2 === 1;
      return [last ? (W - tw) / 2 : 100 + (i % 2) * (tw + gap), 300 + row * (tileH + gap)];
    };
    tiles.forEach((tile, i) => {
      const a = clamp(prog(t, s(0.3) + i * s(0.35), s(0.9) + i * s(0.35), easeBack));
      if (a <= 0) return;
      const [x, y] = pos(i);
      ctx.save();
      ctx.translate(x + tw / 2, y + tileH / 2);
      ctx.scale(lerp(0.7, 1, a), lerp(0.7, 1, a));
      card(ctx, th, -tw / 2, -tileH / 2, tw, tileH, { alpha: a, r: 26, stroke: i === tiles.length - 1 ? th.cyan : th.line, lw: 3 });
      ctx.restore();
      const num = parseFloat(tile.value);
      const shown = Number.isFinite(num) ? String(Math.round(lerp(0, num, prog(t, s(0.5) + i * s(0.35), s(1.6) + i * s(0.35), easeOut)))) : tile.value;
      text(ctx, shown, x + tw / 2, y + tileH * 0.55, { size: 130, weight: 800, display: true, color: th.ink, align: "center", alpha: a });
      text(ctx, tile.label, x + tw / 2, y + tileH * 0.8, { size: 30, weight: 600, color: th.muted, align: "center", alpha: a, maxWidth: tw - 30 });
    });
  },

  // ------------------------------------------------------------------------------------------
  end(ctx, t, env) {
    const { th, txt, cfg, L, photo, W, P, rtl } = env;
    const s = T(env, 11);
    const a = clamp(prog(t, s(0.1), s(0.9), easeBack));
    const an = prog(t, s(0.5), s(1.1), easeOut);
    const sub = [L.author.role, L.author.affiliation, L.author.supervisor].filter(Boolean);
    const links = cfg.links || [];
    const colors = [th.blue, th.amber, th.green, th.cyan];
    const linkCard = (l, i, x, y, w, h) => {
      const ai = prog(t, s(1.3) + i * s(0.3), s(1.8) + i * s(0.3), easeOut);
      if (ai <= 0) return;
      const dx = (1 - ai) * 40 * (rtl ? -1 : 1);
      card(ctx, th, x + dx, y, w, h, { alpha: ai, r: 16 });
      ctx.save();
      ctx.globalAlpha *= ai;
      ctx.fillStyle = colors[i % 4];
      roundRect(ctx, rtl ? x + dx + w - 10 : x + dx, y, 10, h, 5);
      ctx.fill();
      ctx.restore();
      const tx = rtl ? x + dx + w - 34 : x + dx + 34, al = rtl ? "right" : "left";
      text(ctx, l.label, tx, y + h * 0.38, { size: 24, weight: 600, color: th.muted, align: al, alpha: ai, maxWidth: w - 60 });
      text(ctx, l.url, tx, y + h * 0.8, { size: 30, weight: 600, color: th.ink, align: al, alpha: ai, maxWidth: w - 60 });
    };
    if (P) {
      photoCircle(ctx, th, photo, 540, 420, 180, { ringK: prog(t, s(0.3), s(1.4)), alpha: a, focus: cfg.photo.focus, zoom: cfg.photo.zoom });
      text(ctx, L.author.name, 540, 700, { size: 52, weight: 700, color: th.ink, align: "center", alpha: an, maxWidth: 980 });
      sub.forEach((line, i) => text(ctx, line, 540, 750 + i * 42, { size: 30, weight: 500, color: th.muted, align: "center", alpha: an, maxWidth: 980 }));
      const ty = 750 + sub.length * 42 + 80;
      text(ctx, L.project.name, 540, ty, { size: 90, weight: 800, display: true, color: th.blue, align: "center", alpha: prog(t, s(0.7), s(1.3), easeOut), spacing: 4 });
      links.forEach((l, i) => linkCard(l, i, 90, ty + 50 + i * 112, 900, 94));
      caption(ctx, env, txt.thanks, prog(t, s(4.0), s(4.8), easeOut), Math.min(1640, ty + 50 + links.length * 112 + 70), 40);
      return;
    }
    const px = rtl ? W - 470 : 470;
    photoCircle(ctx, th, photo, px, 440, 190, { ringK: prog(t, s(0.3), s(1.4)), alpha: a, focus: cfg.photo.focus, zoom: cfg.photo.zoom });
    text(ctx, L.author.name, px, 720, { size: 46, weight: 700, color: th.ink, align: "center", alpha: an, maxWidth: 760 });
    sub.forEach((line, i) => text(ctx, line, px, 770 + i * 40, { size: 28, weight: 500, color: th.muted, align: "center", alpha: an, maxWidth: 760 }));
    const x = rtl ? W - 900 : 900, al = rtl ? "right" : "left";
    const ap = prog(t, s(0.7), s(1.3), easeOut);
    text(ctx, L.project.name, x, 300, { size: 110, weight: 800, display: true, color: th.ink, align: al, alpha: ap, spacing: 4 });
    text(ctx, L.project.full_name, x, 352, { size: 32, weight: 500, color: th.muted, align: al, alpha: ap });
    links.forEach((l, i) => linkCard(l, i, rtl ? x - 860 : x, 430 + i * 108, 860, 88));
    caption(ctx, env, txt.thanks, prog(t, s(4.0), s(4.8), easeOut), 1000, 40);
  },
};

// =============================================================================================
// Small pieces used by several scenes.

/** Trailing mean over the last n points. */
function trailing(v, n) {
  return v.map((_, i) => {
    const a = v.slice(Math.max(0, i - n + 1), i + 1);
    return a.reduce((x, y) => x + y, 0) / a.length;
  });
}

/** A tree seen from above. */
function tree(ctx, th, x, y, r) {
  ctx.save();
  ctx.fillStyle = "rgba(15,23,42,0.08)";
  ctx.beginPath();
  ctx.arc(x + r * 0.15, y + r * 0.2, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = mix(th.bg, "#16a34a", 0.45);
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = mix(th.bg, "#22c55e", 0.35);
  ctx.beginPath();
  ctx.arc(x - r * 0.25, y - r * 0.25, r * 0.55, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function chip(ctx, th, str, x, y, ok, alpha, size = 32) {
  if (alpha <= 0 || !str) return;
  const col = ok ? th.green : th.red;
  const w = measure(ctx, str, size, 600) + 100;
  ctx.save();
  ctx.globalAlpha *= alpha;
  roundRect(ctx, x - w / 2, y - 34, w, 68, 34);
  ctx.fillStyle = mix(th.bg, col, 0.08);
  ctx.fill();
  ctx.strokeStyle = rgba(col, 0.55);
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.restore();
  badge(ctx, x - w / 2 + 36, y, 18, ok, col, alpha);
  text(ctx, str, x - w / 2 + 66, y + 2, { size, weight: 600, color: th.ink, baseline: "middle", alpha });
}

/** A camera frame thumbnail with a few detection boxes. */
function frameCard(ctx, th, x, y, sc, alpha, seed) {
  if (alpha <= 0) return;
  const w = 200 * sc, h = 120 * sc;
  ctx.save();
  ctx.globalAlpha *= alpha;
  shade(ctx, th, 0.5);
  roundRect(ctx, x - w / 2, y - h / 2, w, h, 8 * sc);
  ctx.fillStyle = "#dbeafe";
  ctx.fill();
  ctx.shadowColor = "transparent";
  ctx.strokeStyle = th.blue;
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.fillStyle = "#94a3b8";
  ctx.beginPath();
  ctx.moveTo(x - w * 0.12, y);
  ctx.lineTo(x + w * 0.12, y);
  ctx.lineTo(x + w * 0.45, y + h / 2);
  ctx.lineTo(x - w * 0.45, y + h / 2);
  ctx.closePath();
  ctx.fill();
  const r = rng(seed * 13 + 1);
  const cols = [th.green, th.amber, th.blue];
  for (let i = 0; i < 2; i++) {
    const bx = x - w * 0.4 + r() * w * 0.6, by = y - h * 0.25 + r() * h * 0.3;
    ctx.strokeStyle = cols[(seed + i) % 3];
    ctx.lineWidth = 2;
    ctx.strokeRect(bx, by, w * (0.14 + r() * 0.12), h * (0.2 + r() * 0.2));
  }
  ctx.restore();
}

/** A daytime street seen by the car's camera, with detection boxes appearing at the given times. */
function streetFrame(ctx, th, x, y, w, h, t, times, labels) {
  ctx.save();
  shade(ctx, th, 1.2);
  roundRect(ctx, x, y, w, h, 18);
  ctx.fillStyle = "#e0f2fe";
  ctx.fill();
  ctx.restore();
  ctx.save();
  roundRect(ctx, x, y, w, h, 18);
  ctx.clip();
  const sky = ctx.createLinearGradient(0, y, 0, y + h * 0.5);
  sky.addColorStop(0, "#bae6fd");
  sky.addColorStop(1, "#e0f2fe");
  ctx.fillStyle = sky;
  ctx.fillRect(x, y, w, h * 0.5);
  const r = rng(42);
  for (let i = 0; i < 12; i++) {
    const bw = 40 + r() * 70, bh = 60 + r() * 140, bx = x + i * (w / 12);
    ctx.fillStyle = mix("#cbd5e1", "#94a3b8", r());
    ctx.fillRect(bx, y + h * 0.5 - bh, bw, bh);
  }
  ctx.fillStyle = "#cbd5e1";
  ctx.fillRect(x, y + h * 0.5, w, h * 0.5);
  ctx.fillStyle = "#64748b";
  ctx.beginPath();
  ctx.moveTo(x + w * 0.45, y + h * 0.5);
  ctx.lineTo(x + w * 0.55, y + h * 0.5);
  ctx.lineTo(x + w * 0.98, y + h);
  ctx.lineTo(x + w * 0.02, y + h);
  ctx.closePath();
  ctx.fill();
  ctx.strokeStyle = "rgba(255,255,255,0.9)";
  ctx.lineWidth = 4;
  ctx.setLineDash([26, 22]);
  ctx.lineDashOffset = -t * 120;
  ctx.beginPath();
  ctx.moveTo(x + w * 0.5, y + h * 0.5);
  ctx.lineTo(x + w * 0.5, y + h);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#f59e0b";
  roundRect(ctx, x + w * 0.42, y + h * 0.6, w * 0.16, h * 0.13, 8);
  ctx.fill();
  ctx.fillStyle = "#1e293b";
  roundRect(ctx, x + w * 0.45, y + h * 0.615, w * 0.1, h * 0.05, 4);
  ctx.fill();
  ctx.fillStyle = "#334155";
  ctx.beginPath();
  ctx.arc(x + w * 0.16, y + h * 0.56, 11, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillRect(x + w * 0.16 - 9, y + h * 0.56 + 12, 18, 46);
  ctx.fillStyle = "#475569";
  ctx.fillRect(x + w * 0.83, y + h * 0.36, 6, 80);
  ctx.fillStyle = "#ef4444";
  ctx.beginPath();
  ctx.arc(x + w * 0.83 + 3, y + h * 0.36, 22, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
  ctx.strokeStyle = th.line;
  ctx.lineWidth = 3;
  roundRect(ctx, x, y, w, h, 18);
  ctx.stroke();
  const boxes = [
    { b: [x + w * 0.40, y + h * 0.56, w * 0.20, h * 0.21], c: th.green },
    { b: [x + w * 0.12, y + h * 0.49, w * 0.09, h * 0.26], c: th.amber },
    { b: [x + w * 0.79, y + h * 0.27, w * 0.09, h * 0.17], c: th.blue },
  ];
  boxes.forEach((o, i) => {
    const a = clamp(prog(t, times[i], times[i] + 0.3, easeBack));
    if (a <= 0) return;
    ctx.save();
    ctx.globalAlpha *= a;
    ctx.strokeStyle = o.c;
    ctx.lineWidth = 4;
    const [bx, by, bw, bh] = o.b;
    const sc = lerp(1.3, 1, a);
    ctx.strokeRect(bx + (bw * (1 - sc)) / 2, by + (bh * (1 - sc)) / 2, bw * sc, bh * sc);
    ctx.restore();
    const l = labels[i] || "";
    pill(ctx, l, o.b[0] + measure(ctx, l, 20, 700) / 2 + 16, o.b[1] - 18, th, { size: 20, color: "#ffffff", fill: o.c, stroke: null, alpha: a, padX: 12, shadow: false });
  });
}

function hourglass(ctx, th, x, y, sc, t, alpha) {
  if (alpha <= 0) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.translate(x, y);
  ctx.rotate(Math.PI * prog(t % 1.2, 1.0, 1.2));
  ctx.scale(sc, sc);
  ctx.strokeStyle = th.amber;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(-18, -26); ctx.lineTo(18, -26); ctx.lineTo(-18, 26); ctx.lineTo(18, 26); ctx.closePath();
  ctx.stroke();
  ctx.fillStyle = rgba(th.amber, 0.7);
  const k = (t % 1.2) / 1.2;
  ctx.beginPath();
  ctx.moveTo(-14 * (1 - k), -22 + 20 * k); ctx.lineTo(14 * (1 - k), -22 + 20 * k); ctx.lineTo(0, -2); ctx.closePath();
  ctx.fill();
  ctx.beginPath();
  ctx.moveTo(-14 * k, 22); ctx.lineTo(14 * k, 22); ctx.lineTo(0, 22 - 18 * k); ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function bolt(ctx, th, x, y, sc, alpha) {
  if (alpha <= 0) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.translate(x, y);
  ctx.scale(sc, sc);
  ctx.fillStyle = th.cyan;
  ctx.beginPath();
  ctx.moveTo(6, -30); ctx.lineTo(-16, 4); ctx.lineTo(-2, 4); ctx.lineTo(-8, 30); ctx.lineTo(16, -6); ctx.lineTo(2, -6); ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function node(ctx, th, x, y, r, color, alpha) {
  if (alpha <= 0 || r <= 0) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  shade(ctx, th, 1);
  ctx.fillStyle = mix(th.bg, color, 0.08);
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.shadowColor = "transparent";
  ctx.strokeStyle = color;
  ctx.lineWidth = 5;
  ctx.stroke();
  ctx.restore();
}

/** The optimiser's icon: a small front of points with the knee marked. */
function miniFront(ctx, th, x, y, alpha) {
  if (alpha <= 0) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.strokeStyle = rgba(th.amber, 0.6);
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(x - 70, y - 60); ctx.lineTo(x - 70, y + 60); ctx.lineTo(x + 70, y + 60);
  ctx.stroke();
  for (let i = 0; i < 7; i++) {
    const u = i / 6;
    const px = x - 55 + u * 115, py = y + 50 - 100 * Math.pow(1 - u, 2.4);
    ctx.fillStyle = i === 2 ? th.ink : th.amber;
    ctx.beginPath();
    ctx.arc(px, py, i === 2 ? 9 : 7, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function axes(ctx, th, b, xl, yl, better, alpha) {
  if (alpha <= 0) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.strokeStyle = th.muted;
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(b.x, b.y);
  ctx.lineTo(b.x, b.y + b.h);
  ctx.lineTo(b.x + b.w, b.y + b.h);
  ctx.stroke();
  ctx.restore();
  // the arrows point along the axes; in Arabic (right to left) they are written on the other side of the word
  const ar = isArabic(xl);
  text(ctx, ar ? `→ ${xl}` : `${xl} →`, b.x + b.w, b.y + b.h + 44, { size: 28, weight: 600, color: th.muted, align: "right", alpha });
  ctx.save();
  ctx.translate(b.x - 30, b.y);
  ctx.rotate(-Math.PI / 2);
  text(ctx, isArabic(yl) ? `${yl} ←` : `← ${yl}`, 0, 0, { size: 28, weight: 600, color: th.muted, align: "right", alpha });
  ctx.restore();
  text(ctx, better, b.x + 20, b.y + b.h - 18, { size: 20, weight: 500, color: th.muted, alpha });
}

/** One lesson card: a situation (bars) → the knee plan's decision. The front card carries labels. */
function demoCard(ctx, th, x, y, a, i, labels) {
  ctx.save();
  ctx.translate(x + 170, y + 60);
  ctx.scale(lerp(0.8, 1, a), lerp(0.8, 1, a));
  card(ctx, th, -170, -60, 340, 120, { r: 16, alpha: a, stroke: rgba(th.amber, 0.7), lw: 2.5 });
  ctx.globalAlpha *= a;
  for (let k = 0; k < 4; k++) {
    ctx.fillStyle = rgba(th.blue, 0.35 + 0.15 * ((i + k) % 3));
    const hh = 60 - ((i * 7 + k * 11) % 30);
    roundRect(ctx, -140 + k * 34, 30 - hh - 10, 24, hh, 5);
    ctx.fill();
  }
  ctx.strokeStyle = th.amber;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(10, -4); ctx.lineTo(70, -4);
  ctx.stroke();
  ctx.fillStyle = th.amber;
  ctx.beginPath();
  ctx.moveTo(80, -4); ctx.lineTo(64, -14); ctx.lineTo(64, 6); ctx.closePath();
  ctx.fill();
  roundRect(ctx, 96, -28, 48, 48, 10);
  ctx.fillStyle = rgba(th.green, 0.2);
  ctx.fill();
  ctx.strokeStyle = th.green;
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.restore();
  if (labels) {
    text(ctx, labels.situation, x + 170 - 90, y + 108, { size: 18, weight: 600, color: th.muted, align: "center", alpha: a });
    text(ctx, labels.decision, x + 170 + 120, y + 108, { size: 18, weight: 600, color: th.muted, align: "center", alpha: a });
  }
}

/** The heavy-task rule: a checkpoint with a balance that tips by `tilt` (0..1). */
function gate(ctx, th, x, y, a, tilt = 0) {
  if (a <= 0) return;
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(lerp(0.6, 1, a), lerp(0.6, 1, a));
  card(ctx, th, -90, -90, 180, 180, { r: 26, alpha: a, stroke: th.amber, lw: 4 });
  ctx.globalAlpha *= a;
  ctx.strokeStyle = th.amber;
  ctx.lineWidth = 5;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(0, -46); ctx.lineTo(0, 38);
  ctx.moveTo(-26, 38); ctx.lineTo(26, 38);
  ctx.stroke();
  ctx.rotate(-0.35 * tilt);
  ctx.beginPath();
  ctx.moveTo(-50, -34); ctx.lineTo(50, -34);
  ctx.stroke();
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.arc(-50, -14, 16, 0, Math.PI);
  ctx.moveTo(66, -14);
  ctx.arc(50, -14, 16, 0, Math.PI);
  ctx.stroke();
  ctx.restore();
}

/** A row of n animated bars inside (x, y, w, h). */
function bars(ctx, th, x, y, w, h, n, color, alpha, t, seed) {
  if (alpha <= 0) return;
  const r = rng(seed * 31 + 7);
  const gap = 6, bw = (w - gap * (n - 1)) / n;
  ctx.save();
  ctx.globalAlpha *= alpha;
  for (let i = 0; i < n; i++) {
    const base = 0.3 + r() * 0.6, ph = r() * 6;
    const v = clamp(base + 0.15 * Math.sin(t * 2.2 + ph));
    roundRect(ctx, x + i * (bw + gap), y, bw, h, 4);
    ctx.fillStyle = th.track;
    ctx.fill();
    roundRect(ctx, x + i * (bw + gap), y + h * (1 - v), bw, h * v, 4);
    ctx.fillStyle = rgba(color, 0.85);
    ctx.fill();
  }
  ctx.restore();
}

/** Icons for the agent's options: this zone, a neighbour zone, the cloud. */
function optionIcon(ctx, th, kind, x, y, alpha) {
  if (alpha <= 0) return;
  if (kind === "cloud") { cloud(ctx, th, x, y + 2, 0.16, alpha); return; }
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.strokeStyle = kind === "here" ? th.blue : th.cyan;
  ctx.lineWidth = 3;
  ctx.setLineDash(kind === "here" ? [] : [5, 5]);
  ctx.beginPath();
  ctx.arc(x, y, 20, 0, Math.PI * 2);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = kind === "here" ? th.blue : th.cyan;
  ctx.beginPath();
  ctx.arc(x, y, 7, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

/** A city grid seen from above, with cars driving along its streets. */
function cityMap(ctx, th, M, t, alpha) {
  if (alpha <= 0) return;
  const n = 6, step = M.s / n;
  card(ctx, th, M.x, M.y, M.s, M.s, { r: 18, fill: th.bg2, stroke: th.line, alpha });
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.fillStyle = th.track;
  for (let i = 1; i < n; i++) {
    ctx.fillRect(M.x + i * step - 6, M.y + 8, 12, M.s - 16);
    ctx.fillRect(M.x + 8, M.y + i * step - 6, M.s - 16, 12);
  }
  const r = rng(99);
  for (let c = 0; c < 16; c++) {
    const vert = r() < 0.5, line = 1 + Math.floor(r() * (n - 1)), v = 40 + r() * 50, off = r() * M.s, dir = r() < 0.5 ? 1 : -1;
    const along = (((off + dir * t * v) % (M.s - 30)) + (M.s - 30)) % (M.s - 30) + 15;
    const x = vert ? M.x + line * step : M.x + along, y = vert ? M.y + along : M.y + line * step;
    ctx.fillStyle = CAR_COLORS[c % CAR_COLORS.length];
    roundRect(ctx, x - (vert ? 5 : 9), y - (vert ? 9 : 5), vert ? 10 : 18, vert ? 18 : 10, 3);
    ctx.fill();
  }
  ctx.restore();
}

/** The parts of one zone, drawn small at its centre; `focus` (0..1) pulses them while the card names them. */
function zoneIcons(ctx, th, x, y, a, t, focus) {
  if (a <= 0) return;
  const pulse = focus > 0 && focus < 1 ? 1 + 0.08 * Math.sin(t * 8) : 1;
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(pulse, pulse);
  tower(ctx, th, -44, 30, 0.42, t, a);
  server(ctx, th, -14, -34, 36, 60, 3, 1.5, { alpha: a });
  brain(ctx, th, 50, -8, 22 * a, a, t);
  ctx.restore();
}

/** Icon for item i of the zone-parts card: radio, fog server, decision maker. */
function partIcon(ctx, th, i, x, y, a, t) {
  if (a <= 0) return;
  if (i === 0) tower(ctx, th, x, y + 30, 0.42, t, a);
  else if (i === 1) server(ctx, th, x - 18, y - 30, 36, 60, 3, 1.5, { alpha: a });
  else brain(ctx, th, x, y, 26 * a, a, t);
}

/** The MQTT broker: a small card with a hub icon. */
function brokerBox(ctx, th, x, y, label, sub, a) {
  if (a <= 0) return;
  const w = Math.max(220, measure(ctx, label, 28, 700) + 110), h = 84;
  ctx.save();
  ctx.translate(x, y);
  ctx.scale(lerp(0.7, 1, a), lerp(0.7, 1, a));
  card(ctx, th, -w / 2, -h / 2, w, h, { r: 18, alpha: a, stroke: th.ink2, lw: 2.5 });
  ctx.globalAlpha *= a;
  const ix = -w / 2 + 44;
  ctx.strokeStyle = th.ink2;
  ctx.fillStyle = th.ink2;
  ctx.lineWidth = 3;
  for (let k = 0; k < 4; k++) {
    const ang = (k / 4) * Math.PI * 2 + Math.PI / 4;
    ctx.beginPath();
    ctx.moveTo(ix, 0);
    ctx.lineTo(ix + 18 * Math.cos(ang), 18 * Math.sin(ang));
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(ix + 18 * Math.cos(ang), 18 * Math.sin(ang), 5, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.beginPath();
  ctx.arc(ix, 0, 8, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
  text(ctx, label, x - w / 2 + 84, y - 4, { size: 28, weight: 700, color: th.ink, alpha: a, maxWidth: w - 100 });
  text(ctx, sub, x - w / 2 + 84, y + 26, { size: 20, weight: 600, color: th.muted, alpha: a });
}
