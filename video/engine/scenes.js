// One drawing function per scene: (ctx, t, env) → draws the frame at time t (seconds from the scene's start).
// env: th (colours), txt (the scene's text from script.yaml), dur (its length), cfg (whole script),
// photo (the author's image), data (the scene's data file), footage (the current footage frame), gt (video time).
//
// Times inside a scene are written for its default length in script.yaml; `T(env)` scales them, so
// changing `duration` stretches the whole animation instead of cutting it off.

import {
  W, H, clamp, lerp, prog, window_, easeOut, easeIn, easeBack, easeInOut, rng, rgba, mix,
  roundRect, text, measure, pill, stepLabel, caption, glow, road, car, tower, server, cloud,
  packet, zone, bez, bezPath, badge, network, photoCircle,
} from "./draw.js";

/** Time scaling: write timings for the default duration `base`; they stretch with the scene. */
const T = (env, base) => (x) => (x * env.dur) / base;

const CAR_COLORS = ["#e8b84a", "#e2e8f0", "#f87171", "#60a5fa", "#a3e635", "#fb923c", "#c084fc", "#94a3b8"];

// =============================================================================================
export const SCENES = {
  // ------------------------------------------------------------------------------------------
  title(ctx, t, env) {
    const { th, cfg, photo } = env;
    const s = T(env, 5.5);
    // expanding coverage rings behind everything
    for (let i = 0; i < 4; i++) {
      const k = ((t * 0.18 + i / 4) % 1);
      ctx.save();
      ctx.strokeStyle = rgba(th.blue, 0.22 * (1 - k));
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(560, 540, 230 + k * 700, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
    const pin = prog(t, s(0.1), s(0.9), easeBack);
    if (photo) {
      ctx.save();
      ctx.translate(560, 540);
      ctx.scale(lerp(0.7, 1, pin), lerp(0.7, 1, pin));
      photoCircle(ctx, photo, 0, 0, 220, th.blue, prog(t, s(0.3), s(1.5)), clamp(pin * 1.4));
      ctx.restore();
    }
    const x = 880;
    const a1 = prog(t, s(0.4), s(1.1), easeOut);
    text(ctx, cfg.project.name, x + (1 - a1) * 60, 470, { size: 168, weight: 800, display: true, color: th.ink, alpha: a1, spacing: 4 });
    const a2 = prog(t, s(0.8), s(1.4), easeOut);
    text(ctx, cfg.project.full_name, x + (1 - a2) * 40, 535, { size: 40, weight: 500, color: th.muted, alpha: a2 });
    const a3 = prog(t, s(1.3), s(1.9), easeOut);
    ctx.save();
    ctx.globalAlpha *= a3;
    ctx.fillStyle = th.blue;
    roundRect(ctx, x, 585, 140 * a3, 6, 3);
    ctx.fill();
    ctx.restore();
    const a4 = prog(t, s(1.6), s(2.2), easeOut);
    text(ctx, cfg.author.name, x + (1 - a4) * 40, 668, { size: 50, weight: 700, color: th.ink, alpha: a4 });
    const role = [cfg.author.role, cfg.author.affiliation].filter(Boolean).join(" · ");
    const a5 = prog(t, s(1.9), s(2.5), easeOut);
    text(ctx, role, x + (1 - a5) * 40, 720, { size: 30, weight: 500, color: th.muted, alpha: a5 });
  },

  // ------------------------------------------------------------------------------------------
  hook(ctx, t, env) {
    const { th, txt } = env;
    const s = T(env, 8);
    const speed = 520;
    // roadside posts passing by
    const r = rng(7);
    const posts = Array.from({ length: 16 }, () => [r() * 2400, r() < 0.5 ? 490 - r() * 60 : 830 + r() * 60, 0.7 + r() * 0.7]);
    for (const [px, py, sz] of posts) {
      const x = ((px - t * speed * 0.9) % 2400 + 2400) % 2400 - 240;
      tree(ctx, x, py, 26 * sz);
    }
    road(ctx, th, 560, 760, t, speed);
    const cx = lerp(-200, 720, prog(t, 0, s(1.4), easeOut));
    const cy = 660;
    // camera field of view, sweeping scan line
    const fov = prog(t, s(1.0), s(1.8));
    if (fov > 0) {
      ctx.save();
      ctx.globalAlpha *= fov;
      const g = ctx.createLinearGradient(cx + 80, 0, cx + 900, 0);
      g.addColorStop(0, rgba(th.blue, 0.35));
      g.addColorStop(1, rgba(th.blue, 0));
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.moveTo(cx + 80, cy - 14);
      ctx.lineTo(cx + 1000, cy - 300);
      ctx.lineTo(cx + 1000, cy + 300);
      ctx.lineTo(cx + 80, cy + 14);
      ctx.closePath();
      ctx.fill();
      const sweep = (t * 1.6) % 1;
      ctx.strokeStyle = rgba(th.blue, 0.7 * (1 - sweep));
      ctx.lineWidth = 3;
      ctx.beginPath();
      const sx = cx + 80 + sweep * 900;
      const half = 14 + (286 * (sx - cx - 80)) / 920;
      ctx.moveTo(sx, cy - half);
      ctx.lineTo(sx, cy + half);
      ctx.stroke();
      ctx.restore();
    }
    car(ctx, th, cx, cy, 2.3);
    // frames streaming out of the camera, up into a stack
    const start = s(1.8), every = 0.22;
    for (let i = 0; i < 40; i++) {
      const t0 = start + i * every;
      const k = (t - t0) / 1.5;
      if (k <= 0 || k > 1) continue;
      const e = easeInOut(k);
      const p = bez([cx + 10, cy - 60], [cx + 260, 80], [1500 + (i % 5) * 70, 260 + (i % 3) * 40], e);
      const a = Math.min(1, k * 4) * (1 - easeIn(clamp((k - 0.75) / 0.25)));
      frameCard(ctx, th, p[0], p[1], lerp(0.35, 0.8, e), a, i);
    }
    caption(ctx, txt.caption, th, window_(t, s(3.2), s(8.2), 0.6), 150);
  },

  // ------------------------------------------------------------------------------------------
  deadline(ctx, t, env) {
    const { th, txt } = env;
    const s = T(env, 11);
    // Part 1: one frame, objects found, a countdown
    const p1 = 1 - prog(t, s(5.2), s(5.9), easeIn);
    if (p1 > 0) {
      ctx.save();
      ctx.globalAlpha *= p1;
      const fx = 230, fy = 260, fw = 760, fh = 428;
      const pin = prog(t, 0, s(0.8), easeOut);
      ctx.translate(fx + fw / 2, fy + fh / 2);
      ctx.scale(lerp(0.85, 1, pin), lerp(0.85, 1, pin));
      ctx.translate(-(fx + fw / 2), -(fy + fh / 2));
      streetFrame(ctx, th, fx, fy, fw, fh, t, [s(1.1), s(1.6), s(2.1)]);
      ctx.restore();
      // countdown ring
      const rx = 1390, ry = 474, R = 190;
      const k = prog(t, s(1.0), s(5.0), (x) => x);
      const col = k < 0.55 ? mix(th.green, th.amber, k / 0.55) : mix(th.amber, th.red, (k - 0.55) / 0.45);
      ctx.save();
      ctx.globalAlpha *= p1 * prog(t, s(0.4), s(1.0), easeOut);
      ctx.lineWidth = 22;
      ctx.strokeStyle = "#16213a";
      ctx.beginPath();
      ctx.arc(rx, ry, R, 0, Math.PI * 2);
      ctx.stroke();
      glow(ctx, col, 28);
      ctx.strokeStyle = col;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.arc(rx, ry, R, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * (1 - k) + 0.0001);
      ctx.stroke();
      ctx.restore();
      text(ctx, txt.budget, rx, ry + 4, { size: 78, weight: 800, display: true, color: th.ink, align: "center", baseline: "middle", alpha: p1 * prog(t, s(0.5), s(1.1), easeOut) });
      text(ctx, "to be useful", rx, ry + 70, { size: 28, weight: 500, color: th.muted, align: "center", baseline: "middle", alpha: p1 * prog(t, s(0.8), s(1.4), easeOut) });
    }
    // Part 2: the car is overloaded, frames pile up, then fly away
    const p2 = prog(t, s(5.6), s(6.3), easeOut);
    if (p2 > 0) {
      ctx.save();
      ctx.globalAlpha *= p2;
      road(ctx, th, 800, 940, t, 0);
      const cx = 700, cy = 870;
      car(ctx, th, cx, cy, 2.2, { lights: false });
      // load meter
      const load = prog(t, s(6.0), s(7.6), easeOut) * 1.25;
      const mw = 360, mh = 26, mx = cx - mw / 2, my = 440;
      text(ctx, txt.overload, cx, my - 28, { size: 30, weight: 600, color: th.ink, align: "center", alpha: prog(t, s(6.2), s(6.8)) });
      roundRect(ctx, mx, my, mw, mh, 13);
      ctx.fillStyle = "#16213a";
      ctx.fill();
      ctx.save();
      const lc = load > 1 ? th.red : mix(th.green, th.amber, load);
      glow(ctx, lc, load > 1 ? 24 : 8);
      roundRect(ctx, mx, my, mw * Math.min(load, 1), mh, 13);
      ctx.fillStyle = lc;
      ctx.fill();
      ctx.restore();
      ctx.restore();
      // frames piling over the car, then leaving to the right
      const fly0 = s(8.2);
      for (let i = 0; i < 9; i++) {
        const tin = s(6.1) + i * s(0.2);
        const kin = prog(t, tin, tin + s(0.35), easeOut);
        if (kin <= 0) continue;
        const sx = cx + ((i % 3) - 1) * 120;
        const sy = 770 - Math.floor(i / 3) * 92;
        const tfly = fly0 + i * s(0.07);
        const kf = prog(t, tfly, tfly + s(1.4), easeInOut);
        const p = kf > 0 ? bez([sx, sy], [1100, 250], [2100, 500], kf) : [sx, lerp(sy - 160, sy, kin)];
        const wob = kf > 0 ? 0 : Math.sin(t * 9 + i) * 0.04 * prog(t, s(7.0), s(7.6));
        ctx.save();
        ctx.translate(p[0], p[1]);
        ctx.rotate(wob);
        frameCard(ctx, th, 0, 0, 0.62, p2 * kin, i);
        ctx.restore();
      }
      const aSend = window_(t, s(8.3), s(11), 0.5);
      if (aSend > 0) {
        text(ctx, txt.send, 1380, 560, { size: 52, weight: 700, color: th.ink, align: "center", alpha: aSend });
        arrow(ctx, 1230, 620, 1530, 620, th.blue, aSend * prog(t, s(8.4), s(9.2), easeOut));
      }
    }
  },

  // ------------------------------------------------------------------------------------------
  where(ctx, t, env) {
    const { th, txt } = env;
    const s = T(env, 14);
    road(ctx, th, 850, 970, t, 30);
    const carX = 330, carY = 910;
    car(ctx, th, carX, carY, 1.6, { lights: false });
    // fog zone
    const aFog = prog(t, s(0.3), s(1.2), easeOut);
    zone(ctx, th, 640, 910, 380 * aFog, aFog * 0.8);
    tower(ctx, th, 640, 845, 1.1, t, aFog);
    const srv = { x: 720, y: 520, w: 150, h: 240 };
    // busy slots: the car's task, then three more from elsewhere
    const busy = prog(t, s(2.4), s(2.9)) + prog(t, s(3.2), s(3.6)) + prog(t, s(3.6), s(4.0)) + prog(t, s(4.0), s(4.4));
    server(ctx, th, srv.x, srv.y, srv.w, srv.h, 4, busy, { alpha: aFog });
    text(ctx, txt.fog, srv.x + srv.w + 40, srv.y + 70, { size: 48, weight: 700, color: th.ink, alpha: prog(t, s(1.2), s(1.8), easeOut) });
    text(ctx, txt.fog_sub, srv.x + srv.w + 40, srv.y + 118, { size: 30, weight: 500, color: th.muted, alpha: prog(t, s(1.5), s(2.1), easeOut) });
    // packet: car → fog
    const k1 = prog(t, s(1.8), s(2.5), easeInOut);
    if (k1 > 0 && k1 < 1) {
      const p = bez([carX + 40, carY - 30], [560, 600], [srv.x + 20, srv.y + 40], k1);
      packet(ctx, p[0], p[1], 26, th.blue);
    }
    // other tasks arriving from the left edge
    [3.0, 3.4, 3.8].forEach((t0, i) => {
      const k = prog(t, s(t0), s(t0 + 0.4), easeInOut);
      if (k > 0 && k < 1) {
        const p = bez([-40, 380 + i * 90], [400, 420], [srv.x + 20, srv.y + 80 + i * 50], k);
        packet(ctx, p[0], p[1], 22, th.blue);
      }
    });
    if (busy >= 3.99) pill(ctx, "full", srv.x + srv.w / 2, srv.y - 34, th, { size: 22, color: th.red, fill: rgba(th.red, 0.14), stroke: rgba(th.red, 0.6), alpha: prog(t, s(4.4), s(4.8)) });
    // the cloud, far away
    const aC = prog(t, s(5.0), s(6.0), easeBack);
    const cx = 1560, cy = 330;
    cloud(ctx, th, cx, cy, lerp(0.5, 1.05, aC), clamp(aC));
    if (aC > 0) {
      // many slots inside the cloud
      ctx.save();
      ctx.globalAlpha *= clamp(aC);
      for (let i = 0; i < 18; i++) {
        const gx = cx - 105 + (i % 6) * 38, gy = cy - 40 + Math.floor(i / 6) * 34;
        roundRect(ctx, gx, gy, 28, 22, 5);
        ctx.fillStyle = rgba(th.violet, 0.35 + 0.25 * ((i * 7) % 3 === 0 ? 1 : 0));
        ctx.fill();
      }
      ctx.restore();
    }
    text(ctx, txt.cloud, cx, cy + 170, { size: 48, weight: 700, color: th.ink, align: "center", alpha: prog(t, s(5.6), s(6.2), easeOut) });
    text(ctx, txt.cloud_sub, cx, cy + 215, { size: 30, weight: 500, color: th.muted, align: "center", alpha: prog(t, s(5.8), s(6.4), easeOut) });
    // the long trip: car → tower → cloud, with a stopwatch
    const p0 = [carX + 40, carY - 30], c0 = [520, 160], p2 = [cx - 190, cy + 10];
    const kp = prog(t, s(7.2), s(7.9));
    bezPath(ctx, p0, c0, p2, kp, rgba(th.violet, 0.7), 3, [10, 12]);
    const ktrip = prog(t, s(7.6), s(11.4), (x) => x);
    if (ktrip > 0) {
      const ms = Math.round(ktrip * 180);
      const p = bez(p0, c0, p2, easeInOut(ktrip));
      const late = ms > 100;
      if (ktrip < 1) packet(ctx, p[0], p[1], 26, late ? th.red : th.blue);
      const chip = `${ms} ms`;
      pill(ctx, chip, p[0] + 10, p[1] - 56, th, { size: 26, color: late ? th.red : th.ink, fill: late ? rgba(th.red, 0.15) : th.bg2, stroke: late ? rgba(th.red, 0.7) : th.line, alpha: ktrip < 1 ? 1 : 1 - prog(t, s(11.4), s(11.8)) });
    }
    const aLate = prog(t, s(11.4), s(11.9), easeBack);
    if (aLate > 0) {
      badge(ctx, p2[0] - 10, p2[1] - 70, 38 * clamp(aLate), false, th.red, clamp(aLate));
      text(ctx, txt.late, p2[0] - 64, p2[1] - 56, { size: 40, weight: 700, color: th.red, align: "right", alpha: clamp(aLate) });
    }
  },

  // ------------------------------------------------------------------------------------------
  harder(ctx, t, env) {
    const { th, txt } = env;
    const s = T(env, 12);
    // Part 1: many cars, one server, the queue grows
    const a1 = 1 - prog(t, s(5.4), s(6.0), easeIn);
    if (a1 > 0) {
      ctx.save();
      ctx.globalAlpha *= a1;
      road(ctx, th, 700, 900, t, 0);
      const r = rng(11);
      const cars = Array.from({ length: 9 }, (_, i) => ({ x0: r() * 2200, v: 120 + r() * 140, lane: i % 2, c: CAR_COLORS[i % CAR_COLORS.length] }));
      const pos = cars.map((c) => [((c.x0 + t * c.v) % 2300) - 200, c.lane ? 845 : 755]);
      pos.forEach((p, i) => car(ctx, th, p[0], p[1], 1.15, { body: cars[i].c, lights: false }));
      const tx = 960, srvX = 1010, srvY = 300;
      zone(ctx, th, tx, 800, 520, 0.6);
      tower(ctx, th, tx, 690, 1.0, t);
      server(ctx, th, srvX, srvY, 130, 200, 4, 4, {});
      // packets from cars up to the queue
      const qn = Math.floor(prog(t, s(0.8), s(4.6), (x) => x) * 14);
      for (let i = 0; i < 16; i++) {
        const t0 = s(0.5) + i * s(0.27);
        const k = prog(t, t0, t0 + s(0.6), easeInOut);
        if (k <= 0 || k >= 1) continue;
        const src = pos[i % pos.length];
        const p = bez([src[0], src[1] - 20], [tx, 500], [srvX - 30 - Math.min(i, 13) * 34, srvY + 100], k);
        packet(ctx, p[0], p[1], 20, th.blue);
      }
      for (let i = 0; i < qn; i++) {
        const col = i >= 8 ? th.red : i >= 5 ? th.amber : th.blue;
        packet(ctx, srvX - 34 - i * 34, srvY + 100, 24, col);
      }
      text(ctx, txt.queue, 960, 170, { size: 52, weight: 700, color: th.ink, align: "center", alpha: prog(t, s(2.2), s(2.9), easeOut) });
      ctx.restore();
    }
    // Part 2: a car leaves its zone; the answer follows it
    const a2 = prog(t, s(5.8), s(6.5), easeOut);
    if (a2 > 0) {
      ctx.save();
      ctx.globalAlpha *= a2;
      const zA = [620, 620], zB = [1300, 620];
      road(ctx, th, 640, 760, t, 0);
      zone(ctx, th, zA[0], zA[1] + 80, 360, 1);
      zone(ctx, th, zB[0], zB[1] + 80, 360, 1, th.cyan);
      tower(ctx, th, zA[0], 610, 0.9, t);
      tower(ctx, th, zB[0], 610, 0.9, t, 1, th.cyan);
      server(ctx, th, zA[0] + 40, 330, 110, 170, 3, 1 + prog(t, s(6.4), s(9.0), (x) => x), {});
      server(ctx, th, zB[0] + 40, 330, 110, 170, 3, 1, { color: th.cyan });
      text(ctx, "Zone A", zA[0], 1010, { size: 30, weight: 600, color: th.muted, align: "center" });
      text(ctx, "Zone B", zB[0], 1010, { size: 30, weight: 600, color: th.muted, align: "center" });
      const kc = prog(t, s(6.4), s(10.6), easeInOut);
      const carX = lerp(380, 1500, kc);
      const got = prog(t, s(10.9), s(11.2));
      car(ctx, th, carX, 700, 1.4, { ring: got > 0 ? rgba(th.green, got) : null });
      // result: from zone A's server, up through the network, down to the car in zone B
      const kr = prog(t, s(9.0), s(10.9), easeInOut);
      if (kr > 0 && kr < 1) {
        const from = [zA[0] + 95, 330], via = [960, 60], to = [lerp(380, 1500, prog(s(10.9), s(6.4), s(10.6), easeInOut)), 680];
        bezPath(ctx, from, via, to, 1, rgba(th.green, 0.35), 3, [8, 10]);
        const p = bez(from, via, to, kr);
        packet(ctx, p[0], p[1], 26, th.green);
      }
      text(ctx, txt.moving, 960, 170, { size: 52, weight: 700, color: th.ink, align: "center", alpha: prog(t, s(6.6), s(7.3), easeOut) });
      ctx.restore();
    }
  },

  // ------------------------------------------------------------------------------------------
  twoways(ctx, t, env) {
    const { th, txt } = env;
    const s = T(env, 15);
    const aDiv = prog(t, s(0.2), s(1.0));
    ctx.save();
    ctx.globalAlpha *= aDiv;
    ctx.fillStyle = th.line;
    ctx.fillRect(958, 120, 4, 840 * aDiv);
    ctx.restore();
    // left: optimiser
    const dimL = 1 - 0.45 * prog(t, s(7.2), s(8.0));
    ctx.save();
    ctx.globalAlpha *= dimL;
    const aL = prog(t, s(0.4), s(1.2), easeOut);
    text(ctx, txt.left_title, 480, 190, { size: 56, weight: 800, display: true, color: th.amber, align: "center", alpha: aL });
    text(ctx, txt.left_sub, 480, 238, { size: 28, weight: 500, color: th.muted, align: "center", alpha: aL });
    const box = { x: 170, y: 300, w: 620, h: 360 };
    panel(ctx, th, box, aL);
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
      ctx.fillStyle = conv > 0.9 ? th.amber : mix(th.muted, th.amber, conv);
      ctx.beginPath();
      ctx.arc(x, y, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    });
    // hourglass while it computes
    hourglass(ctx, th, box.x + box.w - 50, box.y + 50, 0.9, t, prog(t, s(1.4), s(2.0)) * (1 - prog(t, s(6.4), s(7.0))));
    chip(ctx, th, txt.left_good, 480, 730, true, prog(t, s(2.8), s(3.4), easeOut));
    chip(ctx, th, txt.left_bad, 480, 815, false, prog(t, s(4.4), s(5.0), easeOut));
    ctx.restore();
    // right: learning agent
    const aR = prog(t, s(7.2), s(8.0), easeOut);
    text(ctx, txt.right_title, 1440, 190, { size: 56, weight: 800, display: true, color: th.cyan, align: "center", alpha: aR });
    text(ctx, txt.right_sub, 1440, 238, { size: 28, weight: 500, color: th.muted, align: "center", alpha: aR });
    const rb = { x: 1130, y: 300, w: 620, h: 360 };
    panel(ctx, th, rb, aR);
    const kc = prog(t, s(8.2), s(13.6), (x) => x);
    // learning curve: starts low, climbs; misses (red crosses) rain down early on
    const curve = (u) => 0.12 + 0.76 * (1 - Math.exp(-u * 3.2));
    ctx.save();
    ctx.globalAlpha *= aR;
    ctx.strokeStyle = th.cyan;
    ctx.lineWidth = 5;
    glow(ctx, th.cyan, 12);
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
    // lightning bolt for speed
    bolt(ctx, th, rb.x + rb.w - 52, rb.y + 50, 1, aR * prog(t, s(8.0), s(8.6)));
    chip(ctx, th, txt.right_good, 1440, 730, true, prog(t, s(8.6), s(9.2), easeOut));
    chip(ctx, th, txt.right_bad, 1440, 815, false, prog(t, s(10.4), s(11.0), easeOut));
  },

  // ------------------------------------------------------------------------------------------
  idea(ctx, t, env) {
    const { th, txt, cfg } = env;
    const s = T(env, 8);
    const A = [600, 520], B = [1320, 520];
    const a = prog(t, s(0.2), s(1.0), easeBack);
    // teacher
    node(ctx, th, A[0], A[1], 130 * clamp(a), th.amber, clamp(a));
    miniFront(ctx, th, A[0], A[1], clamp(a));
    text(ctx, txt.teacher, A[0], A[1] + 200, { size: 40, weight: 700, color: th.amber, align: "center", alpha: clamp(a) });
    const b = prog(t, s(0.5), s(1.3), easeBack);
    node(ctx, th, B[0], B[1], 130 * clamp(b), th.cyan, clamp(b));
    network(ctx, th, B[0], B[1], 150, 140, prog(t, s(2.0), s(5.0)), clamp(b), th.cyan, t, 8);
    text(ctx, txt.student, B[0], B[1] + 200, { size: 40, weight: 700, color: th.cyan, align: "center", alpha: clamp(b) });
    // knowledge flowing from teacher to student
    const flow = window_(t, s(1.4), s(7.2), 0.5);
    for (let i = 0; i < 26; i++) {
      const k = ((t - s(1.4)) * 0.55 + i / 26) % 1;
      if (t < s(1.4)) continue;
      const p = bez([A[0] + 140, A[1]], [960, A[1] - 210 + (i % 5) * 50], [B[0] - 140, B[1]], k);
      packet(ctx, p[0], p[1], 12, mix(th.amber, th.cyan, k), flow * Math.sin(Math.PI * k));
    }
    text(ctx, txt.line, 960, 210, { size: 60, weight: 800, display: true, color: th.ink, align: "center", alpha: prog(t, s(2.2), s(3.0), easeOut) });
    const aw = prog(t, s(4.4), s(5.2), easeOut);
    if (aw > 0) {
      ctx.save();
      glow(ctx, rgba(th.blue, 0.8), 40 * aw);
      text(ctx, cfg.project.name, 960, 900, { size: 96, weight: 800, display: true, color: th.ink, align: "center", alpha: aw, spacing: 6 });
      ctx.restore();
    }
  },

  // ------------------------------------------------------------------------------------------
  offline(ctx, t, env) {
    const { th, txt } = env;
    const s = T(env, 13);
    stepLabel(ctx, txt.step, th, prog(t, s(0.1), s(0.6)));
    // left: a window of city traffic
    const aW = prog(t, s(0.3), s(1.0), easeOut);
    const wb = { x: 110, y: 380, w: 480, h: 300 };
    panel(ctx, th, wb, aW);
    ctx.save();
    ctx.beginPath();
    ctx.rect(wb.x, wb.y, wb.w, wb.h);
    ctx.clip();
    road(ctx, th, wb.y + 120, wb.y + 190, t, 0, wb.x, wb.x + wb.w, aW);
    const r = rng(3);
    for (let i = 0; i < 5; i++) {
      const x = wb.x + ((r() * 600 + t * (80 + r() * 60)) % (wb.w + 80)) - 40;
      car(ctx, th, x, wb.y + 136 + (i % 2) * 38, 0.55, { alpha: aW, lights: false, body: CAR_COLORS[i] });
    }
    for (let i = 0; i < 12; i++) {
      const x = wb.x + 30 + i * 37, k = (t * 1.3 + i * 0.37) % 1;
      packet(ctx, x, wb.y + 70 - k * 30, 12, th.blue, aW * (1 - k));
    }
    ctx.restore();
    text(ctx, "a few seconds of traffic", wb.x + wb.w / 2, wb.y + wb.h + 48, { size: 28, weight: 500, color: th.muted, align: "center", alpha: aW });
    arrow(ctx, wb.x + wb.w + 30, wb.y + wb.h / 2, 790, wb.y + wb.h / 2, th.amber, prog(t, s(1.0), s(1.6), easeOut));
    // right: plans improving, generation by generation, towards the front
    const pb = { x: 860, y: 200, w: 900, h: 680 };
    const aP = prog(t, s(1.0), s(1.8), easeOut);
    axes(ctx, th, pb, txt.x_axis, txt.y_axis, aP);
    const front = (u) => 0.08 + 0.82 * Math.pow(1 - u, 2.6); // energy as a function of time along the front
    const rp = rng(17);
    const pts = Array.from({ length: 40 }, () => ({ x: 0.3 + rp() * 0.68, y: 0.35 + rp() * 0.6, u: 0.04 + rp() * 0.92, n1: rp(), n2: rp() }));
    const gen = prog(t, s(1.8), s(8.2), (x) => x);
    const gens = 6;
    const gk = gen * gens;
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
      ctx.fillStyle = onFront ? th.amber : rgba(th.muted, 0.8);
      if (onFront) glow(ctx, th.amber, 10);
      ctx.beginPath();
      ctx.arc(pb.x + clamp(x) * pb.w, pb.y + pb.h - clamp(y) * pb.h, 9, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    });
    text(ctx, `generation ${Math.min(gens, g + 1)}`, pb.x + pb.w, pb.y - 24, { size: 26, weight: 600, color: th.muted, align: "right", alpha: aP * (1 - prog(t, s(8.4), s(8.8))) });
    // the front line, then the knee
    const kf = prog(t, s(8.2), s(9.4));
    if (kf > 0) {
      ctx.save();
      ctx.strokeStyle = th.amber;
      ctx.lineWidth = 4;
      glow(ctx, th.amber, 12);
      ctx.beginPath();
      for (let i = 0; i <= 100 * kf; i++) {
        const u = 0.04 + (0.92 * i) / 100;
        const x = pb.x + u * pb.w, y = pb.y + pb.h - front(u) * pb.h;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    }
    const ku = 0.3; // the elbow of the curve
    const kx = pb.x + ku * pb.w, ky = pb.y + pb.h - front(ku) * pb.h;
    const ak = prog(t, s(9.4), s(10.0), easeBack);
    if (ak > 0) {
      const pulse = 1 + 0.12 * Math.sin(t * 6);
      ctx.save();
      glow(ctx, th.amber, 30);
      ctx.strokeStyle = th.amber;
      ctx.lineWidth = 5;
      ctx.beginPath();
      ctx.arc(kx, ky, 28 * clamp(ak) * pulse, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
      ctx.save();
      ctx.fillStyle = th.ink;
      ctx.beginPath();
      ctx.arc(kx, ky, 11, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      pill(ctx, txt.knee, kx + 250, ky - 90, th, { size: 30, color: th.bg, fill: th.amber, stroke: null, alpha: clamp(ak) });
      bezPath(ctx, [kx + 30, ky - 25], [kx + 80, ky - 90], [kx + 120, ky - 90], clamp(ak), th.amber, 3);
    }
  },

  // ------------------------------------------------------------------------------------------
  learn(ctx, t, env) {
    const { th, txt } = env;
    const s = T(env, 11);
    stepLabel(ctx, txt.step, th, prog(t, s(0.1), s(0.6)));
    // stack of demonstration cards
    const n = 6;
    for (let i = 0; i < n; i++) {
      const a = prog(t, s(0.4) + i * s(0.25), s(0.9) + i * s(0.25), easeBack);
      if (a <= 0) continue;
      const x = 230 + i * 16, y = 330 + i * 34;
      demoCard(ctx, th, x, y, clamp(a), i);
    }
    text(ctx, txt.demos, 400, 820, { size: 36, weight: 700, color: th.amber, align: "center", alpha: prog(t, s(1.0), s(1.6), easeOut) });
    // demonstrations flowing into the network
    const flow = window_(t, s(2.6), s(8.4), 0.5);
    for (let i = 0; i < 30; i++) {
      if (t < s(2.6)) break;
      const k = ((t - s(2.6)) * 0.6 + i / 30) % 1;
      const p = bez([620, 470 + (i % 6) * 30], [880, 300 + (i % 4) * 120], [1130, 400 + (i % 5) * 70], k);
      packet(ctx, p[0], p[1], 14, mix(th.amber, th.cyan, k), flow * Math.sin(Math.PI * k));
    }
    const lit = prog(t, s(2.8), s(8.0), (x) => x);
    network(ctx, th, 1400, 500, 480, 400, lit, prog(t, s(1.6), s(2.4), easeOut), th.cyan, t);
    // skill bar
    const bx = 1160, by = 790, bw = 480;
    const aB = prog(t, s(2.4), s(3.0));
    text(ctx, "skill", bx, by - 18, { size: 26, weight: 600, color: th.muted, alpha: aB });
    ctx.save();
    ctx.globalAlpha *= aB;
    roundRect(ctx, bx, by, bw, 22, 11);
    ctx.fillStyle = "#16213a";
    ctx.fill();
    glow(ctx, th.cyan, 14);
    roundRect(ctx, bx, by, bw * 0.9 * prog(t, s(2.8), s(8.2), easeOut), 22, 11);
    ctx.fillStyle = th.cyan;
    ctx.fill();
    ctx.restore();
    const ar = prog(t, s(8.4), s(9.0), easeBack);
    if (ar > 0) {
      badge(ctx, bx + 24, by + 90, 26, true, th.green, clamp(ar));
      text(ctx, txt.ready, bx + 66, by + 100, { size: 34, weight: 700, color: th.ink, alpha: clamp(ar) });
    }
  },

  // ------------------------------------------------------------------------------------------
  live(ctx, t, env) {
    const { th, txt } = env;
    const s = T(env, 16);
    stepLabel(ctx, txt.step, th, prog(t, s(0.1), s(0.6)));
    // zone on the left with an arriving car
    const aZ = prog(t, s(0.2), s(1.0), easeOut);
    zone(ctx, th, 230, 800, 250 * aZ, aZ);
    tower(ctx, th, 270, 745, 0.9, t, aZ);
    road(ctx, th, 850, 930, t, 0, 0, 500, aZ);
    const carX = lerp(-80, 170, prog(t, 0, s(1.2), easeOut));
    car(ctx, th, carX, 890, 1.2, { lights: false });
    const src = [170, 850];
    // the rule: is the task too heavy for any fog node?
    const gx = 560, gy = 680;
    const aG = prog(t, s(0.8), s(1.5), easeBack);
    gate(ctx, th, gx, gy, clamp(aG), txt.rule || "Too heavy?");
    // the cloud, top right
    const cX = 1640, cY = 200;
    cloud(ctx, th, cX, cY, 0.7, prog(t, s(1.2), s(1.8)));
    // heavy task: to the gate, then straight up to the cloud
    const kh = prog(t, s(1.6), s(2.8), easeInOut);
    const kh2 = prog(t, s(3.0), s(4.6), easeInOut);
    if (kh > 0 && kh2 < 1) {
      const p = kh2 > 0 ? bez([gx, gy - 90], [900, 80], [cX - 110, cY + 40], kh2) : bez(src, [330, 560], [gx - 90, gy], kh);
      boulder(ctx, p[0], p[1], 36, th);
    }
    pill(ctx, txt.heavy, 1040, 210, th, { size: 30, color: th.ink, alpha: window_(t, s(3.0), s(6.4), 0.4) });
    // light task: to the gate (it passes), waits, then goes to the agent's pick
    const opts = txt.options || [];
    const masked = new Set(txt.masked || []);
    const pick = txt.pick ?? 0;
    const cw = 168, ch = 132, gap = 20, ox = 720, oy = 720;
    const scan = prog(t, s(9.2), s(11.0), (x) => x);
    const chosen = prog(t, s(11.0), s(11.4));
    opts.forEach((name, i) => {
      const a = prog(t, s(5.4) + i * s(0.12), s(5.9) + i * s(0.12), easeBack);
      if (a <= 0) return;
      const x = ox + i * (cw + gap), y = oy - ch / 2;
      const m = masked.has(i) ? prog(t, s(7.0) + i * s(0.15), s(7.6) + i * s(0.15)) : 0;
      const isPick = i === pick;
      const pickK = isPick ? chosen : 0;
      const scanning = scan > 0 && scan < 1 && Math.abs(scan * opts.length - i - 0.5) < 0.6 && !masked.has(i);
      const dim = 1 - 0.6 * m;
      ctx.save();
      ctx.globalAlpha *= clamp(a) * dim;
      ctx.translate(x + cw / 2, y + ch / 2);
      const sc = lerp(0.8, 1, clamp(a)) * (1 + 0.08 * pickK);
      ctx.scale(sc, sc);
      roundRect(ctx, -cw / 2, -ch / 2, cw, ch, 18);
      ctx.fillStyle = pickK > 0 ? rgba(th.green, 0.18 * pickK) : th.bg2;
      ctx.fill();
      if (pickK > 0) glow(ctx, th.green, 30 * pickK);
      ctx.strokeStyle = pickK > 0 ? th.green : scanning ? th.cyan : th.line;
      ctx.lineWidth = pickK > 0 || scanning ? 4 : 2.5;
      if (m > 0) ctx.setLineDash([8, 8]);
      ctx.stroke();
      ctx.restore();
      text(ctx, name, x + cw / 2, y + 52, { size: 30, weight: 700, color: th.ink, align: "center", baseline: "middle", alpha: clamp(a) * dim });
      if (!masked.has(i)) {
        // the agent's score for this option
        const val = [0.55, 0, 0.92, 0.48, 0, 0.36][i % 6];
        const bk = prog(t, s(9.2) + i * s(0.25), s(9.8) + i * s(0.25), easeOut);
        ctx.save();
        ctx.globalAlpha *= clamp(a);
        roundRect(ctx, x + 24, y + ch - 38, cw - 48, 12, 6);
        ctx.fillStyle = "#0c1322";
        ctx.fill();
        roundRect(ctx, x + 24, y + ch - 38, (cw - 48) * val * bk, 12, 6);
        ctx.fillStyle = isPick ? th.green : th.cyan;
        ctx.fill();
        ctx.restore();
      } else if (m > 0) {
        badge(ctx, x + cw / 2, y + ch - 34, 18 * m, false, th.red, m);
      }
    });
    text(ctx, "ruled out", ox + cw * 2.5 + gap * 2, oy + ch / 2 + 54, { size: 26, weight: 600, color: th.red, align: "center", alpha: window_(t, s(7.4), s(9.4), 0.4) });
    const kl = prog(t, s(4.6), s(5.6), easeInOut);
    if (kl > 0 && kl < 1) {
      const p = bez(src, [330, 600], [gx - 80, gy], kl);
      packet(ctx, p[0], p[1], 26, th.blue);
    }
    const kgo = prog(t, s(11.4), s(12.4), easeInOut);
    if (t >= s(5.6) && kgo < 1) {
      const end = [ox + pick * (cw + gap) + cw / 2, oy - ch / 2 - 6];
      const p = kgo > 0 ? bez([gx + 90, gy], [(gx + end[0]) / 2, gy - 260], end, kgo) : [gx + 90 + Math.sin(t * 5) * 2, gy];
      packet(ctx, p[0], p[1], 26, th.blue);
    }
    // the agent above the cards
    const ax = 1250, ay = 430;
    const aA = prog(t, s(8.2), s(8.9), easeBack);
    node(ctx, th, ax, ay, 80 * clamp(aA), th.cyan, clamp(aA));
    network(ctx, th, ax, ay, 96, 86, 1, clamp(aA), th.cyan, t, 6);
    text(ctx, "agent", ax, ay - 110, { size: 32, weight: 700, color: th.cyan, align: "center", alpha: clamp(aA) });
    // scanning beam from the agent to the option it is looking at
    if (scan > 0 && scan < 1) {
      const i = Math.min(opts.length - 1, Math.floor(scan * opts.length));
      if (!masked.has(i)) {
        ctx.save();
        ctx.strokeStyle = rgba(th.cyan, 0.5);
        ctx.lineWidth = 3;
        ctx.setLineDash([6, 8]);
        ctx.beginPath();
        ctx.moveTo(ax, ay + 80);
        ctx.lineTo(ox + i * (cw + gap) + cw / 2, oy - ch / 2);
        ctx.stroke();
        ctx.restore();
      }
    }
    // keeps learning: a loop around the agent
    const al = prog(t, s(12.6), s(13.4), easeOut);
    if (al > 0) {
      ctx.save();
      ctx.globalAlpha *= al;
      ctx.strokeStyle = th.green;
      ctx.lineWidth = 5;
      glow(ctx, th.green, 14);
      const a0 = t * 2.4;
      ctx.beginPath();
      ctx.arc(ax, ay, 104, a0, a0 + Math.PI * 1.5);
      ctx.stroke();
      ctx.fillStyle = th.green;
      ctx.beginPath();
      ctx.arc(ax + 104 * Math.cos(a0 + Math.PI * 1.5), ay + 104 * Math.sin(a0 + Math.PI * 1.5), 9, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      pill(ctx, txt.learning, ax - 330, ay, th, { size: 30, color: th.ink, fill: rgba(th.green, 0.15), stroke: rgba(th.green, 0.6), alpha: al });
    }
  },

  // ------------------------------------------------------------------------------------------
  footage(ctx, t, env) {
    const { th, txt, footage } = env;
    const s = T(env, 13);
    const a = prog(t, 0, s(0.9), easeOut);
    const fw = 1500, fh = Math.round((fw * 9) / 16);
    const x = (W - fw) / 2, y = 175;
    ctx.save();
    ctx.translate(W / 2, y + fh / 2);
    const sc = lerp(0.92, 1, a);
    ctx.scale(sc, sc);
    ctx.translate(-W / 2, -(y + fh / 2));
    // browser-like window
    roundRect(ctx, x - 2, y - 46, fw + 4, fh + 48, 18);
    ctx.fillStyle = "#1c2638";
    ctx.fill();
    ["#ef4444", "#f59e0b", "#22c55e"].forEach((c, i) => {
      ctx.fillStyle = c;
      ctx.beginPath();
      ctx.arc(x + 26 + i * 26, y - 23, 7, 0, Math.PI * 2);
      ctx.fill();
    });
    text(ctx, "imadbenmadi.github.io/pcnme-history-viewer", x + fw / 2, y - 16, { size: 20, weight: 500, color: th.muted, align: "center" });
    ctx.save();
    roundRect(ctx, x, y, fw, fh, 4);
    ctx.clip();
    if (footage) ctx.drawImage(footage, x, y, fw, fh);
    else { ctx.fillStyle = "#e5e7eb"; ctx.fillRect(x, y, fw, fh); }
    ctx.restore();
    // callouts: boxes in the recording's own pixels (1600 wide), from script.yaml
    const k = fw / 1600;
    for (const c of env.scene.callouts || []) {
      const a = window_(t, c.at, c.until, 0.35);
      if (a <= 0) continue;
      const col = th[c.color] || c.color;
      const [x0, y0, x1, y1] = c.box;
      ctx.save();
      ctx.globalAlpha *= a;
      glow(ctx, col, 18);
      ctx.strokeStyle = col;
      ctx.lineWidth = 4;
      roundRect(ctx, x + x0 * k, y + y0 * k, (x1 - x0) * k, (y1 - y0) * k, 10);
      ctx.stroke();
      ctx.restore();
      pill(ctx, c.label, x + ((x0 + x1) / 2) * k, y + y1 * k + 40, th, { size: 26, color: th.ink, fill: rgba(col, 0.9), stroke: null, alpha: a });
    }
    ctx.restore();
    caption(ctx, txt.caption, th, prog(t, s(0.6), s(1.3), easeOut), 100);
  },

  // ------------------------------------------------------------------------------------------
  results(ctx, t, env) {
    const { th, txt, cfg } = env;
    const s = T(env, 15);
    const R = cfg.results;
    text(ctx, txt.title, 960, 150, { size: 64, weight: 800, display: true, color: th.ink, align: "center", alpha: prog(t, s(0.2), s(0.9), easeOut) });
    text(ctx, R.scenario_label, 960, 205, { size: 28, weight: 500, color: th.muted, align: "center", alpha: prog(t, s(0.5), s(1.1), easeOut) });
    const x0 = 560, wmax = 1040, lo = 80, hi = 100;
    const ys = [340, 480, 620];
    const aAx = prog(t, s(0.8), s(1.4));
    // axis ticks
    ctx.save();
    ctx.globalAlpha *= aAx;
    for (const v of [80, 85, 90, 95, 100]) {
      const x = x0 + ((v - lo) / (hi - lo)) * wmax;
      ctx.strokeStyle = th.grid;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(x, 270);
      ctx.lineTo(x, 700);
      ctx.stroke();
      text(ctx, `${v} %`, x, 735, { size: 22, weight: 500, color: th.muted, align: "center" });
    }
    ctx.restore();
    R.on_time.forEach((row, i) => {
      const t0 = s(1.2) + i * s(0.9);
      const k = prog(t, t0, t0 + s(1.6), easeOut);
      const col = row.highlight ? th.blue : "#475569";
      const y = ys[i];
      text(ctx, row.name, x0 - 30, y + 12, { size: 34, weight: row.highlight ? 800 : 600, color: row.highlight ? th.ink : "#cbd5e1", align: "right", alpha: prog(t, t0 - s(0.2), t0 + s(0.3)) });
      const v = lerp(lo, row.value, k);
      const w = ((v - lo) / (hi - lo)) * wmax;
      if (k > 0) {
        ctx.save();
        if (row.highlight) glow(ctx, th.blue, 30);
        roundRect(ctx, x0, y - 34, Math.max(w, 8), 76, 14);
        ctx.fillStyle = col;
        ctx.fill();
        ctx.restore();
        text(ctx, `${v.toFixed(1)} %`, x0 + w + 20, y + 14, { size: 40, weight: 800, display: true, color: row.highlight ? th.ink : "#cbd5e1", alpha: clamp(k * 3) });
      }
    });
    text(ctx, "axis starts at 80 %", x0, 770, { size: 20, weight: 500, color: rgba(th.muted, 0.8), alpha: aAx });
    // energy per task
    const aE = prog(t, s(8.4), s(9.2), easeOut);
    text(ctx, txt.energy_title, 960, 860, { size: 34, weight: 700, color: th.ink, align: "center", alpha: aE });
    R.on_time.forEach((row, i) => {
      const a = prog(t, s(9.0) + i * s(0.4), s(9.5) + i * s(0.4), easeBack);
      const x = 960 + (i - 1) * 360;
      const label = `${row.name} · ${row.energy.toFixed(2)} J`;
      pill(ctx, label, x, 945, th, {
        size: 28, alpha: clamp(a),
        color: row.highlight ? th.ink : "#cbd5e1",
        fill: row.highlight ? rgba(th.green, 0.18) : th.bg2,
        stroke: row.highlight ? th.green : th.line,
      });
    });
    const lead = prog(t, s(10.8), s(11.4), easeBack);
    if (lead > 0) text(ctx, "least energy", 960 - 360, 1010, { size: 24, weight: 700, color: th.green, align: "center", alpha: clamp(lead) });
  },

  // ------------------------------------------------------------------------------------------
  coldstart(ctx, t, env) {
    const { th, txt, data, cfg } = env;
    const s = T(env, 12);
    text(ctx, txt.title, 960, 140, { size: 56, weight: 800, display: true, color: th.ink, align: "center", alpha: prog(t, s(0.2), s(0.9), easeOut) });
    const pb = { x: 300, y: 230, w: 1100, h: 600 };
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
    text(ctx, "on time", pb.x - 20, pb.y - 30, { size: 24, weight: 600, color: th.muted, align: "right" });
    text(ctx, "training episodes →", pb.x + pb.w, pb.y + pb.h + 50, { size: 24, weight: 600, color: th.muted, align: "right" });
    ctx.restore();
    const series = [
      { key: "scratch", color: "#94a3b8", label: txt.scratch, first: cfg.results.first_episode.scratch },
      { key: "pcnme", color: th.blue, label: txt.pcnme, first: cfg.results.first_episode.pcnme },
    ];
    const n = data ? Math.max(data.pcnme.length, data.scratch.length) : 1;
    const k = prog(t, s(1.4), s(8.0), easeInOut);
    series.forEach((se, si) => {
      const ys = data ? trailing(data[se.key], 8) : [];
      const px = (i) => pb.x + (i / (n - 1)) * pb.w;
      const py = (v) => pb.y + pb.h - ((clamp(v * 100, lo, hi) - lo) / (hi - lo)) * pb.h;
      ctx.save();
      ctx.strokeStyle = se.color;
      ctx.lineWidth = si ? 6 : 5;
      ctx.lineJoin = "round";
      if (si) glow(ctx, th.blue, 16);
      ctx.beginPath();
      const last = Math.floor(k * (ys.length - 1));
      for (let i = 0; i <= last; i++) {
        if (i === 0) ctx.moveTo(px(i), py(ys[i])); else ctx.lineTo(px(i), py(ys[i]));
      }
      ctx.stroke();
      ctx.restore();
      if (ys.length) {
        // first-episode marker and its value
        const a = prog(t, s(1.6) + si * s(0.6), s(2.2) + si * s(0.6), easeBack);
        ctx.save();
        ctx.fillStyle = se.color;
        ctx.globalAlpha *= clamp(a);
        glow(ctx, se.color, 20);
        ctx.beginPath();
        ctx.arc(px(0), py(ys[0]), 12, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
        pill(ctx, `${se.first.toFixed(1)} %`, px(0) + 110, py(ys[0]) + (si ? -46 : 46), th, { size: 30, color: th.ink, fill: si ? rgba(th.blue, 0.25) : th.bg2, stroke: se.color, alpha: clamp(a) });
        // label at the end of the line
        const al = prog(t, s(7.6), s(8.4), easeOut);
        const lastV = ys[ys.length - 1];
        text(ctx, se.label, px(ys.length - 1) + 24, py(lastV) + 10, { size: 28, weight: 700, color: se.color === th.blue ? th.ink : "#cbd5e1", alpha: al, maxWidth: 420 });
      }
    });
    text(ctx, "lines: average of the last 8 episodes", pb.x + pb.w / 2, pb.y + pb.h + 50, { size: 22, weight: 500, color: rgba(th.muted, 0.85), align: "center", alpha: aAx });
    text(ctx, "episode 1", pb.x, pb.y + pb.h + 50, { size: 24, weight: 600, color: th.muted, alpha: aAx });
  },

  // ------------------------------------------------------------------------------------------
  scope(ctx, t, env) {
    const { th, txt } = env;
    const s = T(env, 8.5);
    const tiles = txt.tiles || [];
    const tw = 300, gap = 36;
    const x0 = (W - (tiles.length * tw + (tiles.length - 1) * gap)) / 2;
    tiles.forEach((tile, i) => {
      const a = prog(t, s(0.3) + i * s(0.35), s(0.9) + i * s(0.35), easeBack);
      if (a <= 0) return;
      const x = x0 + i * (tw + gap), y = 360;
      ctx.save();
      ctx.globalAlpha *= clamp(a);
      ctx.translate(x + tw / 2, y + 180);
      ctx.scale(lerp(0.7, 1, clamp(a)), lerp(0.7, 1, clamp(a)));
      roundRect(ctx, -tw / 2, -180, tw, 360, 26);
      ctx.fillStyle = th.bg2;
      ctx.fill();
      ctx.strokeStyle = i === tiles.length - 1 ? th.cyan : th.line;
      ctx.lineWidth = 3;
      ctx.stroke();
      ctx.restore();
      const num = parseFloat(tile.value);
      const shown = Number.isFinite(num) ? String(Math.round(lerp(0, num, prog(t, s(0.5) + i * s(0.35), s(1.6) + i * s(0.35), easeOut)))) : tile.value;
      text(ctx, shown, x + tw / 2, y + 190, { size: 130, weight: 800, display: true, color: th.ink, align: "center", alpha: clamp(a) });
      text(ctx, tile.label, x + tw / 2, y + 270, { size: 30, weight: 600, color: th.muted, align: "center", alpha: clamp(a), maxWidth: tw - 30 });
    });
  },

  // ------------------------------------------------------------------------------------------
  end(ctx, t, env) {
    const { th, txt, cfg, photo } = env;
    const s = T(env, 11);
    const a = prog(t, s(0.1), s(0.9), easeBack);
    if (photo) photoCircle(ctx, photo, 470, 440, 190, th.blue, prog(t, s(0.3), s(1.4)), clamp(a));
    const an = prog(t, s(0.5), s(1.1), easeOut);
    text(ctx, cfg.author.name, 470, 720, { size: 46, weight: 700, color: th.ink, align: "center", alpha: an });
    const sub = [cfg.author.role, cfg.author.affiliation].filter(Boolean);
    sub.forEach((line, i) => text(ctx, line, 470, 770 + i * 40, { size: 28, weight: 500, color: th.muted, align: "center", alpha: an }));
    if (cfg.author.supervisor) text(ctx, cfg.author.supervisor, 470, 770 + sub.length * 40, { size: 26, weight: 500, color: th.muted, align: "center", alpha: an });
    // right: project name and the links
    const x = 900;
    const ap = prog(t, s(0.7), s(1.3), easeOut);
    text(ctx, cfg.project.name, x, 300, { size: 110, weight: 800, display: true, color: th.ink, alpha: ap, spacing: 4 });
    text(ctx, cfg.project.full_name, x, 352, { size: 32, weight: 500, color: th.muted, alpha: ap });
    (cfg.links || []).forEach((l, i) => {
      const ai = prog(t, s(1.3) + i * s(0.3), s(1.8) + i * s(0.3), easeOut);
      if (ai <= 0) return;
      const y = 430 + i * 108;
      ctx.save();
      ctx.globalAlpha *= ai;
      roundRect(ctx, x + (1 - ai) * 40, y, 860, 88, 16);
      ctx.fillStyle = th.bg2;
      ctx.fill();
      ctx.strokeStyle = th.line;
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.fillStyle = [th.blue, th.amber, th.green, th.cyan][i % 4];
      roundRect(ctx, x + (1 - ai) * 40, y, 10, 88, 5);
      ctx.fill();
      ctx.restore();
      text(ctx, l.label, x + 34 + (1 - ai) * 40, y + 34, { size: 24, weight: 600, color: th.muted, alpha: ai });
      text(ctx, l.url, x + 34 + (1 - ai) * 40, y + 70, { size: 30, weight: 600, color: th.ink, alpha: ai, maxWidth: 800 });
    });
    caption(ctx, txt.thanks, th, prog(t, s(4.0), s(4.8), easeOut), 1000);
  },
};

// =============================================================================================
// Small pieces used by several scenes.

/** Trailing mean over the last n points (the first point stays the raw first episode). */
function trailing(v, n) {
  return v.map((_, i) => {
    const a = v.slice(Math.max(0, i - n + 1), i + 1);
    return a.reduce((x, y) => x + y, 0) / a.length;
  });
}

/** A tree seen from above. */
function tree(ctx, x, y, r) {
  ctx.save();
  ctx.fillStyle = "rgba(0,0,0,0.3)";
  ctx.beginPath();
  ctx.arc(x + r * 0.15, y + r * 0.2, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#1f3b2c";
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = "#2c5a3f";
  ctx.beginPath();
  ctx.arc(x - r * 0.25, y - r * 0.25, r * 0.55, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function panel(ctx, th, b, alpha) {
  if (alpha <= 0) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  roundRect(ctx, b.x, b.y, b.w, b.h, 22);
  ctx.fillStyle = rgba(th.bg2, 0.85);
  ctx.fill();
  ctx.strokeStyle = th.line;
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.restore();
}

function chip(ctx, th, str, x, y, ok, alpha) {
  if (alpha <= 0) return;
  const w = measure(ctx, str, 32, 600) + 100;
  ctx.save();
  ctx.globalAlpha *= alpha;
  roundRect(ctx, x - w / 2, y - 34, w, 68, 34);
  ctx.fillStyle = rgba(ok ? th.green : th.red, 0.12);
  ctx.fill();
  ctx.strokeStyle = rgba(ok ? th.green : th.red, 0.6);
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.restore();
  badge(ctx, x - w / 2 + 36, y, 18, ok, ok ? th.green : th.red, alpha);
  text(ctx, str, x - w / 2 + 66, y + 2, { size: 32, weight: 600, color: th.ink, baseline: "middle", alpha });
}

function arrow(ctx, x0, y0, x1, y1, color, k) {
  if (k <= 0) return;
  const x = lerp(x0, x1, k), y = lerp(y0, y1, k);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 6;
  ctx.lineCap = "round";
  glow(ctx, color, 14);
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x, y);
  ctx.stroke();
  const ang = Math.atan2(y1 - y0, x1 - x0);
  ctx.translate(x, y);
  ctx.rotate(ang);
  ctx.beginPath();
  ctx.moveTo(10, 0);
  ctx.lineTo(-14, -14);
  ctx.lineTo(-14, 14);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function cross(ctx, x, y, r, color, alpha) {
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

/** A camera frame thumbnail with a few detection boxes. */
function frameCard(ctx, th, x, y, sc, alpha, seed) {
  if (alpha <= 0) return;
  const w = 200 * sc, h = 120 * sc;
  ctx.save();
  ctx.globalAlpha *= alpha;
  roundRect(ctx, x - w / 2, y - h / 2, w, h, 8 * sc);
  ctx.fillStyle = "#1e2a40";
  ctx.fill();
  ctx.strokeStyle = rgba(th.blue, 0.9);
  ctx.lineWidth = 2;
  ctx.stroke();
  // horizon + road
  ctx.fillStyle = "#26354f";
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

/** A larger street frame with detection boxes appearing at the given times. */
function streetFrame(ctx, th, x, y, w, h, t, times) {
  ctx.save();
  roundRect(ctx, x, y, w, h, 18);
  ctx.clip();
  const sky = ctx.createLinearGradient(0, y, 0, y + h);
  sky.addColorStop(0, "#1b2740");
  sky.addColorStop(0.5, "#22314d");
  sky.addColorStop(1, "#141d2e");
  ctx.fillStyle = sky;
  ctx.fillRect(x, y, w, h);
  // buildings
  const r = rng(42);
  for (let i = 0; i < 12; i++) {
    const bw = 40 + r() * 70, bh = 60 + r() * 140, bx = x + i * (w / 12);
    ctx.fillStyle = mix("#1a2438", "#2a3a57", r());
    ctx.fillRect(bx, y + h * 0.5 - bh, bw, bh);
  }
  // road in perspective
  ctx.fillStyle = "#2b3a55";
  ctx.beginPath();
  ctx.moveTo(x + w * 0.45, y + h * 0.5);
  ctx.lineTo(x + w * 0.55, y + h * 0.5);
  ctx.lineTo(x + w * 0.98, y + h);
  ctx.lineTo(x + w * 0.02, y + h);
  ctx.closePath();
  ctx.fill();
  ctx.strokeStyle = rgba("#e2e8f0", 0.6);
  ctx.lineWidth = 4;
  ctx.setLineDash([26, 22]);
  ctx.lineDashOffset = -t * 120;
  ctx.beginPath();
  ctx.moveTo(x + w * 0.5, y + h * 0.5);
  ctx.lineTo(x + w * 0.5, y + h);
  ctx.stroke();
  ctx.setLineDash([]);
  // objects: a car ahead, a person, a sign
  ctx.fillStyle = "#e8b84a";
  roundRect(ctx, x + w * 0.42, y + h * 0.6, w * 0.16, h * 0.13, 8);
  ctx.fill();
  ctx.fillStyle = "#cbd5e1";
  ctx.beginPath();
  ctx.arc(x + w * 0.16, y + h * 0.56, 11, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillRect(x + w * 0.16 - 9, y + h * 0.56 + 12, 18, 46);
  ctx.fillStyle = "#94a3b8";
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
    { b: [x + w * 0.40, y + h * 0.56, w * 0.20, h * 0.21], c: th.green, l: "car" },
    { b: [x + w * 0.12, y + h * 0.49, w * 0.09, h * 0.26], c: th.amber, l: "person" },
    { b: [x + w * 0.79, y + h * 0.27, w * 0.09, h * 0.17], c: th.blue, l: "sign" },
  ];
  boxes.forEach((o, i) => {
    const a = prog(t, times[i], times[i] + 0.3, easeBack);
    if (a <= 0) return;
    ctx.save();
    ctx.globalAlpha *= clamp(a);
    glow(ctx, o.c, 12);
    ctx.strokeStyle = o.c;
    ctx.lineWidth = 4;
    const [bx, by, bw, bh] = o.b;
    const sc = lerp(1.3, 1, clamp(a));
    ctx.strokeRect(bx + (bw * (1 - sc)) / 2, by + (bh * (1 - sc)) / 2, bw * sc, bh * sc);
    ctx.restore();
    pill(ctx, o.l, o.b[0] + measure(ctx, o.l, 20, 700) / 2 + 16, o.b[1] - 18, th, { size: 20, color: "#0a0f1a", fill: o.c, stroke: null, alpha: clamp(a), padX: 12 });
  });
}

function hourglass(ctx, th, x, y, sc, t, alpha) {
  if (alpha <= 0) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.translate(x, y);
  ctx.rotate(Math.floor(t / 1.2) % 2 ? Math.PI * prog(t % 1.2, 1.0, 1.2) : Math.PI * prog(t % 1.2, 1.0, 1.2));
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
  glow(ctx, th.cyan, 18);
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
  const g = ctx.createRadialGradient(x, y, 0, x, y, r);
  g.addColorStop(0, rgba(color, 0.22));
  g.addColorStop(1, rgba(color, 0.06));
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
  glow(ctx, color, 30);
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

function axes(ctx, th, b, xl, yl, alpha) {
  if (alpha <= 0) return;
  ctx.save();
  ctx.globalAlpha *= alpha;
  ctx.strokeStyle = "#5b6b86";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(b.x, b.y);
  ctx.lineTo(b.x, b.y + b.h);
  ctx.lineTo(b.x + b.w, b.y + b.h);
  ctx.stroke();
  ctx.restore();
  text(ctx, `${xl} →`, b.x + b.w, b.y + b.h + 44, { size: 28, weight: 600, color: th.muted, align: "right", alpha });
  ctx.save();
  ctx.translate(b.x - 30, b.y);
  ctx.rotate(-Math.PI / 2);
  text(ctx, `← ${yl}`, 0, 0, { size: 28, weight: 600, color: th.muted, align: "right", alpha });
  ctx.restore();
  text(ctx, "lower is better", b.x + 20, b.y + b.h - 18, { size: 20, weight: 500, color: rgba(th.muted, 0.8), alpha });
}

function demoCard(ctx, th, x, y, a, i) {
  ctx.save();
  ctx.globalAlpha *= a;
  ctx.translate(x + 170, y + 60);
  ctx.scale(lerp(0.8, 1, a), lerp(0.8, 1, a));
  roundRect(ctx, -170, -60, 340, 120, 16);
  ctx.fillStyle = th.bg2;
  ctx.fill();
  ctx.strokeStyle = rgba(th.amber, 0.7);
  ctx.lineWidth = 2.5;
  ctx.stroke();
  // situation → choice
  for (let k = 0; k < 4; k++) {
    ctx.fillStyle = rgba(th.blue, 0.35 + 0.15 * ((i + k) % 3));
    roundRect(ctx, -140 + k * 34, -30, 24, 60 - ((i * 7 + k * 11) % 30), 5);
    ctx.fill();
  }
  ctx.strokeStyle = th.amber;
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(10, 0); ctx.lineTo(70, 0);
  ctx.stroke();
  ctx.fillStyle = th.amber;
  ctx.beginPath();
  ctx.moveTo(80, 0); ctx.lineTo(64, -10); ctx.lineTo(64, 10); ctx.closePath();
  ctx.fill();
  roundRect(ctx, 96, -24, 48, 48, 10);
  ctx.fillStyle = rgba(th.green, 0.3);
  ctx.fill();
  ctx.strokeStyle = th.green;
  ctx.stroke();
  ctx.restore();
}

/** The TOF rule: a checkpoint box with its question. */
function gate(ctx, th, x, y, a, label) {
  if (a <= 0) return;
  ctx.save();
  ctx.globalAlpha *= a;
  ctx.translate(x, y);
  ctx.scale(lerp(0.6, 1, a), lerp(0.6, 1, a));
  roundRect(ctx, -90, -90, 180, 180, 26);
  ctx.fillStyle = th.bg2;
  ctx.fill();
  glow(ctx, rgba(th.amber, 0.5), 20);
  ctx.strokeStyle = th.amber;
  ctx.lineWidth = 4;
  ctx.stroke();
  ctx.shadowBlur = 0;
  // a balance scale
  ctx.strokeStyle = th.amber;
  ctx.lineWidth = 5;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(0, -52); ctx.lineTo(0, 6);
  ctx.moveTo(-40, -40); ctx.lineTo(40, -40);
  ctx.moveTo(-22, 6); ctx.lineTo(22, 6);
  ctx.stroke();
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.arc(-40, -22, 14, 0, Math.PI);
  ctx.moveTo(26, -22);
  ctx.arc(40, -22, 14, 0, Math.PI);
  ctx.stroke();
  ctx.restore();
  text(ctx, label, x, y + 60, { size: 26, weight: 700, color: th.ink, align: "center", alpha: a });
}

/** A heavy task: a big grey block. */
function boulder(ctx, x, y, r, th) {
  ctx.save();
  glow(ctx, rgba(th.violet, 0.6), 20);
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
  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.restore();
}
