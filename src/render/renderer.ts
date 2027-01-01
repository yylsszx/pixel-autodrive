// 浏览器渲染器 v2：地面纹理用仿射变换贴图（旋转 / 俯仰 / 缩放交给 Canvas），静态物按区块分带烘焙缓存，
// 动态物（车辆、灯头、特效）按深度带插入。逻辑分辨率与清晰度档位由 resize() 决定。
import { World, CHUNK, CHUNKS_PER_SIDE } from '../engine/world.ts';
import type { Sim } from '../engine/sim.ts';
import { Camera, PAL, heightScale, reproj, angleDiff } from './projection.ts';
import { renderGroundTexture } from './ground.ts';
import { bakeChunk, chunkStatics, spriteForFallback, pixToCanvas, BAND, type ChunkLayer } from './layers.ts';
import { vehicleSprite, signalPoleSprite, signalHeadSprite, setBuildingYawSteps, type Sprite } from './sprites.ts';

import { RAYS } from '../engine/sensors.ts';
import { GOD_CFG, GOD_OFF, PDP_STATIONS } from '../engine/av/stack.ts';
import type { Fx } from './fx.ts';

export interface OverlayFlags { lidar: boolean; path: boolean; npcPaths: boolean; markers: boolean; perception: boolean; god: boolean; }

/** 渲染用的车辆位姿（可插值） */
export interface VehiclePose { x: number; y: number; heading: number; vehicle: import('../engine/vehicle.ts').Vehicle; }

export interface DrawArgs {
  sim: Sim;
  cam: Camera;
  poses: VehiclePose[];
  flags: OverlayFlags;
  war: boolean;
  fx: Fx;
  /** 相机正在被手势改变：跳过静态物，待稳定后再烘焙 */
  viewChanging: boolean;
  /** 当前目标点（战争之城检查站），无则 null */
  goal: { x: number; y: number } | null;
  /** 弹着预警 [{x, y, frac}] */
  shells: { x: number; y: number; frac: number }[];
  /** 受击红闪 0..1 */
  damageFlash: number;
}

interface TexEntry { canvas: HTMLCanvasElement; kpx: number; junctionIds: number[]; last: number; }

const wrap = (v: number): number => ((v % CHUNKS_PER_SIDE) + CHUNKS_PER_SIDE) % CHUNKS_PER_SIDE;

/** 微基准：200 次 1° 旋转贴图 vs 轴对齐贴图（各以读像素强制刷新），旋转耗时不超过轴对齐 4 倍且 < 8 ms 视为"快" */
function benchRotate(): boolean {
  if (typeof document === 'undefined') return false;
  try {
    const dst = document.createElement('canvas'); dst.width = 320; dst.height = 320;
    const g = dst.getContext('2d')!;
    g.imageSmoothingEnabled = false;
    const src = document.createElement('canvas'); src.width = 128; src.height = 128;
    const sg = src.getContext('2d')!; sg.fillStyle = '#778'; sg.fillRect(0, 0, 128, 128);
    const run = (rot: boolean): number => {
      const t0 = performance.now();
      for (let i = 0; i < 200; i++) {
        const x = (i % 16) * 16; const y = (i % 8) * 32;
        if (rot) g.setTransform(0.9998, 0.02, -0.02, 0.9998, x, y); else g.setTransform(1, 0, 0, 1, x, y);
        g.drawImage(src, 0, 0);
      }
      g.getImageData(0, 0, 1, 1);
      return performance.now() - t0;
    };
    run(true); run(false);
    const rot = run(true); const axis = run(false);
    return rot < Math.max(8, axis * 4);
  } catch {
    return false;
  }
}

export class Renderer {
  private ctx: CanvasRenderingContext2D;
  private canvas: HTMLCanvasElement;
  private textures = new Map<string, TexEntry>();
  private layers = new Map<string, ChunkLayer>();
  private frame = 0;
  flashes: { t: number; x: number; y: number; color: string }[] = [];
  /** 统计（HUD 用）：各阶段每帧耗时与峰值，便于定位卡顿 */
  stats = { drawCalls: 0, baked: 0, pending: 0, bakeMs: 0, texMs: 0, bandMs: 0, otherMs: 0, max: { tex: 0, bake: 0, band: 0, other: 0, bakeOne: 0, texOne: 0 } };
  private frameT0 = 0;
  private mark(): number { const n = performance.now(); const d = n - this.frameT0; this.frameT0 = n; return d; }

  /** 旋转贴图是否足够快（GPU 加速）：启动时微基准测量；软件渲染下改用逐精灵回退，避免旋转贴图拖慢帧率 */
  rotateFast = false;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d', { alpha: false });
    if (!ctx) throw new Error('canvas 2d 不可用');
    this.ctx = ctx;
    this.rotateFast = benchRotate();
    setBuildingYawSteps(this.rotateFast ? 72 : 24);
  }

  /** 调整逻辑分辨率：resTarget = 目标逻辑宽度（像素）；放大倍数取整数 */
  resize(cssW: number, cssH: number, dpr: number, resTarget = 1280): number {
    const M = Math.max(1, Math.round((cssW * dpr) / resTarget));
    const w = Math.max(320, Math.floor((cssW * dpr) / M));
    const h = Math.max(240, Math.floor((cssH * dpr) / M));
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    return M;
  }

  get magnification(): number { return Math.max(1, Math.round(window.innerWidth / this.canvas.width * (window.devicePixelRatio || 1))); }

  /** 地面纹理（按区块 + LOD 缓存）；generate = false 时未缓存则返回 null（由调用方画占位色块，避免一帧内生成过多） */
  private texture(world: World, i: number, j: number, war: boolean, S: number, generate = true): TexEntry | null {
    const kpx = S >= 4 ? 6 : S >= 3 ? 4 : 3;
    const key = `${i},${j},${kpx},${war ? 1 : 0}`;
    let e = this.textures.get(key);
    if (!e && !generate) return null;
    if (!e) {
      const tt = performance.now();
      const t = renderGroundTexture(world, i, j, kpx, war);
      const dt = performance.now() - tt; if (dt > this.stats.max.texOne) this.stats.max.texOne = dt;
      e = { canvas: pixToCanvas(t.pix), kpx, junctionIds: t.junctionIds, last: 0 };
      this.textures.set(key, e);
      if (this.textures.size > 160) {
        const entries = [...this.textures.entries()].sort((a, b) => a[1].last - b[1].last);
        for (let k = 0; k < 80; k++) this.textures.delete(entries[k][0]);
      }
    }
    e.last = this.frame;
    return e;
  }

  /** 清空缓存（切换城市时） */
  invalidateAll(): void {
    this.textures.clear();
    this.layers.clear();
  }

  /** 可见区块列表（核心坐标，含环面回绕的展开） */
  visibleChunks(cam: Camera): { i: number; j: number; cx: number; cy: number; depth: number }[] {
    const b = cam.visibleBounds(24);
    const i0 = Math.floor(b.x0 / CHUNK); const i1 = Math.floor(b.x1 / CHUNK);
    const j0 = Math.floor(b.y0 / CHUNK); const j1 = Math.floor(b.y1 / CHUNK);
    const out: { i: number; j: number; cx: number; cy: number; depth: number }[] = [];
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const cx = i * CHUNK + CHUNK / 2; const cy = j * CHUNK + CHUNK / 2;
      out.push({ i, j, cx, cy, depth: cam.depth(cx, cy) });
    }
    return out;
  }

  /** 预热：地面纹理 + 静态层（分帧，预算毫秒）。返回是否完成 */
  prewarm(world: World, cam: Camera, war: boolean, budgetMs: number): boolean {
    const t0 = performance.now();
    const chunks = this.visibleChunks(cam);
    for (const c of chunks) {
      this.texture(world, wrap(c.i), wrap(c.j), war, cam.S);
      if (performance.now() - t0 > budgetMs) return false;
    }
    return this.ensureLayers(world, cam, war, chunks, budgetMs - (performance.now() - t0));
  }

  /** 图层缓存键：不含朝向 / 俯仰，缓存图层可通过重投影矩阵用于相近视角 */
  private layerKey(c: { i: number; j: number }, cam: Camera, war: boolean): string {
    return `${c.i},${c.j},${cam.S},${war ? 1 : 0}`;
  }

  /** 图层与当前视角的偏差是否小到只需重投影（朝向 ≤ 8°，俯仰 ≤ 0.08） */
  private layerUsable(l: ChunkLayer | undefined, cam: Camera): l is ChunkLayer {
    if (!l || !l.complete) return false;
    const dy = Math.abs(angleDiff(cam.yaw, l.yaw)); const dk = Math.abs(cam.k - l.k);
    if (dy > 0.14 || dk > 0.08) return false;
    // 软件渲染下旋转贴图很慢：只有变换近似单位矩阵时才用缓存图层，否则走逐精灵回退
    if (!this.rotateFast && (dy > 0.003 || dk > 0.003)) return false;
    return true;
  }

  /** 偏差在"新鲜"范围内：无需重烘（朝向 ≤ 2.5°，俯仰 ≤ 0.03） */
  private layerFresh(l: ChunkLayer | undefined, cam: Camera): boolean {
    if (!l || !l.complete) return false;
    return Math.abs(angleDiff(cam.yaw, l.yaw)) <= 0.044 && Math.abs(cam.k - l.k) <= 0.03;
  }

  private prevYaw = NaN;
  private prevK = NaN;
  /** 为可见区块烘焙静态层（按离相机中心远近排序，预算内尽量多），返回是否全部完成。
   *  相机正在旋转 / 俯仰时只烘焙偏差过大（> 8°）的区块，其余等稳定后再烘，避免追尾转向时反复重烘造成垃圾回收卡顿 */
  private ensureLayers(world: World, cam: Camera, war: boolean, chunks: { i: number; j: number; cx: number; cy: number }[], budgetMs: number): boolean {
    const t0 = performance.now();
    const rotating = Number.isFinite(this.prevYaw) && (Math.abs(angleDiff(cam.yaw, this.prevYaw)) > 0.0015 || Math.abs(cam.k - this.prevK) > 0.001);
    this.prevYaw = cam.yaw; this.prevK = cam.k;
    const keyOf = (c: { i: number; j: number }): string => this.layerKey(c, cam, war);
    const pending = rotating
      ? chunks.filter((c) => !this.layerUsable(this.layers.get(keyOf(c)), cam))
      : chunks.filter((c) => !this.layerFresh(this.layers.get(keyOf(c)), cam));
    if (pending.length === 0) return true;
    pending.sort((a, b) => Math.hypot(a.cx - cam.cx, a.cy - cam.cy) - Math.hypot(b.cx - cam.cx, b.cy - cam.cy));
    for (const c of pending) {
      const tb = performance.now();
      const l = bakeChunk(world, c.i, c.j, cam, war);
      const db = performance.now() - tb; if (db > this.stats.max.bakeOne) this.stats.max.bakeOne = db;
      this.layers.set(keyOf(c), l);
      if (this.layers.size > 400) this.layers.clear();
      if (performance.now() - t0 > budgetMs) return false;
    }
    return true;
  }

  draw(a: DrawArgs): void {
    this.frame++;
    this.frameT0 = performance.now();
    const { sim, cam, poses, flags, war, fx } = a;
    const ctx = this.ctx;
    const world = sim.world;
    const ego = sim.ego;
    let drawCalls = 0;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = war ? 'rgb(52,56,60)' : `rgb(${PAL.grass[0]},${PAL.grass[1]},${PAL.grass[2]})`;
    ctx.fillRect(0, 0, cam.w, cam.h);
    const chunks = this.visibleChunks(cam);
    chunks.sort((p, q) => p.depth - q.depth);
    // ---- 地面纹理（仿射变换贴图）
    const c = cam.cos; const s = cam.sin; const k = cam.k; const S = cam.S;
    // 本帧最多生成 1 张地面纹理（约几毫秒）：其余区块先画占位色块，预热循环会随后补齐
    let texLeft = 1;
    const placeholder = war ? '#3a3c40' : `rgb(${PAL.grass[0]},${PAL.grass[1]},${PAL.grass[2]})`;
    for (const ch of chunks) {
      const tex = this.texture(world, wrap(ch.i), wrap(ch.j), war, S, texLeft > 0);
      if (tex) texLeft = 0;
      const X0 = ch.i * CHUNK; const Y0 = ch.j * CHUNK;
      const kp = tex ? tex.kpx : S >= 4 ? 6 : S >= 3 ? 4 : 3;
      // 纹理带 2 纹素出血边：纹理原点对应世界 (X0 − m/kpx, Y0 − m/kpx)
      const Xo = X0 - 2 / kp; const Yo = Y0 - 2 / kp;
      ctx.setTransform(S * (c - s) / kp, S * k * (c + s) / kp, -S * (s + c) / kp, S * k * (c - s) / kp, cam.offsetX + (Xo * (c - s) - Yo * (s + c)) * S, cam.offsetY + (Xo * (c + s) + Yo * (c - s)) * S * k);
      if (tex) ctx.drawImage(tex.canvas, 0, 0);
      else { ctx.fillStyle = placeholder; ctx.fillRect(0, 0, CHUNK * kp + 4, CHUNK * kp + 4); }
      drawCalls++;
    }
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    const texMs = this.mark(); if (texMs > this.stats.max.tex) this.stats.max.tex = texMs;
    fx.drawGround(ctx, cam);
    // ---- 主车感知叠加：视野扇区 / 近距环、看到的车道线（画在地面层之上、建筑之下）
    if (flags.perception) {
      const per = sim.egoPerception;
      if (per) {
        const [ex0, ey0] = cam.toScreen(ego.x, ego.y, 0.2);
        ctx.fillStyle = 'rgba(90,230,255,0.11)';
        ctx.beginPath(); ctx.moveTo(ex0, ey0);
        const a0 = ego.heading - 1.22; const a1 = ego.heading + 1.22;
        for (let q = 0; q <= 24; q++) { const a = a0 + (a1 - a0) * q / 24; const [px, py] = cam.toScreen(ego.x + Math.cos(a) * 55, ego.y + Math.sin(a) * 55, 0.2); ctx.lineTo(px, py); }
        ctx.closePath(); ctx.fill();
        ctx.strokeStyle = 'rgba(90,230,255,0.5)'; ctx.lineWidth = 1; ctx.stroke();
        ctx.beginPath();
        for (let q = 0; q <= 32; q++) { const a = (q / 32) * Math.PI * 2; const [px, py] = cam.toScreen(ego.x + Math.cos(a) * 26, ego.y + Math.sin(a) * 26, 0.2); if (q === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); }
        ctx.stroke();
        if (per.lane.xs.length >= 2 && per.laneVisible > 1) {
          ctx.strokeStyle = 'rgba(120,255,170,0.9)'; ctx.lineWidth = Math.max(1, Math.round(cam.S / 3));
          ctx.beginPath();
          for (let q = 0; q < per.lane.xs.length && per.lane.cum[q] <= per.laneVisible; q++) { const [px, py] = cam.toScreen(per.lane.xs[q], per.lane.ys[q], 0.25); if (q === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); }
          ctx.stroke();
        }
        if (per.junction) { const [px, py] = cam.toScreen(per.junction.entry.x, per.junction.entry.y, 0.3); ctx.fillStyle = per.junction.signal === 2 ? '#ff5a44' : per.junction.signal === 1 ? '#f4d040' : per.junction.signal === 0 ? '#5ce08a' : '#ffffff'; ctx.fillRect(Math.round(px) - 2, Math.round(py) - 2, 4, 4); }
      }
      drawCalls += 3;
    }
    // ---- 深度带范围
    let dMin = Infinity; let dMax = -Infinity;
    for (const ch of chunks) { const d = ch.depth; if (d - 70 < dMin) dMin = d - 70; if (d + 70 > dMax) dMax = d + 70; }
    const bMin = Math.floor(dMin / BAND); const bMax = Math.floor(dMax / BAND);
    // ---- 静态层：烘焙进度
    let pendingStatics: { i: number; j: number }[] = [];
    if (!a.viewChanging) {
      const t0 = performance.now();
      this.ensureLayers(world, cam, war, chunks, 7);
      this.stats.bakeMs = performance.now() - t0; if (this.stats.bakeMs > this.stats.max.bake) this.stats.max.bake = this.stats.bakeMs;
      const stale = (ch: { i: number; j: number }): boolean => !this.layerUsable(this.layers.get(this.layerKey(ch, cam, war)), cam);
      // 回退列表始终按"图层是否可用"计算：软件渲染下"新鲜"（≤ 2.5°，无需重烘）比"可用"（≤ 0.17°，可直接绘制）宽得多，
      // 若只在未烘完时才回退，朝向偏差落在两者之间的区块既不画缓存也不回退，追尾视角里建筑会整片消失
      pendingStatics = chunks.filter(stale);
      this.stats.pending = pendingStatics.length;
    } else pendingStatics = chunks;
    this.stats.baked = chunks.length - pendingStatics.length;
    // 逐精灵回退时的生成预算：手势期间不生成；否则本帧最多再花 6 ms 生成新精灵
    const genUntil = a.viewChanging ? 0 : performance.now() + 6;
    const view = { S: cam.S, yaw: cam.yaw, k: cam.k };
    // ---- 动态项
    interface Dyn { depth: number; band: number; kind: 0 | 1; pose?: VehiclePose; x: number; y: number; jId?: number; entry?: number; }
    const dyn: Dyn[] = [];
    for (const p of poses) { const d = cam.depth(p.x, p.y); dyn.push({ depth: d, band: Math.floor(d / BAND), kind: 0, pose: p, x: p.x, y: p.y }); }
    for (const ch of chunks) {
      const cs = chunkStatics(world, ch.i, ch.j, war);
      for (const d of cs.descs) if (d.kind === 'pole' && d.jId !== undefined) { const dp = cam.depth(d.x, d.y); dyn.push({ depth: dp + 0.01, band: Math.floor((dp + 0.01) / BAND), kind: 1, x: d.x, y: d.y, jId: d.jId, entry: d.entry }); }
    }
    dyn.sort((p, q) => p.depth - q.depth);
    let dynIdx = 0;
    // 主车屏幕位置（遮挡透视用）
    const egoPose = poses.find((p) => p.vehicle === ego);
    let ex = 0; let ey = 0;
    if (egoPose) { [ex, ey] = cam.toScreen(egoPose.x, egoPose.y, 1.5); }
    const blink = (sim.time * 1.6) % 1 < 0.5;
    // 可直接用的缓存图层：每块按各自的烘焙参数算重投影矩阵（T = M₁·M₀⁻¹，再加平移）
    const usable: { l: ChunkLayer; t: [number, number, number, number]; tx: number; ty: number }[] = [];
    if (!a.viewChanging) {
      for (const ch of chunks) {
        const l = this.layers.get(this.layerKey(ch, cam, war));
        if (!this.layerUsable(l, cam)) continue;
        const t = reproj(l.yaw, l.k, cam.yaw, cam.k);
        usable.push({ l, t, tx: cam.offsetX - (t[0] * l.offX + t[1] * l.offY), ty: cam.offsetY - (t[2] * l.offX + t[3] * l.offY) });
      }
    }
    // 软件渲染下逐精灵回退很重：每帧最多画 900 个静态物，其余留待烘焙完成
    let fallbackLeft = this.rotateFast ? Infinity : 900;
    for (let band = bMin; band <= bMax; band++) {
      for (const u of usable) {
        const cv = u.l.bands.get(band);
        if (!cv) continue;
        const off = u.l.offsets.get(band)!;
        ctx.setTransform(u.t[0], u.t[1], u.t[2], u.t[3], u.tx, u.ty);
        ctx.drawImage(cv, u.l.ax + off.ox, u.l.ay + off.oy);
        drawCalls++;
      }
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      // 回退：逐个绘制尚未烘焙的区块静态物；手势期间只画已缓存角度的精灵，避免旋转时建筑消失
      for (const ch of pendingStatics) {
        if (fallbackLeft <= 0) break;
        const cs = chunkStatics(world, ch.i, ch.j, war);
        for (const d of cs.descs) {
          let depth: number;
          if (d.kind === 'building' && d.corners) { depth = Infinity; for (let q = 0; q < 4; q++) depth = Math.min(depth, cam.depth(d.dx + d.corners[2 * q], d.dy + d.corners[2 * q + 1])); }
          else depth = cam.depth(d.dx, d.dy);
          if (Math.floor(depth / BAND) !== band) continue;
          const sp = spriteForFallback(d, view, war, genUntil);
          if (!sp) continue;
          const [sx, sy] = cam.toScreen(d.x, d.y, 0);
          this.drawSprite(ctx, sp, sx, sy, d.kind === 'building' && egoPose ? cam.depth(egoPose.x, egoPose.y) : NaN, d.x + d.y, ex, ey);
          drawCalls++; fallbackLeft--;
        }
      }
      while (dynIdx < dyn.length && dyn[dynIdx].band === band) {
        const d = dyn[dynIdx++];
        if (d.kind === 0 && d.pose) { this.drawVehicle(ctx, cam, d.pose, sim, blink, war); drawCalls++; }
        else if (d.kind === 1 && d.jId !== undefined) {
          const j = world.junction(d.jId);
          if (j && d.entry !== undefined && j.entries[d.entry]) {
            const st = world.signalState(j, j.entries[d.entry], sim.time);
            const pole = signalPoleSprite(cam.S);
            const head = signalHeadSprite(st, cam.S);
            const [sx, sy] = cam.toScreen(d.x, d.y, 0);
            ctx.drawImage(pixToCanvas(head.pix), Math.round(sx) - pole.ax + 2, Math.round(sy) - pole.ay + 1);
            drawCalls++;
          }
        }
      }
    }
    // 剩余动态（超出带范围）
    while (dynIdx < dyn.length) { const d = dyn[dynIdx++]; if (d.kind === 0 && d.pose) { this.drawVehicle(ctx, cam, d.pose, sim, blink, war); drawCalls++; } }
    const bandMs = this.mark(); if (bandMs > this.stats.max.band) this.stats.max.band = bandMs;
    this.stats.texMs = texMs; this.stats.bandMs = bandMs;
    // ---- 目标光柱、弹着预警（地面层之上的标记）
    if (a.goal) fx.drawBeacon(ctx, cam, a.goal.x, a.goal.y, sim.time, war ? '#ffd64f' : '#5ae6ff', war ? [255, 214, 79] : [90, 230, 255]);
    for (const sh of a.shells) fx.drawShellMarker(ctx, cam, sh.x, sh.y, sh.frac);
    // ---- 叠加层
    if (flags.lidar) {
      for (let i = 0; i < RAYS; i++) {
        const dd = sim.lidar[2 * i]; const veh = sim.lidar[2 * i + 1] > 0.5;
        const ang = ego.heading + (i / RAYS) * Math.PI * 2;
        const [x1, y1] = cam.toScreen(ego.x + Math.cos(ang) * dd, ego.y + Math.sin(ang) * dd, 0.8);
        const [x0, y0] = cam.toScreen(ego.x, ego.y, 0.8);
        ctx.strokeStyle = veh ? 'rgba(255,96,80,0.5)' : 'rgba(230,230,220,0.25)';
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(Math.round(x0) + 0.5, Math.round(y0) + 0.5); ctx.lineTo(Math.round(x1) + 0.5, Math.round(y1) + 0.5); ctx.stroke();
        if (veh) { ctx.fillStyle = '#ff6a50'; ctx.fillRect(Math.round(x1) - 1, Math.round(y1) - 1, 2, 2); }
      }
      drawCalls += RAYS;
    }
    if (flags.npcPaths) {
      ctx.strokeStyle = 'rgba(170,140,255,0.45)';
      ctx.lineWidth = 1;
      for (let i = 1; i < sim.npcPaths.length; i++) {
        const p = sim.npcPaths[i];
        ctx.beginPath();
        for (let q = 0; q < p.xs.length; q++) { const [x, y] = cam.toScreen(p.xs[q], p.ys[q], 0.2); if (q === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }
        ctx.stroke();
      }
    }
    if (flags.path) {
      const p = sim.egoPath;
      ctx.strokeStyle = 'rgba(90,230,255,0.85)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let q = 0; q < p.xs.length; q++) { const [x, y] = cam.toScreen(p.xs[q], p.ys[q], 0.3); if (q === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }
      ctx.stroke();
    }
    if (flags.markers) {
      const seen = new Set<number>();
      for (const ch of chunks) {
        const tex = this.textures.get(`${wrap(ch.i)},${wrap(ch.j)},${cam.S >= 4 ? 6 : cam.S >= 3 ? 4 : 3},${war ? 1 : 0}`);
        if (!tex) continue;
        for (const id of tex.junctionIds) {
          if (seen.has(id)) continue;
          seen.add(id);
          const j = world.junction(id);
          if (!j) continue;
          const [x, y] = cam.toScreen(j.x + (ch.i - wrap(ch.i)) * CHUNK, j.y + (ch.j - wrap(ch.j)) * CHUNK, 0.1);
          const st = j.signalized ? world.signalState(j, j.entries[0], sim.time) : -1;
          ctx.fillStyle = st < 0 ? 'rgba(255,255,255,0.7)' : st === 0 ? '#5ce08a' : st === 1 ? '#f4d040' : '#f04a44';
          ctx.fillRect(Math.round(x) - 2, Math.round(y) - 1, 5, 3);
          ctx.fillRect(Math.round(x) - 1, Math.round(y) - 2, 3, 5);
        }
      }
    }
    // ---- 主车感知叠加：探测到的车辆画框 + 距离
    if (flags.perception) {
      const per = sim.egoPerception;
      if (per) {
        ctx.strokeStyle = 'rgba(255,214,79,0.9)'; ctx.fillStyle = '#ffd64f'; ctx.lineWidth = 1;
        ctx.font = `${Math.max(8, Math.round(cam.S * 2))}px monospace`;
        for (const d of per.objects) {
          const o = d.vehicle; const [px, py] = cam.toScreen(o.x, o.y, o.spec.h + 0.4);
          const r = Math.max(3, o.spec.len * cam.S / 2);
          ctx.strokeRect(Math.round(px - r), Math.round(py - r * 0.6), Math.round(r * 2), Math.round(r * 1.2));
          ctx.fillText(`${Math.round(d.dist)}m${d.blinker ? (d.blinker === 1 ? '◀' : '▶') : ''}`, Math.round(px + r + 2), Math.round(py));
        }
      }
    }
    // ---- ADS 风格全栈叠加（策略 + 全栈模式）：GOD 占用栅格、道路结构预测、红绿灯识别、PDP 轨迹
    if (flags.god && sim.cfg.stack && sim.cfg.egoMode === 'policy' && sim.stackBuf.godOut[0] !== 0) {
      const g = sim.stackBuf.godOut;
      const fx = Math.cos(ego.heading); const fy = Math.sin(ego.heading);
      const C = GOD_CFG.cell; const cols = GOD_CFG.gridCols;
      // 占用栅格：静态物（橙）/ 车辆（黄），概率 > 0.5 的格子
      for (let r = 0; r < GOD_CFG.gridRows; r++) {
        for (let c = 0; c < cols; c++) {
          const ps = g[GOD_OFF.occStatic + r * cols + c]; const pv = g[GOD_OFF.occVehicle + r * cols + c];
          if (ps < 0.5 && pv < 0.5) continue;
          const s0 = r * C; const s1 = s0 + C; const l0 = (c - cols / 2) * C; const l1 = l0 + C;
          ctx.fillStyle = pv >= 0.5 ? 'rgba(255,214,79,0.55)' : 'rgba(255,120,60,0.32)';
          ctx.beginPath();
          for (const [ss, ll] of [[s0, l0], [s1, l0], [s1, l1], [s0, l1]] as const) { const [px, py] = cam.toScreen(ego.x + fx * ss - fy * ll, ego.y + fy * ss + fx * ll, 0.1); if (ss === s0 && ll === l0) ctx.moveTo(px, py); else ctx.lineTo(px, py); }
          ctx.closePath(); ctx.fill();
        }
        drawCalls++;
      }
      // 道路结构：GOD 预测的前方通道（品红虚线）
      ctx.strokeStyle = 'rgba(255,90,255,0.9)'; ctx.lineWidth = Math.max(1, Math.round(cam.S / 3)); ctx.setLineDash([Math.round(cam.S), Math.round(cam.S)]);
      ctx.beginPath();
      for (let i = 0; i < GOD_CFG.laneN; i++) { const ss = (i + 1) * GOD_CFG.laneStep; const ll = g[GOD_OFF.road + i] * GOD_CFG.laneScale; const [px, py] = cam.toScreen(ego.x + fx * ss - fy * ll, ego.y + fy * ss + fx * ll, 0.15); if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); }
      ctx.stroke(); ctx.setLineDash([]);
      // PDP 轨迹：站点连线（青）+ 站点方块
      if (sim.pdpTraj.length > 0) {
        ctx.strokeStyle = '#5ae6ff'; ctx.lineWidth = Math.max(1, Math.round(cam.S / 2.5));
        ctx.beginPath();
        sim.pdpTraj.forEach((p, i) => { const [px, py] = cam.toScreen(p.x, p.y, 0.2); if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); });
        ctx.stroke();
        ctx.fillStyle = '#5ae6ff';
        for (const p of sim.pdpTraj) { const [px, py] = cam.toScreen(p.x, p.y, 0.2); ctx.fillRect(Math.round(px) - 1, Math.round(py) - 1, 3, 3); }
      }
      // 红绿灯识别与停车线距离：在感知到的停车线附近标注
      const li = g[GOD_OFF.light]; const lg = g[GOD_OFF.light + 1]; const ly = g[GOD_OFF.light + 2]; const lr = g[GOD_OFF.light + 3];
      const best = Math.max(li, lg, ly, lr);
      if (best > 0.5 && li < best) {
        const d = g[GOD_OFF.stopLine] * 48;
        const col = lg === best ? '#5ce08a' : ly === best ? '#f4d040' : '#ff5a44';
        const [px, py] = cam.toScreen(ego.x + fx * d, ego.y + fy * d, 1.2);
        ctx.fillStyle = col; ctx.font = `${Math.max(8, Math.round(cam.S * 1.8))}px monospace`;
        ctx.fillText(`${lg === best ? '绿' : ly === best ? '黄' : '红'} ${d.toFixed(0)}m`, Math.round(px) + 4, Math.round(py));
      }
      drawCalls += 4;
      void PDP_STATIONS;
    }
    // ---- 烟雾 / 火焰 / 爆炸
    fx.drawAir(ctx, cam, sim.time);
    // ---- 主车标记
    if (egoPose) {
      const [x, y] = cam.toScreen(egoPose.x, egoPose.y, 2.6);
      const bob = Math.round(Math.sin(sim.time * 5) * 2);
      const gx = Math.round(x); const gy = Math.round(y);
      const u = Math.max(1, Math.round(cam.S / 3));
      ctx.fillStyle = '#161824';
      ctx.fillRect(gx - 4 * u, gy - 7 * u + bob, 9 * u, 2 * u); ctx.fillRect(gx - 3 * u, gy - 5 * u + bob, 7 * u, 2 * u); ctx.fillRect(gx - 2 * u, gy - 3 * u + bob, 5 * u, 2 * u); ctx.fillRect(gx - u, gy - u + bob, 3 * u, 2 * u);
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(gx - 3 * u, gy - 6 * u + bob, 7 * u, u); ctx.fillRect(gx - 2 * u, gy - 5 * u + bob, 5 * u, u); ctx.fillRect(gx - u, gy - 4 * u + bob, 3 * u, u); ctx.fillRect(gx, gy - 3 * u + bob, u, u);
      const [rx, ry] = cam.toScreen(egoPose.x, egoPose.y, 0);
      ctx.strokeStyle = 'rgba(255,255,255,0.75)';
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.ellipse(rx, ry, 7 * u, 3.5 * u, 0, 0, Math.PI * 2); ctx.stroke();
    }
    // ---- 事件闪烁
    for (let i = this.flashes.length - 1; i >= 0; i--) {
      const f = this.flashes[i];
      const age = sim.time - f.t;
      if (age < 0 || age > 1.2) { this.flashes.splice(i, 1); continue; }
      const [x, y] = cam.toScreen(f.x, f.y, 0.5);
      const r = 4 + age * 14;
      ctx.strokeStyle = f.color;
      ctx.globalAlpha = 1 - age / 1.2;
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.ellipse(x, y, r, r * cam.k, 0, 0, Math.PI * 2); ctx.stroke();
      ctx.globalAlpha = 1;
    }
    if (a.damageFlash > 0.01) {
      ctx.fillStyle = `rgba(255,40,30,${Math.min(0.45, a.damageFlash * 0.45)})`;
      ctx.fillRect(0, 0, cam.w, cam.h);
    }
    const otherMs = this.mark(); if (otherMs > this.stats.max.other) this.stats.max.other = otherMs;
    this.stats.otherMs = otherMs;
    this.stats.drawCalls = drawCalls;
  }

  private drawSprite(ctx: CanvasRenderingContext2D, sp: Sprite, sx: number, sy: number, egoDepth: number, depth: number, ex: number, ey: number): void {
    const dx = Math.round(sx) - sp.ax; const dy = Math.round(sy) - sp.ay;
    let alpha = 1;
    if (!Number.isNaN(egoDepth) && depth > egoDepth + 0.5 && ex >= dx - 2 && ex <= dx + sp.pix.w + 2 && ey >= dy - 2 && ey <= dy + sp.pix.h + 2) alpha = 0.42;
    if (alpha < 1) ctx.globalAlpha = alpha;
    ctx.drawImage(pixToCanvas(sp.pix), dx, dy);
    if (alpha < 1) ctx.globalAlpha = 1;
  }

  private drawVehicle(ctx: CanvasRenderingContext2D, cam: Camera, pose: VehiclePose, sim: Sim, blink: boolean, war: boolean): void {
    const v = pose.vehicle;
    const sp = vehicleSprite(v.spec, v.colorIdx, pose.heading, { S: cam.S, yaw: cam.yaw, k: cam.k }, war);
    ctx.drawImage(pixToCanvas(sp.pix), Math.round(cam.toScreen(pose.x, pose.y, 0)[0]) - sp.ax, Math.round(cam.toScreen(pose.x, pose.y, 0)[1]) - sp.ay);
    // 车灯
    const f = [Math.cos(pose.heading), Math.sin(pose.heading)]; const r = [-f[1], f[0]];
    const hl = v.spec.len / 2; const hw = v.spec.wid / 2 - 0.25;
    const braking = v.accel < -0.8;
    const st = sim.states[sim.vehicles.indexOf(v)];
    const blinker = st ? st.blinker : 0;
    const put = (aa: number, bb: number, color: string): void => {
      const [x, y] = cam.toScreen(pose.x + f[0] * aa + r[0] * bb, pose.y + f[1] * aa + r[1] * bb, 0.75);
      ctx.fillStyle = color;
      ctx.fillRect(Math.round(x), Math.round(y), 1, 1);
    };
    if (cam.S >= 3) {
      put(hl, hw, '#fff2c0'); put(hl, -hw, '#fff2c0');
      put(-hl, hw, braking ? '#ff3a30' : '#b0302a'); put(-hl, -hw, braking ? '#ff3a30' : '#b0302a');
      if (blinker !== 0 && blink) { put(hl * 0.2, blinker === 1 ? -hw : hw, '#ffb040'); put(-hl * 0.6, blinker === 1 ? -hw : hw, '#ffb040'); }
    }
  }
}

export { heightScale };
