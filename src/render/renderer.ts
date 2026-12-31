// 浏览器渲染器：逻辑低分辨率画布 + 整数倍放大（CSS image-rendering: pixelated）保持像素锐利。
// 地面瓦片与精灵按需生成并缓存为 canvas；每帧只做贴图与少量叠加绘制。
import { World, CHUNK, CHUNKS_PER_SIDE } from '../engine/world.ts';
import type { Sim } from '../engine/sim.ts';
import { Camera, PAL } from './projection.ts';
import { renderGroundTile } from './ground.ts';
import { collectScene, visibleChunks, type VehiclePose } from './scene.ts';
import type { Sprite } from './sprites.ts';
import { RAYS } from '../engine/sensors.ts';

export interface OverlayFlags {
  lidar: boolean;
  path: boolean;
  npcPaths: boolean;
  markers: boolean;
}

interface TileEntry { canvas: HTMLCanvasElement; originSx: number; originSy: number; junctionIds: number[]; last: number; }

const wrap = (v: number): number => ((v % CHUNKS_PER_SIDE) + CHUNKS_PER_SIDE) % CHUNKS_PER_SIDE;

export class Renderer {
  private ctx: CanvasRenderingContext2D;
  private tiles = new Map<string, TileEntry>();
  private spriteCanvases = new WeakMap<Sprite, HTMLCanvasElement>();
  private frame = 0;
  /** 事件闪烁：{t, x, y, color} */
  flashes: { t: number; x: number; y: number; color: string }[] = [];
  lastTileCount = 0;

  private canvas: HTMLCanvasElement;
  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d', { alpha: false });
    if (!ctx) throw new Error('canvas 2d 不可用');
    this.ctx = ctx;
  }

  /** 调整逻辑分辨率：目标约 960 逻辑像素宽，放大倍数取整数 */
  resize(cssW: number, cssH: number, dpr: number): number {
    const M = Math.max(1, Math.round((cssW * dpr) / 640));
    const w = Math.max(320, Math.floor((cssW * dpr) / M));
    const h = Math.max(240, Math.floor((cssH * dpr) / M));
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
    return M;
  }

  private tile(world: World, i: number, j: number, S: number): TileEntry {
    const key = `${i},${j},${S}`;
    let e = this.tiles.get(key);
    if (!e) {
      const t = renderGroundTile(world, i, j, S);
      const c = document.createElement('canvas');
      c.width = t.pix.w; c.height = t.pix.h;
      const g = c.getContext('2d')!;
      g.putImageData(new ImageData(new Uint8ClampedArray(t.pix.data.buffer as ArrayBuffer, t.pix.data.byteOffset, t.pix.data.byteLength), t.pix.w, t.pix.h), 0, 0);
      e = { canvas: c, originSx: t.originSx, originSy: t.originSy, junctionIds: t.junctionIds, last: 0 };
      this.tiles.set(key, e);
      // 简单 LRU：超过 200 块时删掉最久未用的
      if (this.tiles.size > 200) {
        const entries = [...this.tiles.entries()].sort((a, b) => a[1].last - b[1].last);
        for (let k = 0; k < 60; k++) this.tiles.delete(entries[k][0]);
      }
    }
    e.last = this.frame;
    return e;
  }

  private spriteCanvas(sp: Sprite): HTMLCanvasElement {
    let c = this.spriteCanvases.get(sp);
    if (!c) {
      c = document.createElement('canvas');
      c.width = sp.pix.w; c.height = sp.pix.h;
      const g = c.getContext('2d')!;
      g.putImageData(new ImageData(new Uint8ClampedArray(sp.pix.data.buffer as ArrayBuffer, sp.pix.data.byteOffset, sp.pix.data.byteLength), sp.pix.w, sp.pix.h), 0, 0);
      this.spriteCanvases.set(sp, c);
    }
    return c;
  }

  /** 清空瓦片缓存（缩放档位变化时） */
  invalidateTiles(): void {
    this.tiles.clear();
  }

  /** 预热可见区块的瓦片（分帧调用，返回是否完成） */
  prewarm(world: World, cam: Camera, budgetMs: number): boolean {
    const chunks = visibleChunks(cam);
    const t0 = performance.now();
    for (const c of chunks) {
      const key = `${wrap(c.i)},${wrap(c.j)},${cam.S}`;
      if (!this.tiles.has(key)) {
        this.tile(world, wrap(c.i), wrap(c.j), cam.S);
        if (performance.now() - t0 > budgetMs) return false;
      }
    }
    return true;
  }

  draw(sim: Sim, cam: Camera, poses: VehiclePose[], alpha: number, flags: OverlayFlags): void {
    this.frame++;
    const ctx = this.ctx;
    const world = sim.world;
    const ego = sim.ego;
    ctx.imageSmoothingEnabled = false;
    const [bg] = [PAL.grass];
    ctx.fillStyle = `rgb(${bg[0]},${bg[1]},${bg[2]})`;
    ctx.fillRect(0, 0, cam.w, cam.h);
    // 地面
    const chunks = visibleChunks(cam);
    this.lastTileCount = chunks.length;
    const tileOf = (i: number, j: number): TileEntry => this.tile(world, wrap(i), wrap(j), cam.S);
    for (const c of chunks) {
      const e = tileOf(c.i, c.j);
      const x = Math.round(e.originSx + (c.i - wrap(c.i)) * CHUNK * cam.S + cam.offsetX);
      const y = Math.round(e.originSy + (c.j - wrap(c.j)) * CHUNK * cam.S * 0.5 + cam.offsetY);
      ctx.drawImage(e.canvas, x, y);
    }
    // 实体
    const scene = collectScene(world, cam, poses, (i, j) => tileOf(i, j).junctionIds, sim.time);
    ctx.fillStyle = 'rgba(20,24,40,0.42)';
    for (const sh of scene.shadows) {
      ctx.beginPath();
      if (sh.ellipse) ctx.ellipse(sh.ellipse.x, sh.ellipse.y, sh.ellipse.rx, sh.ellipse.ry, 0, 0, Math.PI * 2);
      else if (sh.pts) { ctx.moveTo(sh.pts[0], sh.pts[1]); for (let k = 2; k < sh.pts.length; k += 2) ctx.lineTo(sh.pts[k], sh.pts[k + 1]); }
      else continue;
      ctx.fill();
    }
    const blink = (sim.time * 1.6) % 1 < 0.5;
    // 主车屏幕位置：遮挡主车（深度在主车之前、精灵框覆盖主车）的建筑做半透明透视
    const egoPose = poses.find((p) => p.vehicle === ego);
    let ex = 0; let ey = 0;
    if (egoPose) { [ex, ey] = cam.toScreen(egoPose.x, egoPose.y, 1.5); }
    const egoDepth = egoPose ? egoPose.x + egoPose.y : 0;
    for (const it of scene.items) {
      const sp = it.sprite;
      const dx = Math.round(it.x) - sp.ax; const dy = Math.round(it.y) - sp.ay;
      let alpha = 1;
      if (it.kind === 'building' && egoPose && it.depth > egoDepth + 0.5 && ex >= dx - 2 && ex <= dx + sp.pix.w + 2 && ey >= dy - 2 && ey <= dy + sp.pix.h + 2) alpha = 0.42;
      if (alpha < 1) ctx.globalAlpha = alpha;
      ctx.drawImage(this.spriteCanvas(sp), dx, dy);
      if (alpha < 1) ctx.globalAlpha = 1;
      if (it.kind === 'vehicle' && it.vehicle) { const pose = poses.find((p) => p.vehicle === it.vehicle); if (pose) this.drawLights(ctx, cam, pose, sim, blink); }
    }
    // 叠加层
    if (flags.lidar) {
      for (let i = 0; i < RAYS; i++) {
        const d = sim.lidar[2 * i]; const veh = sim.lidar[2 * i + 1] > 0.5;
        const ang = ego.heading + (i / RAYS) * Math.PI * 2;
        const [x1, y1] = cam.toScreen(ego.x + Math.cos(ang) * d, ego.y + Math.sin(ang) * d, 0.8);
        const [x0, y0] = cam.toScreen(ego.x, ego.y, 0.8);
        ctx.strokeStyle = veh ? 'rgba(255,96,80,0.55)' : 'rgba(230,230,220,0.28)';
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(Math.round(x0) + 0.5, Math.round(y0) + 0.5); ctx.lineTo(Math.round(x1) + 0.5, Math.round(y1) + 0.5); ctx.stroke();
        ctx.fillStyle = veh ? '#ff6a50' : '#e8e8dc';
        ctx.fillRect(Math.round(x1) - 1, Math.round(y1) - 1, 2, 2);
      }
    }
    if (flags.npcPaths) {
      ctx.strokeStyle = 'rgba(170,140,255,0.45)';
      ctx.lineWidth = 1;
      for (let i = 1; i < sim.npcPaths.length; i++) {
        const p = sim.npcPaths[i];
        ctx.beginPath();
        for (let k = 0; k < p.xs.length; k += 2) { const [x, y] = cam.toScreen(p.xs[k], p.ys[k], 0.2); if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }
        ctx.stroke();
      }
    }
    if (flags.path) {
      const p = sim.egoPath;
      ctx.strokeStyle = 'rgba(90,230,255,0.85)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let k = 0; k < p.xs.length; k++) { const [x, y] = cam.toScreen(p.xs[k], p.ys[k], 0.3); if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }
      ctx.stroke();
    }
    if (flags.markers) {
      const seen = new Set<number>();
      for (const c of chunks) {
        for (const id of tileOf(c.i, c.j).junctionIds) {
          if (seen.has(id)) continue;
          seen.add(id);
          const j = world.junction(id);
          if (!j) continue;
          const [x, y] = cam.toScreen(j.x + (c.i - wrap(c.i)) * CHUNK, j.y + (c.j - wrap(c.j)) * CHUNK, 0.1);
          const st = j.signalized ? world.signalState(j, j.entries[0], sim.time) : -1;
          ctx.fillStyle = st < 0 ? 'rgba(255,255,255,0.7)' : st === 0 ? '#5ce08a' : st === 1 ? '#f4d040' : '#f04a44';
          ctx.fillRect(Math.round(x) - 2, Math.round(y) - 1, 5, 3);
          ctx.fillRect(Math.round(x) - 1, Math.round(y) - 2, 3, 5);
        }
      }
    }
    // 主车指示箭头（在车顶上方轻微跳动）
    {
      const pose = poses.find((p) => p.vehicle === ego);
      if (pose) {
        const [x, y] = cam.toScreen(pose.x, pose.y, 2.6);
        const bob = Math.round(Math.sin(sim.time * 5) * 2);
        // 车顶上方的跳动箭头 + 车底高亮环
        const gx = Math.round(x); const gy = Math.round(y);
        ctx.fillStyle = '#161824';
        ctx.fillRect(gx - 4, gy - 7 + bob, 9, 2); ctx.fillRect(gx - 3, gy - 5 + bob, 7, 2); ctx.fillRect(gx - 2, gy - 3 + bob, 5, 2); ctx.fillRect(gx - 1, gy - 1 + bob, 3, 2);
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(gx - 3, gy - 6 + bob, 7, 1); ctx.fillRect(gx - 2, gy - 5 + bob, 5, 1); ctx.fillRect(gx - 1, gy - 4 + bob, 3, 1); ctx.fillRect(gx, gy - 3 + bob, 1, 1);
        const [rx, ry] = cam.toScreen(pose.x, pose.y, 0);
        ctx.strokeStyle = 'rgba(255,255,255,0.75)';
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.ellipse(rx, ry, 7, 3.5, 0, 0, Math.PI * 2); ctx.stroke();
      }
    }
    // 事件闪烁
    for (let i = this.flashes.length - 1; i >= 0; i--) {
      const f = this.flashes[i];
      const age = sim.time - f.t;
      if (age < 0 || age > 1.2) { this.flashes.splice(i, 1); continue; }
      const [x, y] = cam.toScreen(f.x, f.y, 0.5);
      const r = 4 + age * 14;
      ctx.strokeStyle = f.color;
      ctx.globalAlpha = 1 - age / 1.2;
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.ellipse(x, y, r, r * 0.5, 0, 0, Math.PI * 2); ctx.stroke();
      ctx.globalAlpha = 1;
    }
    void alpha;
  }

  /** 车灯：前灯（白黄）、尾灯（红，刹车时更亮）、转向灯（闪烁橙） */
  private drawLights(ctx: CanvasRenderingContext2D, cam: Camera, pose: VehiclePose, sim: Sim, blink: boolean): void {
    const v = pose.vehicle;
    const f = [Math.cos(pose.heading), Math.sin(pose.heading)]; const r = [-f[1], f[0]];
    const hl = v.spec.len / 2; const hw = v.spec.wid / 2 - 0.25;
    const braking = v.accel < -0.8;
    const st = sim.states[sim.vehicles.indexOf(v)];
    const blinker = st ? st.blinker : 0;
    const put = (a: number, b: number, color: string): void => {
      const [x, y] = cam.toScreen(pose.x + f[0] * a + r[0] * b, pose.y + f[1] * a + r[1] * b, 0.75);
      ctx.fillStyle = color;
      ctx.fillRect(Math.round(x), Math.round(y), 1, 1);
    };
    put(hl, hw, '#fff2c0'); put(hl, -hw, '#fff2c0');
    put(-hl, hw, braking ? '#ff3a30' : '#b0302a'); put(-hl, -hw, braking ? '#ff3a30' : '#b0302a');
    if (blinker !== 0 && blink) { put(hl * 0.2, blinker === 1 ? -hw : hw, '#ffb040'); put(-hl * 0.6, blinker === 1 ? -hw : hw, '#ffb040'); }
  }
}
