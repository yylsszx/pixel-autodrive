// 战争之城的动态特效：烟雾 / 火焰粒子、爆炸闪光、地面焦痕、检查站光柱、弹着预警标记。
import type { Camera } from './projection.ts';
import { Rng } from '../engine/rng.ts';
import type { World, Chunk } from '../engine/world.ts';
import { smokeSourcesOf } from './war.ts';

interface Particle { x: number; y: number; z: number; vx: number; vy: number; vz: number; age: number; life: number; size: number; kind: 0 | 1 | 2; }
interface Explosion { x: number; y: number; t: number; big: boolean; }
interface Decal { x: number; y: number; r: number; }

export class Fx {
  private particles: Particle[] = [];
  explosions: Explosion[] = [];
  decals: Decal[] = [];
  private rng = new Rng(777);
  /** 每个区块的烟点缓存 */
  private sources = new Map<string, { x: number; y: number; z: number; size: number; fire: boolean }[]>();
  maxParticles = 420;

  addExplosion(x: number, y: number, t: number, big = true): void {
    this.explosions.push({ x, y, t, big });
    if (this.decals.length > 40) this.decals.shift();
    this.decals.push({ x: x + (this.rng.next() - 0.5) * 2, y: y + (this.rng.next() - 0.5) * 2, r: big ? 4.5 : 3 });
    const n = big ? 26 : 12;
    for (let i = 0; i < n; i++) {
      const a = this.rng.next() * Math.PI * 2; const sp = 2 + this.rng.next() * 9;
      this.push({ x, y, z: 0.3, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp, vz: 4 + this.rng.next() * 10, age: 0, life: 0.5 + this.rng.next() * 0.9, size: 0.3 + this.rng.next() * 0.4, kind: 2 });
    }
    for (let i = 0; i < (big ? 18 : 6); i++) {
      const a = this.rng.next() * Math.PI * 2; const sp = this.rng.next() * 1.5;
      this.push({ x, y, z: 0.5, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp, vz: 2 + this.rng.next() * 3, age: 0, life: 2.5 + this.rng.next() * 3, size: 1.2 + this.rng.next() * 1.2, kind: 0 });
    }
  }

  private push(p: Particle): void {
    if (this.particles.length >= this.maxParticles) this.particles.shift();
    this.particles.push(p);
  }

  /** 每帧更新：dt 秒；为视野内的烟点生成粒子 */
  update(dt: number, cam: Camera, world: World, chunks: { i: number; j: number }[], war: boolean, wind = 0.6): void {
    for (let i = this.particles.length - 1; i >= 0; i--) {
      const p = this.particles[i];
      p.age += dt;
      if (p.age >= p.life) { this.particles.splice(i, 1); continue; }
      p.x += (p.vx + wind * (p.kind === 0 ? 1 : 0.2)) * dt; p.y += (p.vy + wind * 0.5 * (p.kind === 0 ? 1 : 0.2)) * dt; p.z += p.vz * dt;
      if (p.kind === 0) { p.vz *= 0.995; p.size += dt * 0.8; }
      else if (p.kind === 2) p.vz -= 20 * dt;
      if (p.kind === 2 && p.z < 0) { p.z = 0; p.vz = 0; p.vx *= 0.5; p.vy *= 0.5; }
    }
    this.explosions = this.explosions.filter((e) => e.t < 1.6);
    if (!war) return;
    // 烟点：每个可见区块按时间片轮换生成
    const rate = Math.min(1, dt * 10);
    for (const c of chunks) {
      const key = `${c.i},${c.j}`;
      let src = this.sources.get(key);
      if (!src) {
        const ch = world.chunkAt(((c.i % 32) + 32) % 32, ((c.j % 32) + 32) % 32);
        src = smokeSourcesOf(world, ch).map((s) => ({ ...s, x: s.x + (c.i - ((c.i % 32) + 32) % 32) * 64, y: s.y + (c.j - ((c.j % 32) + 32) % 32) * 64 }));
        this.sources.set(key, src);
      }
      for (const s of src) {
        if (this.rng.next() > rate * (s.fire ? 1.1 : 0.45)) continue;
        if (s.fire) {
          this.push({ x: s.x + (this.rng.next() - 0.5) * s.size, y: s.y + (this.rng.next() - 0.5) * s.size, z: s.z, vx: 0, vy: 0, vz: 0.8 + this.rng.next(), age: 0, life: 0.5 + this.rng.next() * 0.6, size: s.size * (0.5 + this.rng.next() * 0.4), kind: 1 });
          if (this.rng.next() < 0.35) this.push({ x: s.x, y: s.y, z: s.z + 0.5, vx: 0, vy: 0, vz: 1.6 + this.rng.next(), age: 0, life: 3 + this.rng.next() * 2, size: s.size * 0.8, kind: 0 });
        } else {
          this.push({ x: s.x + (this.rng.next() - 0.5) * s.size, y: s.y + (this.rng.next() - 0.5) * s.size, z: s.z, vx: 0, vy: 0, vz: 1.4 + this.rng.next() * 1.2, age: 0, life: 4 + this.rng.next() * 3, size: s.size * 0.7, kind: 0 });
        }
      }
    }
  }

  /** 地面层：焦痕 */
  drawGround(ctx: CanvasRenderingContext2D, cam: Camera): void {
    ctx.fillStyle = 'rgba(24,22,22,0.55)';
    for (const d of this.decals) {
      const [x, y] = cam.toScreen(d.x, d.y, 0);
      const rx = d.r * cam.S * 1.2; const ry = rx * cam.k;
      ctx.beginPath(); ctx.ellipse(x, y, rx, ry, 0, 0, Math.PI * 2); ctx.fill();
    }
  }

  /** 空中层：烟雾 / 火焰 / 爆炸 */
  drawAir(ctx: CanvasRenderingContext2D, cam: Camera, time: number): void {
    for (const p of this.particles) {
      const t = p.age / p.life;
      const [x, y] = cam.toScreen(p.x, p.y, p.z);
      const r = p.size * cam.S * 0.9;
      if (r < 0.6) continue;
      if (p.kind === 0) {
        const a = (1 - t) * 0.42;
        const g = 40 + Math.floor(t * 50);
        ctx.fillStyle = `rgba(${g},${g},${g + 4},${a})`;
        ctx.beginPath(); ctx.ellipse(x, y, r, r * Math.max(0.6, cam.k), 0, 0, Math.PI * 2); ctx.fill();
      } else if (p.kind === 1) {
        const flick = 0.7 + 0.3 * Math.sin(time * 23 + p.x * 3.1);
        ctx.fillStyle = `rgba(255,${120 + Math.floor(90 * (1 - t))},40,${(1 - t) * 0.9 * flick})`;
        ctx.beginPath(); ctx.ellipse(x, y - r * 0.4, r * 0.8, r * 1.1 * flick, 0, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = `rgba(255,230,140,${(1 - t) * 0.8})`;
        ctx.beginPath(); ctx.ellipse(x, y - r * 0.2, r * 0.35, r * 0.5, 0, 0, Math.PI * 2); ctx.fill();
      } else {
        ctx.fillStyle = `rgba(255,${180 + Math.floor(60 * (1 - t))},90,${1 - t})`;
        ctx.fillRect(Math.round(x), Math.round(y), 2, 2);
      }
    }
    for (const e of this.explosions) {
      const t = e.t;
      const [x, y] = cam.toScreen(e.x, e.y, 0.8);
      const R = (e.big ? 7 : 4) * cam.S;
      if (t < 0.18) {
        ctx.fillStyle = `rgba(255,250,230,${0.9 * (1 - t / 0.18)})`;
        ctx.beginPath(); ctx.ellipse(x, y - R * 0.3, R * 0.8, R * 0.7, 0, 0, Math.PI * 2); ctx.fill();
      }
      const rr = R * Math.min(1, t / 0.5);
      ctx.strokeStyle = `rgba(255,170,60,${Math.max(0, 1 - t / 0.7)})`;
      ctx.lineWidth = Math.max(1, Math.round(cam.S * 0.6));
      ctx.beginPath(); ctx.ellipse(x, y, rr, rr * cam.k, 0, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = `rgba(255,120,50,${Math.max(0, 0.55 * (1 - t / 0.45))})`;
      ctx.beginPath(); ctx.ellipse(x, y - R * 0.15, rr * 0.7, rr * 0.6, 0, 0, Math.PI * 2); ctx.fill();
    }
  }

  /** 检查站光柱 + 脉冲环 */
  drawBeacon(ctx: CanvasRenderingContext2D, cam: Camera, x: number, y: number, time: number, color: string, rgb: [number, number, number]): void {
    const [sx, sy] = cam.toScreen(x, y, 0);
    const pulse = (time * 0.8) % 1;
    const H = 14 * cam.S * cam.hz;
    const g = ctx.createLinearGradient(sx, sy - H, sx, sy);
    g.addColorStop(0, `rgba(${rgb[0]},${rgb[1]},${rgb[2]},0)`);
    g.addColorStop(1, `rgba(${rgb[0]},${rgb[1]},${rgb[2]},0.55)`);
    ctx.fillStyle = g;
    const w = Math.max(2, Math.round(1.6 * cam.S));
    ctx.fillRect(Math.round(sx - w / 2), Math.round(sy - H), w, Math.round(H));
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(1, Math.round(cam.S * 0.4));
    const r = (6 + pulse * 6) * cam.S;
    ctx.globalAlpha = 1 - pulse;
    ctx.beginPath(); ctx.ellipse(sx, sy, r, r * cam.k, 0, 0, Math.PI * 2); ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.beginPath(); ctx.ellipse(sx, sy, 5 * cam.S, 5 * cam.S * cam.k, 0, 0, Math.PI * 2); ctx.stroke();
    // 顶部菱形
    const ty = sy - H - Math.sin(time * 3) * cam.S * 0.6;
    const d = Math.max(2, Math.round(cam.S * 0.9));
    ctx.fillStyle = color;
    ctx.beginPath(); ctx.moveTo(sx, ty - d); ctx.lineTo(sx + d, ty); ctx.lineTo(sx, ty + d); ctx.lineTo(sx - d, ty); ctx.closePath(); ctx.fill();
  }

  /** 弹着预警：红色目标环 + 倒计时楔形 */
  drawShellMarker(ctx: CanvasRenderingContext2D, cam: Camera, x: number, y: number, frac: number): void {
    const [sx, sy] = cam.toScreen(x, y, 0);
    const r = 6 * cam.S;
    const f = Math.max(0, Math.min(1, Number.isFinite(frac) ? frac : 0));
    const blink = Math.sin(f * 40) > 0 ? 1 : 0.55;
    ctx.strokeStyle = `rgba(255,72,56,${blink})`;
    ctx.lineWidth = Math.max(1, Math.round(cam.S * 0.5));
    ctx.beginPath(); ctx.ellipse(sx, sy, r, r * cam.k, 0, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.ellipse(sx, sy, r * 0.55, r * 0.55 * cam.k, 0, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = `rgba(255,72,56,${0.25 * blink})`;
    ctx.beginPath(); ctx.ellipse(sx, sy, Math.max(0, r * f), Math.max(0, r * f * cam.k), 0, 0, Math.PI * 2); ctx.fill();
    // 十字
    ctx.fillRect(Math.round(sx) - 1, Math.round(sy) - Math.round(r * cam.k) - 3, 2, 3);
    ctx.fillRect(Math.round(sx) - 1, Math.round(sy) + Math.round(r * cam.k), 2, 3);
  }
}

export type { Chunk };
