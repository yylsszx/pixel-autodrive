// 地面纹理：把 64×64 m 区块核心光栅化为**俯视**纹理（kpx 像素/米），含路面噪点、标线、人行道砖缝、水面波纹、
// 斑马线、停车线、建筑/树木投影，以及战争之城的弹坑与焦痕。纹理与视角无关，绘制时用仿射变换贴到屏幕上，
// 因此旋转/俯仰/缩放都由 Canvas 硬件完成，无需重新光栅化。
import { World, SURF, CHUNK, HALO, P, type Chunk } from '../engine/world.ts';
import { HALF_WIDTH, LANES_PER_DIR } from '../engine/citynn.ts';
import { Pix, rgb, hash2, type PixColor } from './raster.ts';
import { PAL } from './projection.ts';
import { cratersOf, isRuined } from './war.ts';

export interface GroundTexture {
  pix: Pix;
  kpx: number;
  /** 本区块内出现的路口 id 列表（去重） */
  junctionIds: number[];
}

const col = (c: ReadonlyArray<number>): PixColor => rgb(c[0], c[1], c[2]);

/** 阴影方向（世界坐标，按建筑高度缩放） */
const SHADOW = { x: 0.32, y: 0.46 };
export const SHADOW_ALPHA = 120;

export const TEX_MARGIN = 2;

export function renderGroundTexture(world: World, cx: number, cy: number, kpx: number, war: boolean): GroundTexture {
  const chunk = world.chunkAt(cx, cy);
  const m = TEX_MARGIN;
  const T = CHUNK * kpx + 2 * m; // 带 2 纹素出血边，避免相邻纹理接缝
  const pix = new Pix(T, T);
  const X0 = cx * CHUNK - m / kpx; const Y0 = cy * CHUNK - m / kpx;
  const data = pix.data;
  const surf = chunk.surf; const junc = chunk.junction;
  const hx = chunk.x0; const hy = chunk.y0;
  const C = {
    grass: col(PAL.grass), grassDark: col(PAL.grassDark), grassLight: col(PAL.grassLight),
    park: col(PAL.park), parkDark: col(PAL.parkDark), flowerA: rgb(236, 196, 200), flowerB: rgb(240, 226, 150), flowerC: rgb(232, 232, 224),
    road: col(PAL.road), roadDark: col(PAL.roadDark), roadLight: col(PAL.roadLight), junction: col(PAL.junction),
    sidewalk: col(PAL.sidewalk), sidewalkLine: col(PAL.sidewalkLine),
    water: col(PAL.water), waterLight: col(PAL.waterLight), waterDark: col(PAL.waterDark),
    sand: col(PAL.sand), sandDark: col(PAL.sandDark), yard: col(PAL.yard), yardLine: col(PAL.yardLine),
  };
  if (war) {
    // 战争之城：整体压暗、偏冷灰
    const dim = (c: PixColor, f: number): PixColor => rgb(((c & 255) * f) | 0, (((c >> 8) & 255) * f) | 0, (((c >> 16) & 255) * (f * 0.97)) | 0);
    for (const key of Object.keys(C) as (keyof typeof C)[]) C[key] = dim(C[key], key.startsWith('grass') || key.startsWith('park') ? 0.72 : 0.8);
  }
  for (let ty = 0; ty < T; ty++) {
    const y = Y0 + (ty + 0.5) / kpx;
    const iy = Math.floor(y);
    for (let tx = 0; tx < T; tx++) {
      const x = X0 + (tx + 0.5) / kpx;
      const ix = Math.floor(x);
      const li = ix - hx; const lj = iy - hy;
      let s: number;
      if (li >= 0 && lj >= 0 && li < P && lj < P) { const k = lj * P + li; s = surf[k]; if (junc[k] === -2) s = 100; }
      else { s = world.surfAt(x, y); if (world.junctionIdAt(x, y) >= 0) s = 100; }
      const n = hash2(ix, iy, 17);
      let c: PixColor;
      switch (s) {
        case SURF.GRASS: case SURF.TREE:
          c = n < 0.5 ? C.grass : n < 0.78 ? C.grassDark : C.grassLight; break;
        case SURF.PARK: {
          c = n < 0.6 ? C.park : C.parkDark;
          const f = hash2(ix, iy, 91);
          if (f < 0.035) c = f < 0.012 ? C.flowerA : f < 0.024 ? C.flowerB : C.flowerC;
          break;
        }
        case SURF.ROAD: case 100: {
          const base = s === 100 ? C.junction : C.road;
          c = n < 0.42 ? base : n < 0.84 ? C.roadDark : C.roadLight;
          break;
        }
        case SURF.SIDEWALK: case SURF.BUILDING:
          c = ((ix & 1) === 0 || (iy & 1) === 0) ? C.sidewalkLine : C.sidewalk; break;
        case SURF.WATER: {
          const wave = ((ix + iy) % 7 + 7) % 7;
          c = wave === 0 && n > 0.35 ? C.waterLight : n < 0.15 ? C.waterDark : C.water;
          if (li >= 1 && lj >= 1 && li < P - 1 && lj < P - 1) {
            const nb = surf[(lj - 1) * P + li] !== SURF.WATER || surf[(lj + 1) * P + li] !== SURF.WATER || surf[lj * P + li - 1] !== SURF.WATER || surf[lj * P + li + 1] !== SURF.WATER;
            if (nb) c = C.waterLight;
          }
          break;
        }
        case SURF.SAND: c = n < 0.7 ? C.sand : C.sandDark; break;
        case SURF.YARD: c = (ix % 4 === 0 || iy % 4 === 0) ? C.yardLine : C.yard; break;
        default: c = C.grass;
      }
      data[ty * T + tx] = c;
    }
  }
  const white = col(PAL.markWhite); const yellow = col(PAL.markYellow);
  // 世界坐标 → 纹素坐标；只落在核心区域内
  const plot = (x: number, y: number, c: PixColor, roadOnly: boolean, skipJunction: boolean, r = 0): void => {
    const sx = Math.round((x - X0) * kpx); const sy = Math.round((y - Y0) * kpx);
    if (sx < 0 || sy < 0 || sx >= T || sy >= T) return;
    const li = Math.floor(x) - hx; const lj = Math.floor(y) - hy;
    if (li < 0 || lj < 0 || li >= P || lj >= P) return;
    const k = lj * P + li;
    if (roadOnly && surf[k] !== SURF.ROAD) return;
    if (skipJunction && junc[k] === -2) return;
    if (r <= 0) { data[sy * T + sx] = c; return; }
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
      if (dx * dx + dy * dy > r * r + r) continue;
      const X = sx + dx; const Y = sy + dy;
      if (X < 0 || Y < 0 || X >= T || Y >= T) continue;
      data[Y * T + X] = c;
    }
  };
  const dot = (x: number, y: number, c: PixColor, roadOnly: boolean, skipJunction: boolean): void => plot(x, y, c, roadOnly, skipJunction, kpx >= 5 ? 1 : 0);
  // 标线：沿中心线采样（虚线相位按世界坐标投影计算，跨区块连续）
  const half = HALF_WIDTH;
  for (const line of chunk.lines) {
    const pts = line.pts; const n = pts.length / 2;
    for (let i = 0; i + 1 < n; i++) {
      const ax = pts[2 * i]; const ay = pts[2 * i + 1]; const bx = pts[2 * i + 2]; const by = pts[2 * i + 3];
      const l = Math.hypot(bx - ax, by - ay);
      if (l < 1e-6) continue;
      const dx = (bx - ax) / l; const dy = (by - ay) / l;
      const nx = -dy; const ny = dx;
      const c = line.cls[i] ?? 0;
      const lanes = LANES_PER_DIR[c];
      const period = c === 0 ? 7 : c === 1 ? 6 : 5; const dash = period * 0.45;
      const steps = Math.ceil(l / 0.15);
      for (let q = 0; q <= steps; q++) {
        const s = Math.min(l, q * 0.15);
        const x = ax + dx * s; const y = ay + dy * s;
        const phase = ((x * dx + y * dy) % period + period) % period;
        if (phase < dash) dot(x, y, c === 0 ? yellow : white, true, true);
        if (c >= 1) {
          if (lanes > 1) {
            const phaseL = ((x * dx + y * dy) % 4 + 4) % 4;
            if (phaseL < 2.2) { dot(x + nx * half[c] * 0.5, y + ny * half[c] * 0.5, white, true, true); dot(x - nx * half[c] * 0.5, y - ny * half[c] * 0.5, white, true, true); }
          }
          const e = half[c] - 0.35;
          dot(x + nx * e, y + ny * e, white, true, true);
          dot(x - nx * e, y - ny * e, white, true, true);
        }
      }
    }
  }
  // 路口：停车线（进口道右侧半幅、线前 3 m）与斑马线（信号路口，横跨整幅路）
  const junctionIds = collectJunctionIds(world, chunk);
  for (const id of junctionIds) {
    const j = world.junction(id);
    if (!j) continue;
    for (const e of j.entries) {
      const ix = -e.dx; const iy = -e.dy;
      const rx = e.dy; const ry = -e.dx;
      const hw = e.halfWidth - 0.3;
      for (let o = 0.3; o <= hw; o += 0.2) for (let t = -0.3; t <= 0.3; t += 0.2) dot(e.x - ix * 3 + rx * o + ix * t, e.y - iy * 3 + ry * o + iy * t, white, true, false);
      if (j.signalized) {
        for (let o = -hw; o <= hw; o += 0.2) {
          const stripe = ((Math.round(o * 10) % 10) + 10) % 10;
          if (stripe >= 5) continue;
          for (let d = 4.5; d <= 6.5; d += 0.25) dot(e.x - ix * d + rx * o, e.y - iy * d + ry * o, col(PAL.crosswalk), true, false);
        }
      }
    }
  }
  // 投影：本块与相邻块的建筑、本块的树
  const shadow = rgb(PAL.shadow[0], PAL.shadow[1], PAL.shadow[2], SHADOW_ALPHA);
  const shadowPoly = (pts: number[]): void => {
    // 凸多边形按行扫描（带 alpha 混合）
    let y0 = Infinity; let y1 = -Infinity;
    for (let i = 1; i < pts.length; i += 2) { if (pts[i] < y0) y0 = pts[i]; if (pts[i] > y1) y1 = pts[i]; }
    const ya = Math.max(0, Math.floor((y0 - Y0) * kpx)); const yb = Math.min(T - 1, Math.ceil((y1 - Y0) * kpx));
    const n = pts.length / 2;
    for (let ty = ya; ty <= yb; ty++) {
      const wy = Y0 + (ty + 0.5) / kpx;
      const xs: number[] = [];
      for (let i = 0; i < n; i++) {
        const j = (i + 1) % n;
        const ay = pts[2 * i + 1]; const by = pts[2 * j + 1];
        if ((ay <= wy && by > wy) || (by <= wy && ay > wy)) xs.push(pts[2 * i] + ((wy - ay) / (by - ay)) * (pts[2 * j] - pts[2 * i]));
      }
      xs.sort((a, b) => a - b);
      for (let q = 0; q + 1 < xs.length; q += 2) {
        const xa = Math.max(0, Math.round((xs[q] - X0) * kpx)); const xb = Math.min(T - 1, Math.round((xs[q + 1] - X0) * kpx) - 1);
        for (let tx = xa; tx <= xb; tx++) pix.blend(tx, ty, shadow);
      }
    }
  };
  const shadowCircle = (x: number, y: number, r: number): void => {
    const cx = (x - X0) * kpx; const cy = (y - Y0) * kpx; const rr = r * kpx;
    const ya = Math.max(0, Math.floor(cy - rr)); const yb = Math.min(T - 1, Math.ceil(cy + rr));
    for (let ty = ya; ty <= yb; ty++) {
      const dyy = (ty + 0.5 - cy) / rr; const halfW = rr * Math.sqrt(Math.max(0, 1 - dyy * dyy));
      if (halfW <= 0) continue;
      pix.hlineBlend(Math.round(cx - halfW), Math.round(cx + halfW) - 1, ty, shadow);
    }
  };
  for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
    // 建筑坐标是世界绝对坐标，邻块建筑只需按环面回绕（±2048）对齐到本块附近
    const wI = cx - ((cx % 32) + 32) % 32; const wJ = cy - ((cy % 32) + 32) % 32;
    const nb = world.chunkAt((((cx + di) % 32) + 32) % 32, (((cy + dj) % 32) + 32) % 32);
    const ox = ((cx + di) - wI) * CHUNK - nb.x0 - HALO; const oy = ((cy + dj) - wJ) * CHUNK - nb.y0 - HALO;
    for (const b of nb.buildings) {
      const x0 = b.x0 + ox; const y0 = b.y0 + oy; const x1 = b.x1 + ox; const y1 = b.y1 + oy;
      if (x1 + 20 < X0 || y1 + 20 < Y0 || x0 - 20 > X0 + CHUNK || y0 - 20 > Y0 + CHUNK) continue;
      const ext = (isRuined(b) ? b.h * 0.6 : b.h);
      const dx = SHADOW.x * ext; const dy = SHADOW.y * ext;
      shadowPoly([x0, y0, x1, y0, x1 + dx, y0 + dy, x1 + dx, y1 + dy, x0 + dx, y1 + dy, x0, y1]);
    }
  }
  for (const tr of chunk.trees) shadowCircle(tr.x + SHADOW.x * 2.5 * tr.size, tr.y + SHADOW.y * 2.5 * tr.size, 1.5 * tr.size);
  // 战争之城：弹坑与焦痕（远离车道中心的路面边缘 / 人行道 / 空地）
  if (war) {
    for (const cr of cratersOf(world, chunk)) {
      const { x, y, r } = cr;
      const cx = (x - X0) * kpx; const cy = (y - Y0) * kpx; const rr = r * kpx;
      const ya = Math.max(0, Math.floor(cy - rr * 1.4)); const yb = Math.min(T - 1, Math.ceil(cy + rr * 1.4));
      const rim = col(PAL.craterRim); const inner = col(PAL.crater); const soot = col(PAL.scorch);
      for (let ty = ya; ty <= yb; ty++) for (let tx = Math.max(0, Math.floor(cx - rr * 1.4)); tx <= Math.min(T - 1, cx + rr * 1.4); tx++) {
        const d = Math.hypot((tx + 0.5 - cx) / kpx, (ty + 0.5 - cy) / kpx);
        const wob = 1 + 0.18 * Math.sin(Math.atan2(ty - cy, tx - cx) * 5 + cr.seed);
        if (d < r * 0.75 * wob) data[ty * T + tx] = hash2(tx, ty, cr.seed) < 0.15 ? rim : inner;
        else if (d < r * wob) data[ty * T + tx] = rim;
        else if (d < r * 1.5 * wob && hash2(tx, ty, cr.seed + 7) < 0.45) data[ty * T + tx] = soot;
      }
    }
  }
  return { pix, kpx, junctionIds };
}

function collectJunctionIds(world: World, chunk: Chunk): number[] {
  const ids: number[] = [];
  const seen = new Set<number>();
  for (let j = HALO; j < HALO + CHUNK; j += 4) {
    for (let i = HALO; i < HALO + CHUNK; i += 4) {
      const k = j * P + i;
      if (chunk.junction[k] !== -2) continue;
      const id = world.junctionIdAt(chunk.x0 + i + 0.5, chunk.y0 + j + 0.5);
      if (id < 0 || seen.has(id)) continue;
      seen.add(id); ids.push(id);
    }
  }
  return ids;
}
