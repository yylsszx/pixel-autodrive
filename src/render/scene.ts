// 场景组装：根据相机与仿真状态收集可见区块的实体（建筑 / 树 / 路灯 / 信号灯 / 车辆），
// 按等距深度（x + y）排序，并给出地面阴影。Node 预览与浏览器渲染共用。
import { World, CHUNK, CHUNKS_PER_SIDE } from '../engine/world.ts';
import type { Vehicle } from '../engine/vehicle.ts';
import { Camera } from './projection.ts';
import { buildingSprite, treeSprite, lampSprite, signalSprite, vehicleSprite, type Sprite } from './sprites.ts';

export type ItemKind = 'building' | 'tree' | 'lamp' | 'signal' | 'vehicle';

export interface DrawItem {
  kind: ItemKind;
  depth: number;
  sprite: Sprite;
  /** 锚点的画布坐标（浮点，绘制时取整） */
  x: number;
  y: number;
  vehicle?: Vehicle;
  /** 信号灯朝向状态（用于闪烁） */
  state?: number;
}

export interface Shadow {
  pts?: number[]; // 画布坐标多边形
  ellipse?: { x: number; y: number; rx: number; ry: number };
}

export interface Scene {
  shadows: Shadow[];
  items: DrawItem[];
  /** 可见区块（核心坐标，未取模） */
  chunks: { i: number; j: number }[];
}

/** 渲染用的车辆位姿（可插值） */
export interface VehiclePose { x: number; y: number; heading: number; vehicle: Vehicle; }

export function visibleChunks(cam: Camera): { i: number; j: number }[] {
  const b = cam.visibleBounds();
  const out: { i: number; j: number }[] = [];
  const i0 = Math.floor(b.x0 / CHUNK) - 1; const i1 = Math.floor(b.x1 / CHUNK) + 1;
  const j0 = Math.floor(b.y0 / CHUNK) - 1; const j1 = Math.floor(b.y1 / CHUNK) + 1;
  for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) out.push({ i, j });
  return out;
}

const wrap = (v: number): number => ((v % CHUNKS_PER_SIDE) + CHUNKS_PER_SIDE) % CHUNKS_PER_SIDE;

/** 收集实体（不含地面瓦片） */
export function collectScene(world: World, cam: Camera, poses: VehiclePose[], junctionIdsOf: (i: number, j: number) => number[], time: number): Scene {
  const S = cam.S;
  const shadows: Shadow[] = [];
  const items: DrawItem[] = [];
  const b = cam.visibleBounds();
  const chunks = visibleChunks(cam);
  const seenJunction = new Set<number>();
  for (const c of chunks) {
    const chunk = world.chunkAt(wrap(c.i), wrap(c.j));
    const ox = (c.i - wrap(c.i)) * CHUNK; const oy = (c.j - wrap(c.j)) * CHUNK; // 环面回绕偏移（实体坐标 + 偏移 = 画布附近的世界坐标）
    for (const bd of chunk.buildings) {
      const x0 = bd.x0 + ox; const y0 = bd.y0 + oy; const x1 = bd.x1 + ox; const y1 = bd.y1 + oy;
      if (x1 < b.x0 - 40 || y1 < b.y0 - 40 || x0 > b.x1 + 20 || y0 > b.y1 + 20) continue;
      const [sx, sy] = cam.toScreen(x1, y1, 0);
      items.push({ kind: 'building', depth: x1 + y1, sprite: buildingSprite(bd, S), x: sx, y: sy });
      // 阴影：沿 +y 方向延伸
      const ext = bd.h * 0.45;
      shadows.push({ pts: [...cam.toScreen(x0, y1, 0), ...cam.toScreen(x1, y1, 0), ...cam.toScreen(x1, y1 + ext, 0), ...cam.toScreen(x0, y1 + ext, 0)] });
    }
    for (const tr of chunk.trees) {
      const x = tr.x + ox; const y = tr.y + oy;
      if (x < b.x0 - 5 || y < b.y0 - 5 || x > b.x1 + 5 || y > b.y1 + 5) continue;
      const [sx, sy] = cam.toScreen(x, y, 0);
      items.push({ kind: 'tree', depth: x + y, sprite: treeSprite(tr.variant, tr.size, S), x: sx, y: sy });
      const r = 1.6 * tr.size * S;
      shadows.push({ ellipse: { x: sx + r * 0.35, y: sy + r * 0.1, rx: r, ry: r * 0.5 } });
    }
    for (const lp of chunk.lamps) {
      const x = lp.x + ox; const y = lp.y + oy;
      if (x < b.x0 - 5 || y < b.y0 - 5 || x > b.x1 + 5 || y > b.y1 + 5) continue;
      const [sx, sy] = cam.toScreen(x, y, 0);
      items.push({ kind: 'lamp', depth: x + y, sprite: lampSprite(S), x: sx, y: sy });
    }
    for (const id of junctionIdsOf(c.i, c.j)) {
      if (seenJunction.has(id)) continue;
      seenJunction.add(id);
      const j = world.junction(id);
      if (!j || !j.signalized) continue;
      for (const e of j.entries) {
        // 灯杆放在进口道右侧行驶方向的路缘外 1.2 m
        const px = e.x + e.dy * (e.halfWidth + 1.2) + e.dx * 1.0;
        const py = e.y - e.dx * (e.halfWidth + 1.2) + e.dy * 1.0;
        if (px < b.x0 - 5 || py < b.y0 - 5 || px > b.x1 + 5 || py > b.y1 + 5) continue;
        const [sx, sy] = cam.toScreen(px, py, 0);
        const st = world.signalState(j, e, time);
        items.push({ kind: 'signal', depth: px + py, sprite: signalSprite(st, S), x: sx, y: sy, state: st });
      }
    }
  }
  for (const p of poses) {
    const [sx, sy] = cam.toScreen(p.x, p.y, 0);
    const v = p.vehicle;
    items.push({ kind: 'vehicle', depth: p.x + p.y, sprite: vehicleSprite(v.spec, v.colorIdx, p.heading, S), x: sx, y: sy, vehicle: v });
    // 车底阴影：车身在地面上的四边形（略向 +y 偏移）
    const f = [Math.cos(p.heading), Math.sin(p.heading)]; const r = [-f[1], f[0]];
    const hl = v.spec.len / 2; const hw = v.spec.wid / 2;
    const pts: number[] = [];
    for (const [a, bb] of [[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]]) {
      pts.push(...cam.toScreen(p.x + f[0] * a + r[0] * bb + 0.25, p.y + f[1] * a + r[1] * bb + 0.25, 0));
    }
    shadows.push({ pts });
  }
  items.sort((a, b2) => (a.depth - b2.depth) || (a.kind === b2.kind ? 0 : a.kind === 'vehicle' ? 1 : -1));
  return { shadows, items, chunks };
}
