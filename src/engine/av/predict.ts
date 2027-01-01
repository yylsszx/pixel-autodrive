// 轨迹预测：对探测到的车辆做"定速—定转向率"（CTRV）外推，给出未来 dt 秒后的位置。
// 对应 Apollo prediction / Autoware 的障碍物轨迹预测模块；只使用感知输出（位置、速度、航向、角速度）。
import type { Detected } from './perceive.ts';
import type { Vec2 } from '../math.ts';

/** 未来 dt 秒的位置（直线行驶时退化为匀速外推） */
export function predictAt(o: Detected, dt: number, out: Vec2): Vec2 {
  const v = o.vehicle;
  const w = o.yawRate;
  if (Math.abs(w) < 1e-3) {
    out.x = v.x + Math.cos(v.heading) * v.speed * dt;
    out.y = v.y + Math.sin(v.heading) * v.speed * dt;
    return out;
  }
  const th = w * dt;
  out.x = v.x + v.speed / w * (Math.sin(v.heading + th) - Math.sin(v.heading));
  out.y = v.y - v.speed / w * (Math.cos(v.heading + th) - Math.cos(v.heading));
  return out;
}

/** 按匀速直线估计：该车到达点 (px, py) 附近（半径 r）的最早时间；到不了返回 Infinity */
export function timeToReach(o: Detected, px: number, py: number, r: number): number {
  const v = o.vehicle;
  if (v.speed < 0.3) return Infinity;
  const dx = px - v.x; const dy = py - v.y;
  const along = dx * Math.cos(v.heading) + dy * Math.sin(v.heading);
  const lat = Math.abs(-dx * Math.sin(v.heading) + dy * Math.cos(v.heading));
  if (lat > r || along < -r) return Infinity;
  return Math.max(0, along - r) / v.speed;
}

/** 两车按预测外推，未来 horizon 秒内的最小中心距离 */
export function minPredictedDist(a: Detected, b: Detected, horizon: number, steps = 6): number {
  const p1 = { x: 0, y: 0 }; const p2 = { x: 0, y: 0 };
  let best = Infinity;
  for (let i = 0; i <= steps; i++) {
    const dt = (horizon * i) / steps;
    predictAt(a, dt, p1); predictAt(b, dt, p2);
    const d = Math.hypot(p1.x - p2.x, p1.y - p2.y) - (a.vehicle.spec.len + b.vehicle.spec.len) / 2;
    if (d < best) best = d;
  }
  return best;
}
