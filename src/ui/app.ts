// 应用主循环：仿真推进（固定步长 + 帧插值）、相机、输入、HUD 与训练面板。浏览器专用。
import { City } from '../engine/citynn.ts';
import { World } from '../engine/world.ts';
import { Sim, DT, CONTROL_EVERY, type EgoMode } from '../engine/sim.ts';
import { RewardTracker } from '../engine/reward.ts';
import { Mlp } from '../engine/nn.ts';
import { Camera } from '../render/projection.ts';
import { Renderer, type OverlayFlags } from '../render/renderer.ts';
import { clearSpriteCaches } from '../render/sprites.ts';
import type { VehiclePose } from '../render/scene.ts';
import { Trainer, type TrainProgress } from '../train/trainer.ts';
import { BrowserEvaluator } from '../train/client.ts';

const $ = <T extends HTMLElement = HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`缺少元素 #${id}`);
  return el as T;
};

export class App {
  city: City;
  world: World;
  sim: Sim;
  readonly cam = new Camera();
  readonly renderer: Renderer;
  mode: EgoMode = 'script';
  policy: Mlp | null = null;
  speed = 1;
  paused = false;
  episodeSeed = 1000;
  citySeed = 1;
  readonly overlays: OverlayFlags = { lidar: true, path: true, npcPaths: false, markers: true };
  private keys = new Set<string>();
  private acc = 0;
  private lastT = 0;
  private fps = 60;
  private hudT = 0;
  private tracker = new RewardTracker();
  private manualSteer = 0;
  private manualAccel = 0;
  private autoRestartT = -1;
  private wasDone = false;
  private trainer: Trainer | null = null;
  private evaluator: BrowserEvaluator | null = null;
  private lastProgress: TrainProgress | null = null;
  private prewarmDone = false;
  private dragging = false;
  private dragX = 0; private dragY = 0;
  private toastT = 0;
  private canvas: HTMLCanvasElement;
  private lastLidar = 0;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.city = new City(this.citySeed);
    this.world = new World(this.city, 2000);
    this.sim = this.makeSim();
    this.renderer = new Renderer(canvas);
    this.cam.S = 3;
    this.cam.cx = this.sim.ego.x; this.cam.cy = this.sim.ego.y;
    this.resize();
    this.bindUI();
    this.bindInput();
    window.addEventListener('resize', () => this.resize());
    void this.loadWeights();
  }

  private makeSim(): Sim {
    const sim = new Sim({ city: this.city, episodeSeed: this.episodeSeed, egoMode: this.mode, policy: this.policy, world: this.world, npcCount: 12, horizon: 60 });
    this.tracker = new RewardTracker();
    this.acc = 0;
    return sim;
  }

  /** 换城市种子（城市筛选可能需要几秒，放到下一帧之后执行） */
  async setCity(seed: number): Promise<void> {
    const loading = $('loading'); const txt = $('loading-text');
    loading.classList.remove('done');
    txt.textContent = `正在涌现城市 seed ${seed}…`;
    await new Promise((r) => setTimeout(r, 30));
    this.citySeed = seed;
    this.city = new City(seed);
    this.world = new World(this.city, 2000);
    this.renderer.invalidateTiles();
    clearSpriteCaches();
    this.prewarmDone = false;
    this.sim = this.makeSim();
    this.cam.cx = this.sim.ego.x; this.cam.cy = this.sim.ego.y;
    loading.classList.add('done');
    this.toast(`城市 seed ${seed}（第 ${this.city.attempt} 次尝试通过筛选）`);
  }

  resize(): void {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const M = this.renderer.resize(window.innerWidth, window.innerHeight, dpr);
    this.cam.w = this.canvas.width; this.cam.h = this.canvas.height;
    void M;
  }

  private toast(msg: string): void {
    const el = $('toast');
    el.textContent = msg;
    el.classList.add('show');
    this.toastT = performance.now() + 2500;
  }

  private bindUI(): void {
    const on = (id: string, fn: () => void): void => { $(id).addEventListener('click', fn); };
    on('btn-pause', () => this.togglePause());
    on('btn-reset', () => this.resetEpisode());
    on('btn-next', () => this.nextEpisode());
    on('btn-zoom-in', () => this.setZoom(this.cam.S + 1));
    on('btn-zoom-out', () => this.setZoom(this.cam.S - 1));
    on('btn-follow', () => { this.cam.follow = true; $('btn-follow').classList.add('active'); });
    on('btn-city', () => { const v = Number(($('seed-input') as HTMLInputElement).value); void this.setCity(Number.isFinite(v) ? Math.max(0, Math.floor(v)) : 1); });
    $('speed-seg').addEventListener('click', (e) => {
      const b = (e.target as HTMLElement).closest('button') as HTMLButtonElement | null;
      if (!b) return;
      this.setSpeed(Number(b.dataset.speed ?? '1'));
    });
    $('mode-seg').addEventListener('click', (e) => {
      const b = (e.target as HTMLElement).closest('button') as HTMLButtonElement | null;
      if (!b) return;
      this.setMode(b.dataset.mode as EgoMode);
    });
    $('overlay-seg').addEventListener('click', (e) => {
      const b = (e.target as HTMLElement).closest('button') as HTMLButtonElement | null;
      if (!b) return;
      const k = b.dataset.ov as keyof OverlayFlags;
      this.overlays[k] = !this.overlays[k];
      b.classList.toggle('active', this.overlays[k]);
    });
    on('btn-train', () => $('train-panel').classList.toggle('hidden'));
    on('btn-train-close', () => $('train-panel').classList.add('hidden'));
    on('btn-bc', () => void this.getTrainer().runBC({ episodes: 24 }));
    on('btn-es', () => void this.getTrainer().runES({ generations: 10, population: 24, seedsPerCand: 3, npcEvery: 2 }));
    on('btn-eval', () => void this.getTrainer().evaluate().then((r) => this.toast(`教师 ${r.teacher.reward.toFixed(0)} vs 策略 ${r.policy.reward.toFixed(0)}`)));
    on('btn-stop', () => this.trainer?.stop());
    on('btn-use', () => { if (this.trainer && this.trainer.hasPolicy) { this.policy = this.trainer.policy(); this.toast('已把训练出的策略用于主车'); ($('btn-policy') as HTMLButtonElement).disabled = false; this.setMode('policy'); } });
    on('btn-export', () => {
      if (!this.trainer) return;
      const blob = new Blob([this.trainer.exportWeights()], { type: 'application/json' });
      const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'ego_policy.json'; a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    });
    $('file-import').addEventListener('change', (e) => {
      const f = (e.target as HTMLInputElement).files?.[0];
      if (!f) return;
      void f.text().then((t) => { if (this.getTrainer().importWeights(t)) { this.policy = this.trainer!.policy(); ($('btn-policy') as HTMLButtonElement).disabled = false; this.toast('权重已导入'); } else this.toast('权重文件格式错误'); });
    });
  }

  private getTrainer(): Trainer {
    if (!this.trainer) {
      this.evaluator = new BrowserEvaluator();
      this.trainer = new Trainer(this.evaluator, 2027, 8);
      this.trainer.onChange((p) => { this.lastProgress = p; this.updateTrainPanel(); });
      this.log(`训练 Worker ×${this.evaluator.size} 就绪`);
    }
    return this.trainer;
  }

  private log(msg: string): void {
    const el = $('tr-log');
    el.textContent = (el.textContent ? el.textContent + '\n' : '') + msg;
    el.scrollTop = el.scrollHeight;
  }

  private updateTrainPanel(): void {
    const p = this.lastProgress;
    if (!p) return;
    $('tr-stage').textContent = p.stage === 'idle' ? '未开始' : p.stage === 'collect' ? '采集' : p.stage === 'bc' ? '行为克隆' : p.stage === 'es' ? '进化策略' : p.stage === 'npc' ? 'NPC 进化' : p.stage === 'eval' ? '评估' : p.stage === 'stopped' ? '已停止' : '完成';
    $('tr-progress').textContent = p.text;
    $('tr-current').textContent = Number.isFinite(p.current) ? p.current.toFixed(1) : '—';
    $('tr-best').textContent = Number.isFinite(p.best) && p.best > -Infinity ? p.best.toFixed(1) : '—';
    const busy = this.trainer?.running ?? false;
    ($('btn-bc') as HTMLButtonElement).disabled = busy;
    ($('btn-es') as HTMLButtonElement).disabled = busy;
    ($('btn-eval') as HTMLButtonElement).disabled = busy;
    if (p.log.length) { const el = $('tr-log'); const want = p.log.slice(-8).join('\n'); if (el.textContent !== want) { el.textContent = want; el.scrollTop = el.scrollHeight; } }
    this.drawChart(p.history);
  }

  private drawChart(history: number[]): void {
    const c = $('tr-chart') as HTMLCanvasElement;
    const g = c.getContext('2d');
    if (!g) return;
    g.fillStyle = '#10121a'; g.fillRect(0, 0, c.width, c.height);
    if (history.length < 1) { g.fillStyle = '#555'; g.font = '8px monospace'; g.fillText('回报曲线（每代评估）', 8, 40); return; }
    const lo = Math.min(...history); const hi = Math.max(...history);
    const span = Math.max(1e-6, hi - lo);
    g.strokeStyle = '#2a2d3a'; g.beginPath(); g.moveTo(0, c.height / 2); g.lineTo(c.width, c.height / 2); g.stroke();
    g.strokeStyle = '#5ae6ff'; g.lineWidth = 2; g.beginPath();
    history.forEach((v, i) => {
      const x = history.length === 1 ? c.width / 2 : 6 + (i / (history.length - 1)) * (c.width - 12);
      const y = c.height - 6 - ((v - lo) / span) * (c.height - 12);
      if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
    });
    g.stroke();
    g.fillStyle = '#ece8dc'; g.font = '8px monospace';
    g.fillText(hi.toFixed(0), 4, 10); g.fillText(lo.toFixed(0), 4, c.height - 4);
  }

  private async loadWeights(): Promise<void> {
    try {
      const r = await fetch(`${import.meta.env.BASE_URL}weights/ego_policy.json`, { cache: 'no-cache' });
      if (!r.ok) return;
      const t = await r.text();
      if (this.getTrainer().importWeights(t)) {
        this.policy = this.trainer!.policy();
        ($('btn-policy') as HTMLButtonElement).disabled = false;
        $('btn-policy').title = '神经网络策略驾驶（已加载训练权重）';
        this.toast('已加载训练好的策略权重');
      }
    } catch {
      // 没有预训练权重：策略按钮保持禁用
    }
  }

  // ----- 控制 -----
  togglePause(): void {
    this.paused = !this.paused;
    $('btn-pause').textContent = this.paused ? '▶' : '❚❚';
    $('btn-pause').classList.toggle('active', this.paused);
  }

  setSpeed(s: number): void {
    this.speed = Math.max(1, Math.min(8, s));
    $('speed-seg').querySelectorAll('button').forEach((b) => b.classList.toggle('active', Number((b as HTMLElement).dataset.speed) === this.speed));
  }

  setZoom(S: number): void {
    this.cam.S = Math.max(2, Math.min(6, S));
    this.renderer.invalidateTiles();
    this.prewarmDone = false;
    $('zoom').textContent = `×${this.cam.S}`;
  }

  setMode(m: EgoMode): void {
    if (m === 'policy' && !this.policy) { this.toast('尚无策略权重：先训练或导入'); return; }
    this.mode = m;
    this.sim.cfg.egoMode = m;
    $('mode-seg').querySelectorAll('button').forEach((b) => b.classList.toggle('active', (b as HTMLElement).dataset.mode === m));
    $('mode').textContent = m === 'script' ? '教师' : m === 'policy' ? '策略' : '手动';
  }

  resetEpisode(): void {
    this.sim = this.makeSim();
    this.autoRestartT = -1;
    this.wasDone = false;
  }

  nextEpisode(): void {
    this.episodeSeed++;
    this.resetEpisode();
  }

  private bindInput(): void {
    window.addEventListener('keydown', (e) => {
      if ((e.target as HTMLElement).tagName === 'INPUT') return;
      const k = e.key.toLowerCase();
      this.keys.add(k);
      if (k === ' ') { e.preventDefault(); this.togglePause(); }
      else if (k === '1') this.setSpeed(1);
      else if (k === '2') this.setSpeed(2);
      else if (k === '3') this.setSpeed(4);
      else if (k === 'm') this.setMode(this.mode === 'script' ? (this.policy ? 'policy' : 'manual') : this.mode === 'policy' ? 'manual' : 'script');
      else if (k === 'n') this.nextEpisode();
      else if (k === 'r') this.resetEpisode();
      else if (k === '+' || k === '=') this.setZoom(this.cam.S + 1);
      else if (k === '-' || k === '_') this.setZoom(this.cam.S - 1);
      else if (k === 'h') $('help').classList.toggle('hidden');
      else if (k === 'arrowup' || k === 'arrowdown' || k === 'arrowleft' || k === 'arrowright') e.preventDefault();
    });
    window.addEventListener('keyup', (e) => this.keys.delete(e.key.toLowerCase()));
    const c = this.canvas;
    c.addEventListener('pointerdown', (e) => { this.dragging = true; this.dragX = e.clientX; this.dragY = e.clientY; c.classList.add('dragging'); c.setPointerCapture(e.pointerId); });
    c.addEventListener('pointermove', (e) => {
      if (!this.dragging) return;
      const dpr = c.width / c.clientWidth;
      const dx = (e.clientX - this.dragX) * dpr; const dy = (e.clientY - this.dragY) * dpr;
      this.dragX = e.clientX; this.dragY = e.clientY;
      if (Math.abs(dx) + Math.abs(dy) > 0) {
        this.cam.follow = false;
        $('btn-follow').classList.remove('active');
        const [wx, wy] = this.cam.toWorld(c.width / 2 - dx, c.height / 2 - dy);
        this.cam.cx = wx; this.cam.cy = wy;
      }
    });
    const end = (): void => { this.dragging = false; c.classList.remove('dragging'); };
    c.addEventListener('pointerup', end); c.addEventListener('pointercancel', end);
    c.addEventListener('wheel', (e) => { e.preventDefault(); this.setZoom(this.cam.S + (e.deltaY < 0 ? 1 : -1)); }, { passive: false });
  }

  // ----- 主循环 -----
  start(): void {
    this.lastT = performance.now();
    requestAnimationFrame((t) => this.frame(t));
    const prewarm = (): void => {
      if (!this.prewarmDone) {
        this.prewarmDone = this.renderer.prewarm(this.world, this.cam, 10);
        if (this.prewarmDone) $('loading').classList.add('done');
      }
      setTimeout(prewarm, 16);
    };
    setTimeout(prewarm, 0);
  }

  private frame(t: number): void {
    const dt = Math.min(0.1, (t - this.lastT) / 1000);
    this.lastT = t;
    this.fps = this.fps * 0.9 + (dt > 0 ? 1 / dt : 60) * 0.1;
    // 手动驾驶输入
    if (this.mode === 'manual') {
      const left = this.keys.has('arrowleft') || this.keys.has('a');
      const right = this.keys.has('arrowright') || this.keys.has('d');
      const up = this.keys.has('arrowup') || this.keys.has('w');
      const down = this.keys.has('arrowdown') || this.keys.has('s');
      const target = (right ? 1 : 0) - (left ? 1 : 0);
      const rate = target === 0 ? 3.5 : 2.2;
      this.manualSteer += Math.max(-rate * dt, Math.min(rate * dt, target - this.manualSteer));
      const accT = up ? 1 : down ? -1 : -0.12;
      this.manualAccel += Math.max(-4 * dt, Math.min(4 * dt, accT - this.manualAccel));
      this.sim.manualSteer = this.manualSteer; this.sim.manualAccel = this.manualAccel;
    }
    // 仿真推进
    if (!this.paused && this.autoRestartT < 0) {
      this.acc += dt * this.speed;
      let steps = 0;
      const maxSteps = Math.ceil((this.speed * 0.05) / DT) + 2;
      while (this.acc >= DT && steps < maxSteps) {
        this.sim.step();
        this.acc -= DT;
        steps++;
        if (this.sim.stepCount % CONTROL_EVERY === 0) this.tracker.tick(this.sim);
        if (this.sim.done) {
          if (!this.wasDone) {
            for (const e of this.sim.events) if (e.t > this.sim.time - 0.05 && (e.type === 'collision' || e.type === 'hitStatic' || e.type === 'redLight' || e.type === 'nearMiss')) {
              this.renderer.flashes.push({ t: e.t, x: e.x, y: e.y, color: e.type === 'nearMiss' ? '#f4d040' : '#ff5048' });
            }
            if (this.mode !== 'manual') this.autoRestartT = 1.5;
          }
          this.wasDone = true;
          break;
        }
      }
    } else if (this.autoRestartT >= 0 && !this.paused) {
      this.autoRestartT -= dt;
      if (this.autoRestartT < 0) this.nextEpisode();
    }
    // 雷达叠加：非策略模式 10 Hz 扫描
    if (this.mode !== 'policy' && t - this.lastLidar > 100) { this.sim.computeLidar(); this.lastLidar = t; }
    // 相机
    const alpha = Math.min(1, this.acc / DT);
    const poses = this.poses(alpha);
    if (this.cam.follow) {
      const ego = poses[0];
      const k = 1 - Math.exp(-dt * 8);
      this.cam.cx += (ego.x - this.cam.cx) * k; this.cam.cy += (ego.y - this.cam.cy) * k;
    }
    this.cam.begin();
    this.renderer.draw(this.sim, this.cam, poses, alpha, this.overlays);
    // HUD 10 Hz
    this.hudT += dt;
    if (this.hudT > 0.1) { this.hudT = 0; this.updateHud(); }
    if (this.toastT && performance.now() > this.toastT) { $('toast').classList.remove('show'); this.toastT = 0; }
    requestAnimationFrame((tt) => this.frame(tt));
  }

  private poses(alpha: number): VehiclePose[] {
    const out: VehiclePose[] = [];
    for (const v of this.sim.vehicles) {
      let dh = v.heading - v.pheading;
      if (dh > Math.PI) dh -= Math.PI * 2; else if (dh < -Math.PI) dh += Math.PI * 2;
      out.push({ x: v.px + (v.x - v.px) * alpha, y: v.py + (v.y - v.py) * alpha, heading: v.pheading + dh * alpha, vehicle: v });
    }
    return out;
  }

  private updateHud(): void {
    const ego = this.sim.ego;
    const st = this.sim.egoState;
    $('speed').textContent = String(Math.round(ego.speed * 3.6));
    $('status').textContent = st.status || '巡航';
    const sig = $('signal');
    sig.className = 'dot' + (st.signal === 0 ? ' green' : st.signal === 1 ? ' yellow' : st.signal === 2 ? ' red' : '');
    const bar = $('accel-bar');
    const a = Math.max(-1, Math.min(1, ego.accel / 6));
    bar.style.left = a < 0 ? `${50 + a * 50}%` : '50%';
    bar.style.width = `${Math.abs(a) * 50}%`;
    bar.classList.toggle('brake', a < 0);
    $('reward').textContent = `累计奖励 ${this.tracker.total.toFixed(1)}`;
    $('episode').textContent = String(this.episodeSeed);
    $('time').textContent = `${this.sim.time.toFixed(1)}s${this.sim.done ? ` · 结束(${this.sim.doneReason})` : ''}`;
    $('fps').textContent = String(Math.round(this.fps));
    $('city').textContent = `seed ${this.citySeed} · ${this.city.attempt} 次尝试`;
    const m = this.sim.metrics;
    $('metrics').textContent = `NPC 碰撞 ${m.collisions - m.egoCollisions} · 主车碰撞 ${m.egoCollisions} · 险情 ${m.nearMisses}`;
  }
}
