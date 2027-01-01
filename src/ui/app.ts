// 应用主循环：仿真推进（固定步长 + 帧插值）、相机（等距 / 低角 / 俯视 / 追尾，可旋转俯仰缩放）、
// 鼠标与原生触控（单指平移 + 惯性、双指捏合缩放 / 扭转朝向 / 上下俯仰、手动驾驶触控按键）、HUD、战争之城与训练面板。
import { City } from '../engine/citynn.ts';
import { World } from '../engine/world.ts';
import { Sim, DT, CONTROL_EVERY, type EgoMode } from '../engine/sim.ts';
import { RewardTracker } from '../engine/reward.ts';
import { Mlp } from '../engine/nn.ts';
import { Camera, VIEW_PRESETS, type CamMode } from '../render/projection.ts';
import { Renderer, type OverlayFlags, type VehiclePose } from '../render/renderer.ts';
import { clearSpriteCaches } from '../render/sprites.ts';
import { Fx } from '../render/fx.ts';
import { Trainer, type TrainProgress } from '../train/trainer.ts';
import { BrowserEvaluator, BrowserStackEvaluator } from '../train/client.ts';
import { StackTrainer } from '../train/stackTrainer.ts';
import { stackFromPlain, type AvStack, type StackPlain } from '../engine/av/stack.ts';

const $ = <T extends HTMLElement = HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`缺少元素 #${id}`);
  return el as T;
};

/** 指针捕获：合成事件或指针已释放时浏览器会抛错，忽略即可 */
const capture = (el: Element, id: number): void => { try { el.setPointerCapture(id); } catch { /* ignore */ } };

interface PointerInfo { x: number; y: number; sx: number; sy: number; t: number; moved: number; }

export class App {
  city: City;
  world: World;
  sim: Sim;
  readonly cam = new Camera();
  readonly renderer: Renderer;
  readonly fx = new Fx();
  mode: EgoMode = 'script';
  policy: Mlp | null = null;
  /** ADS 风格全栈（GOD 大网 → PDP）：加载后「策略」模式改用全栈驾驶 */
  stack: AvStack | null = null;
  private stackTrainer: StackTrainer | null = null;
  private stackEvaluator: BrowserStackEvaluator | null = null;
  war = false;
  speed = 1;
  paused = false;
  episodeSeed = 1000;
  citySeed = 1;
  resMode: 'sharp' | 'pixel' = 'sharp';
  readonly overlays: OverlayFlags = { lidar: true, path: true, npcPaths: false, markers: true, perception: true, god: true };
  private keys = new Set<string>();
  private acc = 0;
  private lastT = 0;
  private fps = 60;
  private hudT = 0;
  private tracker = new RewardTracker();
  private manualSteer = 0;
  private manualAccel = 0;
  // 触控驾驶
  private touchSteer = 0;
  private touchThrottle = false;
  private touchBrake = false;
  private trainer: Trainer | null = null;
  private evaluator: BrowserEvaluator | null = null;
  private lastProgress: TrainProgress | null = null;
  private dragging = false;
  private toastT = 0;
  private canvas: HTMLCanvasElement;
  private lastLidar = 0;
  // 手势
  private pointers = new Map<number, PointerInfo>();
  private gesture: 'none' | 'pan' | 'pinch' | 'right' = 'none';
  private pinchDist = 0;
  private pinchAngle = 0;
  private pinchRatio = 1;
  private pinchMidY = 0;
  private velX = 0; private velY = 0;
  private lastMoveT = 0;
  viewChanging = false;
  private viewSettleT = 0;
  private damageFlash = 0;
  private lastTapT = 0;


  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.city = new City(this.citySeed);
    this.world = new World(this.city, 2000);
    this.sim = this.makeSim();
    this.renderer = new Renderer(canvas);
    this.cam.S = 4;
    this.cam.cx = this.sim.ego.x; this.cam.cy = this.sim.ego.y;
    this.resize();
    this.bindUI();
    this.bindInput();
    window.addEventListener('resize', () => this.resize());
    void this.loadWeights();
    // 触屏设备默认更紧凑的分辨率档位
    if (window.matchMedia('(pointer: coarse)').matches) { this.resMode = 'sharp'; }
  }

  private makeSim(): Sim {
    const sim = new Sim({ city: this.city, episodeSeed: this.episodeSeed, egoMode: this.mode, policy: this.stack ? this.stack.pdp : this.policy, stack: this.stack, world: this.world, npcCount: 12, horizon: 1e9, war: this.war }); // 连续驾驶：不设回合时长，失误就地恢复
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
    this.renderer.invalidateAll();
    clearSpriteCaches();
    this.sim = this.makeSim();
    this.cam.cx = this.sim.ego.x; this.cam.cy = this.sim.ego.y;
    loading.classList.add('done');
    this.toast(`城市 seed ${seed}（第 ${this.city.attempt} 次尝试通过筛选）`);
  }

  resize(): void {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    this.renderer.resize(window.innerWidth, window.innerHeight, dpr, this.resMode === 'pixel' ? 640 : 1280);
    this.cam.w = this.canvas.width; this.cam.h = this.canvas.height;
    $('zoom').textContent = `×${this.cam.S}`;
  }

  setResolution(mode: 'sharp' | 'pixel'): void {
    this.resMode = mode;
    this.resize();
    $('btn-res').textContent = mode === 'pixel' ? '像素' : '清晰';
    $('btn-res').classList.toggle('active', mode === 'sharp');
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
    on('btn-res', () => this.setResolution(this.resMode === 'sharp' ? 'pixel' : 'sharp'));
    on('btn-war', () => this.setWar(!this.war));
    on('btn-menu', () => document.body.classList.toggle('menu-open'));
    on('btn-rot-left', () => this.rotateBy(-Math.PI / 12));
    on('btn-rot-right', () => this.rotateBy(Math.PI / 12));
    $('pitch-slider').addEventListener('input', (e) => { this.cam.k = Number((e.target as HTMLInputElement).value) / 100; this.setViewMode(this.cam.mode === 'chase' ? 'chase' : 'iso', false); });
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
    $('view-seg').addEventListener('click', (e) => {
      const b = (e.target as HTMLElement).closest('button') as HTMLButtonElement | null;
      if (!b) return;
      this.setViewMode(b.dataset.view as CamMode, true);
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
    on('btn-bc', () => void this.getTrainer().runBC({ episodes: 24, warMix: 0.5 }));
    on('btn-es', () => void this.getTrainer().runES({ generations: 10, population: 24, seedsPerCand: 3, npcEvery: 2, warMix: 0.5 }));
    on('btn-stack', () => void this.runStackTraining());
    on('btn-eval', () => void this.getTrainer().evaluate(undefined, 0.5).then((r) => this.toast(`教师 ${r.teacher.reward.toFixed(0)} vs 策略 ${r.policy.reward.toFixed(0)}`)));
    on('btn-stop', () => this.trainer?.stop());
    on('btn-use', () => {
      if (this.stackTrainer && this.stackTrainer.bestTheta) { this.applyStack(this.stackTrainer.stack); this.toast('已把训练出的全栈（GOD → PDP）用于主车'); this.setMode('policy'); return; }
      if (this.trainer && this.trainer.hasPolicy) { this.policy = this.trainer.policy(); this.stack = null; this.sim.cfg.stack = null; this.toast('已把训练出的策略用于主车'); ($('btn-policy') as HTMLButtonElement).disabled = false; this.setMode('policy'); }
    });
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
    // 触控驾驶：转向滑条 + 油门 / 刹车（各按键独立跟踪指针）
    const steer = $('touch-steer');
    const setSteer = (clientX: number): void => {
      const r = steer.getBoundingClientRect();
      this.touchSteer = Math.max(-1, Math.min(1, ((clientX - r.left) / r.width) * 2 - 1));
      $('steer-knob').style.left = `${(this.touchSteer + 1) * 50}%`;
    };
    steer.addEventListener('pointerdown', (e) => { capture(steer, e.pointerId); setSteer(e.clientX); e.preventDefault(); });
    steer.addEventListener('pointermove', (e) => { if (steer.hasPointerCapture(e.pointerId)) setSteer(e.clientX); });
    const clearSteer = (): void => { this.touchSteer = 0; $('steer-knob').style.left = '50%'; };
    steer.addEventListener('pointerup', clearSteer); steer.addEventListener('pointercancel', clearSteer);
    const pedal = (id: string, on: boolean): void => {
      const el = $(id);
      el.addEventListener('pointerdown', (e) => { capture(el, e.pointerId); if (id === 'touch-throttle') this.touchThrottle = on; else this.touchBrake = on; el.classList.add('pressed'); e.preventDefault(); });
      const off = (): void => { if (id === 'touch-throttle') this.touchThrottle = false; else this.touchBrake = false; el.classList.remove('pressed'); };
      el.addEventListener('pointerup', off); el.addEventListener('pointercancel', off); el.addEventListener('lostpointercapture', off);
    };
    pedal('touch-throttle', true); pedal('touch-brake', true);
  }

  // ----- 视角 -----
  setViewMode(mode: CamMode, animate: boolean): void {
    const preset = VIEW_PRESETS.find((p) => p.id === mode)!;
    this.cam.mode = mode;
    this.cam.follow = true;
    $('btn-follow').classList.add('active');
    $('view-seg').querySelectorAll('button').forEach((b) => b.classList.toggle('active', (b as HTMLElement).dataset.view === mode));
    if (!preset.chase) {
      this.cam.k = preset.k;
      ($('pitch-slider') as HTMLInputElement).value = String(Math.round(preset.k * 100));
      if (mode === 'iso' && animate) this.cam.yaw = 0;
      if (mode === 'top' && animate) this.cam.yaw = 0;
    } else {
      this.cam.k = preset.k;
      ($('pitch-slider') as HTMLInputElement).value = String(Math.round(preset.k * 100));
    }
    this.viewChanging = true; this.viewSettleT = 0.15;
    this.updateViewHud();
  }

  rotateBy(d: number): void {
    if (this.cam.mode === 'chase') this.setViewMode('iso', false);
    this.cam.yaw += d;
    this.viewChanging = true; this.viewSettleT = 0.15;
    this.updateViewHud();
  }

  pitchBy(d: number): void {
    this.cam.k = Math.max(0.3, Math.min(1, this.cam.k + d));
    ($('pitch-slider') as HTMLInputElement).value = String(Math.round(this.cam.k * 100));
    this.viewChanging = true; this.viewSettleT = 0.15;
    this.updateViewHud();
  }

  private updateViewHud(): void {
    const deg = ((Math.round(this.cam.yaw * 180 / Math.PI) % 360) + 360) % 360;
    $('view-info').textContent = `朝向 ${deg}° · 俯仰 ${Math.round(this.cam.k * 100)}%`;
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

  /** 应用全栈权重：当前仿真实例立即切换（不重开行程） */
  private applyStack(st: AvStack): void {
    this.stack = st;
    this.sim.cfg.stack = st; this.sim.cfg.policy = st.pdp;
    ($('btn-policy') as HTMLButtonElement).disabled = false;
    $('btn-policy').title = 'ADS 风格全栈驾驶：GOD 大网感知 → PDP 轨迹规划（已加载训练权重）';
  }

  /** 浏览器内训练全栈：GOD 大网监督 → PDP 行为克隆 + DAgger（约 3–5 分钟，Worker 池并行） */
  private async runStackTraining(): Promise<void> {
    if (!this.stackTrainer) {
      if (!this.evaluator) this.getTrainer();
      this.stackEvaluator = new BrowserStackEvaluator(this.evaluator!);
      this.stackTrainer = new StackTrainer(this.stackEvaluator, 2027, 8);
      this.stackTrainer.onChange((p) => { this.lastProgress = p; this.updateTrainPanel(); });
    }
    if (this.stackTrainer.running) return;
    await this.stackTrainer.trainGod({ godEpisodes: 32, godValEpisodes: 4, godEpochs: 4, warMix: 0.5 });
    await this.stackTrainer.trainPdp({ godEpisodes: 32, daggerRounds: 2, daggerEpisodes: 12, epochs: 12, warMix: 0.5 });
    this.applyStack(this.stackTrainer.stack);
    this.toast('全栈训练完成：已用于主车');
  }

  private async loadWeights(): Promise<void> {
    try {
      const rs = await fetch(`${import.meta.env.BASE_URL}weights/ego_stack.json`, { cache: 'no-cache' });
      if (rs.ok) {
        const st = stackFromPlain((await rs.json()) as StackPlain);
        this.applyStack(st);
        this.toast('已加载训练好的全栈权重（GOD 大网 → PDP）');
      }
    } catch { /* 没有全栈权重文件 */ }
    try {
      const r = await fetch(`${import.meta.env.BASE_URL}weights/ego_policy.json`, { cache: 'no-cache' });
      if (!r.ok) return;
      const t = await r.text();
      if (this.getTrainer().importWeights(t)) {
        if (this.trainer!.net.sizes[0] !== 68) { this.trainer = null; this.evaluator?.dispose(); this.evaluator = null; return; }
        this.policy = this.trainer!.policy();
        ($('btn-policy') as HTMLButtonElement).disabled = false;
        $('btn-policy').title = '神经网络策略驾驶（已加载训练权重）';
        this.toast(this.stack ? '已加载权重：全栈 GOD → PDP（「全栈」模式）与 68 维策略' : '已加载训练好的策略权重');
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
    $('zoom').textContent = `×${this.cam.S}`;
  }

  setWar(on: boolean): void {
    if (on === this.war) return;
    this.war = on;
    $('btn-war').classList.toggle('active', on);
    $('war-panel').classList.toggle('hidden', !on);
    document.body.classList.toggle('war', on);
    this.fx.decals.length = 0; this.fx.explosions.length = 0;
    this.sim.setWar(on); // 不跳回起点：沿当前的路继续开
    this.toast(on ? '战争之城：沿路到达检查站（每轮 5 个），注意弹着预警' : '回到和平之城');
  }

  setMode(m: EgoMode): void {
    if (m === 'policy' && !this.policy && !this.stack) { this.toast('尚无策略权重：先训练或导入'); return; }
    this.mode = m;
    this.sim.cfg.egoMode = m;
    $('mode-seg').querySelectorAll('button').forEach((b) => b.classList.toggle('active', (b as HTMLElement).dataset.mode === m));
    $('mode').textContent = m === 'script' ? '教师' : m === 'policy' ? (this.stack ? '全栈' : '策略') : '手动';
    document.body.classList.toggle('manual', m === 'manual');
    if (m === 'manual') document.body.classList.remove('menu-open');
  }

  resetEpisode(): void {
    this.sim = this.makeSim();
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
      else if (k === 'm') this.setMode(this.mode === 'script' ? (this.policy || this.stack ? 'policy' : 'manual') : this.mode === 'policy' ? 'manual' : 'script');
      else if (k === 'n') this.nextEpisode();
      else if (k === 'r') this.resetEpisode();
      else if (k === '+' || k === '=') this.setZoom(this.cam.S + 1);
      else if (k === '-' || k === '_') this.setZoom(this.cam.S - 1);
      else if (k === 'h') $('help').classList.toggle('hidden');
      else if (k === 'q') this.rotateBy(Math.PI / 24);
      else if (k === 'e') this.rotateBy(-Math.PI / 24);
      else if (k === 'v') this.setViewMode(this.cam.mode === 'iso' ? 'chase' : 'iso', true);
      else if (k === 'w') this.setWar(!this.war);
      else if (k === 'arrowup' || k === 'arrowdown' || k === 'arrowleft' || k === 'arrowright') e.preventDefault();
    });
    window.addEventListener('keyup', (e) => this.keys.delete(e.key.toLowerCase()));
    window.addEventListener('blur', () => this.keys.clear());
    const c = this.canvas;
    const toLogical = (clientX: number, clientY: number): [number, number] => {
      const r = c.getBoundingClientRect();
      return [(clientX - r.left) * (c.width / r.width), (clientY - r.top) * (c.height / r.height)];
    };
    c.addEventListener('contextmenu', (e) => e.preventDefault());
    c.addEventListener('pointerdown', (e) => {
      document.body.classList.remove('menu-open');
      if (e.pointerType === 'mouse' && e.button === 2) { this.gesture = 'right'; this.dragging = true; this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY, t: performance.now(), moved: 0 }); capture(c, e.pointerId); return; }
      const [lx, ly] = toLogical(e.clientX, e.clientY);
      this.pointers.set(e.pointerId, { x: lx, y: ly, sx: lx, sy: ly, t: e.timeStamp, moved: 0 });
      capture(c, e.pointerId);
      this.velX = 0; this.velY = 0;
      if (this.pointers.size === 1) { this.gesture = 'pan'; this.dragging = true; c.classList.add('dragging'); }
      else if (this.pointers.size === 2) {
        this.gesture = 'pinch';
        const [a, b] = [...this.pointers.values()];
        this.pinchDist = Math.hypot(a.x - b.x, a.y - b.y); this.pinchAngle = Math.atan2(b.y - a.y, b.x - a.x);
        this.pinchRatio = 1; this.pinchMidY = (a.y + b.y) / 2;
      }
      e.preventDefault();
    });
    c.addEventListener('pointermove', (e) => {
      const p = this.pointers.get(e.pointerId);
      if (!p) return;
      const [lx, ly] = toLogical(e.clientX, e.clientY);
      const dx = lx - p.x; const dy = ly - p.y;
      p.moved += Math.abs(dx) + Math.abs(dy);
      p.x = lx; p.y = ly;
      const now = performance.now();
      const dtm = Math.max(1, now - this.lastMoveT); this.lastMoveT = now;
      if (this.gesture === 'pan' && this.pointers.size === 1) {
        this.cam.follow = false; $('btn-follow').classList.remove('active');
        this.cam.panBy(dx, dy);
        this.velX = dx * (16 / dtm); this.velY = dy * (16 / dtm);
      } else if (this.gesture === 'pinch' && this.pointers.size === 2) {
        const [a, b] = [...this.pointers.values()];
        const dist = Math.hypot(a.x - b.x, a.y - b.y); const ang = Math.atan2(b.y - a.y, b.x - a.x);
        const mid = [(a.x + b.x) / 2, (a.y + b.y) / 2];
        // 缩放（整数档位，带滞回）
        this.pinchRatio *= dist / Math.max(1, this.pinchDist);
        if (this.pinchRatio > 1.3 && this.cam.S < 6) { this.cam.zoomAt(mid[0], mid[1], this.cam.S + 1); this.pinchRatio = 1; this.setZoom(this.cam.S); }
        else if (this.pinchRatio < 0.75 && this.cam.S > 2) { this.cam.zoomAt(mid[0], mid[1], this.cam.S - 1); this.pinchRatio = 1; this.setZoom(this.cam.S); }
        // 扭转 → 朝向
        let dAng = ang - this.pinchAngle; if (dAng > Math.PI) dAng -= Math.PI * 2; else if (dAng < -Math.PI) dAng += Math.PI * 2;
        if (Math.abs(dAng) > 0.01) { if (this.cam.mode === 'chase') this.setViewMode('iso', false); this.cam.rotateAt(mid[0], mid[1], this.cam.yaw - dAng, this.cam.k); this.viewChanging = true; this.viewSettleT = 0.2; this.updateViewHud(); }
        // 双指上下 → 俯仰
        const dK = (mid[1] - this.pinchMidY) * 0.001;
        if (Math.abs(dK) > 0.003) { const nk = Math.max(0.3, Math.min(1, this.cam.k + dK)); this.cam.rotateAt(mid[0], mid[1], this.cam.yaw, nk); ($('pitch-slider') as HTMLInputElement).value = String(Math.round(nk * 100)); this.viewChanging = true; this.viewSettleT = 0.2; this.updateViewHud(); }
        this.pinchDist = dist; this.pinchAngle = ang; this.pinchMidY = mid[1];
      } else if (this.gesture === 'right') {
        if (Math.abs(dx) + Math.abs(dy) > 0) { this.cam.rotateAt(c.width / 2, c.height / 2, this.cam.yaw + dx * 0.004, Math.max(0.3, Math.min(1, this.cam.k + dy * 0.002))); ($('pitch-slider') as HTMLInputElement).value = String(Math.round(this.cam.k * 100)); this.viewChanging = true; this.viewSettleT = 0.2; this.updateViewHud(); }
      }
    });
    const end = (e: PointerEvent): void => {
      const p = this.pointers.get(e.pointerId);
      this.pointers.delete(e.pointerId);
      if (this.gesture === 'right' && e.button === 2) this.gesture = 'none';
      if (this.pointers.size === 0) {
        this.dragging = false; c.classList.remove('dragging');
        // 轻点：双击回到跟随
        // 轻点判定用事件时间戳（e.timeStamp）而不是处理时刻：主线程繁忙时 pointerup 可能比实际抬手晚几百毫秒才被处理，
        // 用处理时刻会把正常的轻点误判成长按
        if (p && p.moved < 6 && e.timeStamp - p.t < 300 && e.pointerType !== 'mouse') {
          const now = e.timeStamp;
          if (now - this.lastTapT < 350) { this.cam.follow = true; $('btn-follow').classList.add('active'); this.velX = 0; this.velY = 0; }
          this.lastTapT = now;
        }
        this.gesture = 'none';
      } else if (this.pointers.size === 1) {
        // 从双指回到单指：以剩余手指重新开始平移
        const [rest] = [...this.pointers.values()];
        this.gesture = 'pan'; this.velX = 0; this.velY = 0; rest.moved = 10;
      }
    };
    c.addEventListener('pointerup', end); c.addEventListener('pointercancel', end);
    c.addEventListener('wheel', (e) => { e.preventDefault(); this.setZoom(this.cam.S + (e.deltaY < 0 ? 1 : -1)); }, { passive: false });
  }

  // ----- 主循环 -----
  start(): void {
    this.lastT = performance.now();
    requestAnimationFrame((t) => this.frame(t));
    const prewarm = (): void => {
      this.renderer.prewarm(this.world, this.cam, this.war, 10);
      if (this.renderer.stats.pending === 0) $('loading').classList.add('done');
      setTimeout(prewarm, 16);
    };
    setTimeout(prewarm, 0);
    setTimeout(() => $('loading').classList.add('done'), 4000);
    if (window.matchMedia('(pointer: coarse)').matches) setTimeout(() => this.toast('单指拖动平移 · 双指缩放 / 扭转旋转 / 上下俯仰 · 双击回到跟随'), 4500);
  }

  /** 主循环：先登记下一帧，再执行本帧；单帧异常不会让画面停住 */
  private frame(t: number): void {
    requestAnimationFrame((tt) => this.frame(tt));
    try {
      this.step(t);
      this.frameErrors = 0;
    } catch (e) {
      if (++this.frameErrors <= 3) console.error(e);
    }
  }

  private frameErrors = 0;

  private step(t: number): void {
    const dt = Math.min(0.1, (t - this.lastT) / 1000);
    this.lastT = t;
    this.fps = this.fps * 0.9 + (dt > 0 ? 1 / dt : 60) * 0.1;
    // 手动驾驶输入（键盘 + 触控）
    if (this.mode === 'manual') {
      const left = this.keys.has('arrowleft') || this.keys.has('a');
      const right = this.keys.has('arrowright') || this.keys.has('d');
      const up = this.keys.has('arrowup') || this.keys.has('w') || this.touchThrottle;
      const down = this.keys.has('arrowdown') || this.keys.has('s') || this.touchBrake;
      const target = this.touchSteer !== 0 ? this.touchSteer * 1.0 : (right ? 1 : 0) - (left ? 1 : 0);
      const rate = target === 0 ? 3.5 : 2.2;
      this.manualSteer += Math.max(-rate * dt, Math.min(rate * dt, target - this.manualSteer));
      const accT = up ? 1 : down ? -1 : -0.12;
      this.manualAccel += Math.max(-4 * dt, Math.min(4 * dt, accT - this.manualAccel));
      this.sim.manualSteer = this.manualSteer; this.sim.manualAccel = this.manualAccel;
    }
    // 仿真推进
    // 连续驾驶：失误（碰撞 / 闯灯 / 被弹着）只闪红光并就地恢复，主车沿原来的路继续开，不跳回起点
    let flashT = -1;
    if (!this.paused) {
      this.acc += dt * this.speed;
      let steps = 0;
      const maxSteps = Math.ceil((this.speed * 0.05) / DT) + 2;
      while (this.acc >= DT && steps < maxSteps) {
        this.sim.step();
        this.acc -= DT;
        steps++;
        if (this.sim.stepCount % CONTROL_EVERY === 0) this.tracker.tick(this.sim);
        for (const e of this.sim.events) if (e.t > this.sim.time - 0.06 && (e.a === this.sim.ego.id || e.b === this.sim.ego.id) && (e.type === 'collision' || e.type === 'hitStatic' || e.type === 'redLight' || e.type === 'nearMiss')) {
          this.renderer.flashes.push({ t: e.t, x: e.x, y: e.y, color: e.type === 'nearMiss' ? '#f4d040' : '#ff5048' });
          if (e.type !== 'nearMiss') { flashT = e.t; this.toast(e.type === 'collision' ? '发生碰撞：就地恢复后继续行驶' : e.type === 'redLight' ? '闯红灯：就地恢复后继续行驶' : e.type === 'hitStatic' ? '撞到障碍物：就地恢复后继续行驶' : e.type); }
        }
        if (this.sim.done) { this.paused = true; $('btn-pause').textContent = '▶'; break; }
      }
    }
    if (flashT >= 0) this.damageFlash = Math.max(this.damageFlash, 0.8);
    // 雷达叠加：非策略模式 10 Hz 扫描
    if (this.mode !== 'policy' && t - this.lastLidar > 100) { this.sim.computeLidar(); this.lastLidar = t; }
    // 战争特效：爆炸 → 粒子 / 震屏 / 红闪
    if (this.war) {
      for (const ex of this.sim.explosions) {
        this.fx.addExplosion(ex.x, ex.y, this.sim.time);
        const d = Math.hypot(ex.x - this.sim.ego.x, ex.y - this.sim.ego.y);
        this.cam.shake = Math.max(this.cam.shake, Math.max(0, 14 - d * 0.25));
        if (d < 6) this.damageFlash = 1;
      }
      this.sim.explosions.length = 0;
      this.damageFlash = Math.max(0, this.damageFlash - dt * 1.6);
    }
    // 惯性平移
    if (!this.dragging && (Math.abs(this.velX) > 0.2 || Math.abs(this.velY) > 0.2)) {
      this.cam.panBy(this.velX, this.velY);
      this.velX *= 0.88; this.velY *= 0.88;
    }
    // 视角稳定计时
    if (this.viewSettleT > 0) { this.viewSettleT -= dt; if (this.viewSettleT <= 0) this.viewChanging = false; }
    // 相机
    const alpha = Math.min(1, this.acc / DT);
    const poses = this.poses(alpha);
    if (this.cam.follow) {
      const ego = poses[0];
      const k = 1 - Math.exp(-dt * 8);
      let tx = ego.x; let ty = ego.y;
      if (this.cam.mode === 'chase') {
        // 追尾：朝向随主车，主车位于屏幕下方
        const want = 5 * Math.PI / 4 - ego.heading;
        let dy = want - this.cam.yaw; dy = Math.atan2(Math.sin(dy), Math.cos(dy));
        const ky = 1 - Math.exp(-dt * 2.5);
        this.cam.yaw += dy * ky; this.cam.k = 0.42;
        const L = 0.12 * this.cam.h / (Math.SQRT2 * this.cam.S * this.cam.k);
        tx = ego.x + Math.cos(ego.heading) * L; ty = ego.y + Math.sin(ego.heading) * L;
      }
      this.cam.cx += (tx - this.cam.cx) * k; this.cam.cy += (ty - this.cam.cy) * k;
    }
    this.cam.begin();
    this.renderer.draw({ sim: this.sim, cam: this.cam, poses, flags: this.overlays, war: this.war, fx: this.fx, viewChanging: this.viewChanging, goal: this.war ? this.sim.checkpoint : null, shells: this.war ? this.sim.shells.map((s) => ({ x: s.x, y: s.y, frac: Math.max(0, Math.min(1, 1 - (s.tImpact - this.sim.time) / 1.7)) })) : [], damageFlash: this.damageFlash });
    if (this.war) this.fx.update(dt, this.cam, this.world, this.renderer.visibleChunks(this.cam), true);
    // HUD 10 Hz
    this.hudT += dt;
    if (this.hudT > 0.1) { this.hudT = 0; this.updateHud(); }
    if (this.toastT && performance.now() > this.toastT) { $('toast').classList.remove('show'); this.toastT = 0; }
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
    $('time').textContent = `${Math.floor(this.sim.time / 60)}:${String(Math.floor(this.sim.time % 60)).padStart(2, '0')}`;
    $('fps').textContent = String(Math.round(this.fps));
    $('city').textContent = `seed ${this.citySeed} · ${this.city.attempt} 次尝试`;
    const m = this.sim.metrics;
    $('metrics').textContent = `里程 ${(m.distance / 1000).toFixed(2)} km · 均速 ${this.sim.time > 1 ? (m.distance / this.sim.time * 3.6).toFixed(0) : 0} km/h · 失误 ${m.recoveries} · 险情 ${m.nearMisses} · 绘制 ${this.renderer.stats.drawCalls}`;
    $('trip').textContent = `${(m.distance / 1000).toFixed(2)} km · ${this.sim.time > 1 ? (m.distance / this.sim.time * 3.6).toFixed(0) : 0} km/h · 失误 ${m.recoveries}`;
    if (this.war) {
      const cp = this.sim.checkpoint;
      const d = cp ? Math.hypot(cp.x - ego.x, cp.y - ego.y) : 0;
      $('war-progress').textContent = `检查站 ${this.sim.checkpointIdx}/${this.sim.totalCheckpoints} · 已完成 ${this.sim.metrics.missions} 轮`;
      $('war-dist').textContent = cp ? `${Math.round(d)} m` : '—';
      $('war-shells').textContent = this.sim.shells.length > 0 ? '⚠ 弹着预警' : '';
      $('war-shells').classList.toggle('alert', this.sim.shells.length > 0);
      $('war-score').textContent = `${this.metricsScore()}`;
    }
  }

  private metricsScore(): number {
    return Math.round(this.sim.metrics.checkpoints * 100 - this.sim.metrics.shellHits * 50 - this.sim.metrics.egoCollisions * 20 + this.sim.metrics.distance * 0.1);
  }
}
