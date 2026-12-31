// 入口：创建画布应用并启动主循环
import './ui/style.css';
import { App } from './ui/app.ts';

const canvas = document.getElementById('view') as HTMLCanvasElement;
const app = new App(canvas);
app.start();
// 便于调试 / 自动化：挂到 window
(window as unknown as { app: App }).app = app;
