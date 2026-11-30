// Webcam -> /ws/scan. One frame in flight at a time: the next frame is sent when
// the server's reply arrives, so the loop runs as fast as the server can go.
import type { FrameMsg, SettingsMsg } from "./types";

export interface ScannerEvents {
  frame(m: FrameMsg): void;
  settings(m: SettingsMsg): void;
  connection(ok: boolean): void;
  camera(ok: boolean, error?: string): void;
}

export class Scanner {
  private ws: WebSocket | null = null;
  private busy = false;
  private grab = document.createElement("canvas");
  private gctx = this.grab.getContext("2d")!;
  private pending: object[] = [];
  connected = false;

  constructor(private video: HTMLVideoElement, private on: ScannerEvents, private quality = 0.85) {}

  async start() {
    this.connect();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: false,
      });
      this.video.srcObject = stream;
      await this.video.play();
      this.grab.width = this.video.videoWidth;
      this.grab.height = this.video.videoHeight;
      this.on.camera(true);
      this.pump();
    } catch (e) {
      this.on.camera(false, String(e));
    }
  }

  /** Settings for the server session (queued until connected). */
  send(obj: object) {
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(obj));
    else this.pending.push(obj);
  }

  private connect() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = (this.ws = new WebSocket(`${proto}://${location.host}/ws/scan`));
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      this.connected = true;
      this.on.connection(true);
      for (const p of this.pending.splice(0)) ws.send(JSON.stringify(p));
      this.busy = false;
      this.pump();
    };
    ws.onclose = () => {
      this.connected = false;
      this.on.connection(false);
      setTimeout(() => this.connect(), 1000);
    };
    ws.onmessage = (e) => {
      const m = JSON.parse(e.data);
      if (m.type === "settings") { this.on.settings(m); return; }
      if (m.type === "frame") this.on.frame(m);
      else if (m.type === "error") console.warn("scan:", m.message);
      this.busy = false;
      requestAnimationFrame(() => this.pump());
    };
  }

  private pump() {
    const ws = this.ws;
    if (this.busy || ws?.readyState !== WebSocket.OPEN || !this.video.videoWidth) return;
    this.busy = true;
    this.gctx.drawImage(this.video, 0, 0, this.grab.width, this.grab.height);
    this.grab.toBlob(
      (b) => {
        if (!b || ws.readyState !== WebSocket.OPEN) { this.busy = false; return; }
        b.arrayBuffer().then((buf) => ws.send(buf));
      },
      "image/jpeg",
      this.quality,
    );
  }
}

/** Draw the detected card outline over a video shown with object-fit: cover. */
export function drawOutline(canvas: HTMLCanvasElement, video: HTMLVideoElement, m: FrameMsg | null) {
  const r = canvas.getBoundingClientRect();
  const dpr = devicePixelRatio || 1;
  if (canvas.width !== Math.round(r.width * dpr) || canvas.height !== Math.round(r.height * dpr)) {
    canvas.width = Math.round(r.width * dpr);
    canvas.height = Math.round(r.height * dpr);
  }
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, r.width, r.height);
  const c = m?.detection?.corners;
  if (!c || !video.videoWidth) return;
  const [fw, fh] = m!.frame_size;
  const s = Math.max(r.width / fw, r.height / fh); // cover
  const ox = (r.width - fw * s) / 2, oy = (r.height - fh * s) / 2;
  const locked = m!.state === "locked";
  ctx.lineWidth = 3;
  ctx.lineJoin = "round";
  ctx.strokeStyle = locked ? "#7bd88f" : "#ffb000";
  ctx.shadowColor = "rgba(0,0,0,.6)";
  ctx.shadowBlur = 6;
  ctx.beginPath();
  c.forEach(([x, y], i) => (i ? ctx.lineTo(ox + x * s, oy + y * s) : ctx.moveTo(ox + x * s, oy + y * s)));
  ctx.closePath();
  ctx.stroke();
  if (!locked && m!.steady > 0) {
    // progress towards a lock along the top edge
    const [a, b] = [c[0], c[1]];
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.moveTo(ox + a[0] * s, oy + a[1] * s);
    ctx.lineTo(ox + (a[0] + (b[0] - a[0]) * m!.steady) * s, oy + (a[1] + (b[1] - a[1]) * m!.steady) * s);
    ctx.stroke();
  }
}
