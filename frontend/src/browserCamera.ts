const WIDTH = 640;
const HEIGHT = 480;
const FRAME_MS = 33;
const MAX_WAITING = 3; // frames sent but not answered yet; more would only add delay

/** This device's camera, sent to the engine as JPEG frames. Used when the engine runs on another computer. */
export class BrowserCamera {
  private canvas = Object.assign(document.createElement("canvas"), { width: WIDTH, height: HEIGHT });
  private timer: number | undefined;
  private sent = 0;
  private answered = 0;
  private busy = false;

  private constructor(private video: HTMLVideoElement, private media: MediaStream) {}

  static async open(): Promise<BrowserCamera> {
    const media = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: WIDTH }, height: { ideal: HEIGHT }, frameRate: { ideal: 30 } },
    });
    const video = Object.assign(document.createElement("video"), { srcObject: media, muted: true, playsInline: true });
    await video.play();
    return new BrowserCamera(video, media);
  }

  get live(): boolean {
    return this.media.getVideoTracks().every((t) => t.readyState === "live");
  }

  sendTo(socket: WebSocket) {
    window.clearInterval(this.timer);
    this.sent = this.answered = 0;
    this.timer = window.setInterval(() => this.send(socket), FRAME_MS);
  }

  /** The engine has dealt with every frame up to this number. */
  answer(frame: number) {
    this.answered = frame;
  }

  private send(socket: WebSocket) {
    if (this.busy || socket.readyState !== WebSocket.OPEN || this.sent - this.answered >= MAX_WAITING) return;
    const { videoWidth: w, videoHeight: h } = this.video;
    // Cut the middle 4:3 part out of wide pictures: the seals were recorded in 4:3.
    const cw = Math.min(w, (h * WIDTH) / HEIGHT);
    const ch = Math.min(h, (w * HEIGHT) / WIDTH);
    this.canvas.getContext("2d")!.drawImage(this.video, (w - cw) / 2, (h - ch) / 2, cw, ch, 0, 0, WIDTH, HEIGHT);
    this.busy = true;
    this.canvas.toBlob((jpeg) => {
      this.busy = false;
      if (!jpeg || socket.readyState !== WebSocket.OPEN) return;
      socket.send(jpeg);
      this.sent += 1;
    }, "image/jpeg", 0.85);
  }

  close() {
    window.clearInterval(this.timer);
    this.media.getTracks().forEach((t) => t.stop());
  }
}
