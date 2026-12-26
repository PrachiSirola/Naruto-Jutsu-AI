import { useEffect, useRef, useState, type RefObject } from "react";
import { BrowserCamera } from "./browserCamera";
import { Renderer } from "./effects/renderer";
import { unpack, type EngineEvent, type EngineState } from "./protocol";

const RETRY_MS = 2000;
// `run_server.py --lan` is the only HTTPS mode. There each device uses its own camera; otherwise the engine opens it.
const OWN_CAMERA = location.protocol === "https:";

function cameraProblem(e: unknown): string {
  switch ((e as Error).name) {
    case "NotAllowedError": return "Camera access is blocked. Allow the camera for this page in the browser.";
    case "NotFoundError": return "No camera was found on this device.";
    case "NotReadableError": return "The camera is in use by another program.";
    default: return `The camera did not start: ${(e as Error).message}`;
  }
}

export type Engine = {
  status: "connecting" | "live" | "lost";
  problem: string | null;
  state: EngineState | null;
  notice: EngineEvent | null; // latest event worth telling the user about
};

/** Connect to the engine, draw its frames on the canvas, and reconnect when it goes away. */
export function useEngine(canvas: RefObject<HTMLCanvasElement | null>): Engine & { preview: (id: string) => void } {
  const [engine, setEngine] = useState<Engine>({
    status: "connecting", problem: null, state: null, notice: null,
  });
  const drawing = useRef(false);
  const link = useRef<WebSocket | null>(null);

  useEffect(() => {
    let socket: WebSocket | undefined;
    let camera: BrowserCamera | null = null;
    let retry: number | undefined;
    let closed = false;

    let renderer: Renderer | null = null;
    try {
      renderer = new Renderer(canvas.current!);
    } catch (e) {
      console.error(e);
      setEngine({ status: "lost", problem: (e as Error).message, state: null, notice: null });
      return;
    }

    async function draw(state: EngineState, jpeg: Blob, mask: Blob | null) {
      if (drawing.current) return; // still busy with the previous frame: skip this one
      drawing.current = true;
      try {
        const flip = { imageOrientation: "flipY" } as const;
        const [image, person] = await Promise.all([
          createImageBitmap(jpeg, flip), mask && createImageBitmap(mask, flip),
        ]);
        if (!closed) renderer!.frame(state, image, person);
        image.close();
        person?.close();
      } catch (e) {
        console.warn("Skipped a frame", e); // the next one arrives in about 40 ms
      } finally {
        drawing.current = false;
      }
    }

    async function connect() {
      let problem: string | null = null;
      if (OWN_CAMERA && !camera?.live) {
        camera?.close();
        camera = null;
        try {
          const opened = await BrowserCamera.open();
          if (closed) return opened.close();
          camera = opened;
        } catch (e) {
          if (closed) return;
          console.error(e);
          setEngine({ status: "lost", problem: cameraProblem(e), state: null, notice: null });
          retry = window.setTimeout(connect, RETRY_MS);
          return;
        }
      }
      // location.search carries the key that --lan mode asks for.
      const scheme = location.protocol === "https:" ? "wss" : "ws";
      socket = link.current = new WebSocket(`${scheme}://${location.host}/ws/stream${location.search}`);
      socket.binaryType = "arraybuffer";
      camera?.sendTo(socket);
      socket.onmessage = ({ data }) => {
        if (typeof data === "string") {
          problem = JSON.parse(data).error;
          return;
        }
        const { state, jpeg, mask } = unpack(data);
        camera?.answer(state.frame);
        void draw(state, jpeg, mask);
        const notice = state.events.filter((e) => e.kind !== "resume").at(-1);
        setEngine((old) => ({ status: "live", problem: null, state, notice: notice ?? old.notice }));
      };
      socket.onclose = () => {
        if (closed) return;
        setEngine({ status: "lost", problem, state: null, notice: null });
        retry = window.setTimeout(connect, RETRY_MS);
      };
    }

    void connect();
    return () => {
      closed = true;
      window.clearTimeout(retry);
      socket?.close();
      camera?.close();
      renderer.dispose();
    };
  }, [canvas]);

  const preview = (id: string) => {
    if (link.current?.readyState === WebSocket.OPEN) link.current.send(JSON.stringify({ preview: id }));
  };
  return { ...engine, preview };
}
