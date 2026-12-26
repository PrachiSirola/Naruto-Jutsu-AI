export type EngineEvent = {
  id: number;
  kind: "seal" | "jutsu" | "cooldown" | "reset" | "resume";
  name: string;
  confidence: number;
};

export type EngineState = {
  frame: number; // camera frames the engine has received so far
  label: string;
  confidence: number;
  held: string | null;
  hands: number;
  buffer: string[];
  cast: { id: string; n: number; age: number; length: number } | null; // effect now playing
  points: [number, number][][]; // per hand: 21 points as fractions of the image
  seals: string[]; // what the loaded model can recognise
  mask_bytes: number;
  fps: number;
  model: number;
  events: EngineEvent[];
};

export type Jutsu = { id: string; name: string; sequence: string[] };

/** One message per frame: 4-byte big-endian JSON length, JSON, person mask, camera JPEG. */
export function unpack(data: ArrayBuffer): { state: EngineState; jpeg: Blob; mask: Blob | null } {
  const length = new DataView(data).getUint32(0);
  const json = new TextDecoder().decode(new Uint8Array(data, 4, length));
  const state: EngineState = JSON.parse(json);
  const image = 4 + length + state.mask_bytes;
  const type = "image/jpeg";
  return {
    state,
    jpeg: new Blob([new Uint8Array(data, image)], { type }),
    mask: state.mask_bytes ? new Blob([new Uint8Array(data, 4 + length, state.mask_bytes)], { type }) : null,
  };
}

/** How many leading seals of a recipe are already in the engine's buffer. */
export function progress(sequence: string[], buffer: string[]): number {
  const fits = buffer.length <= sequence.length && buffer.every((seal, i) => seal === sequence[i]);
  return fits ? buffer.length : 0;
}
