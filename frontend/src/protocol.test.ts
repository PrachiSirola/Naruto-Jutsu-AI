import { expect, test } from "vitest";
import { progress, unpack } from "./protocol";

test("unpack splits a frame message into state and image", async () => {
  const json = new TextEncoder().encode(JSON.stringify({ label: "ox", mask_bytes: 1 }));
  const message = new Uint8Array(4 + json.length + 3);
  new DataView(message.buffer).setUint32(0, json.length);
  message.set(json, 4);
  message.set([1, 2, 3], 4 + json.length);

  const { state, jpeg, mask } = unpack(message.buffer);
  expect(state.label).toBe("ox");
  expect([...new Uint8Array(await jpeg.arrayBuffer())]).toEqual([2, 3]);
  expect([...new Uint8Array(await mask!.arrayBuffer())]).toEqual([1]);
});

test("progress counts only a matching beginning", () => {
  const recipe = ["ox", "hare", "tiger"];
  expect(progress(recipe, [])).toBe(0);
  expect(progress(recipe, ["ox", "hare"])).toBe(2);
  expect(progress(recipe, ["hare"])).toBe(0);
  expect(progress(["ox"], ["ox", "hare"])).toBe(0);
});
