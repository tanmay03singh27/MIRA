import { afterEach, describe, expect, it, vi } from "vitest";
import { api, ApiError } from "./api";
import { encodeWav, peaks } from "./audio";
import { EMOTIONS, smooth, topEmotion, type Probabilities } from "./emotions";
import { history, remember, toCsv } from "./history";

const only = (e: string) => Object.fromEntries(EMOTIONS.map((x) => [x, x === e ? 1 : 0])) as Probabilities;
const none = { uncertain: null, disagreement: null };
afterEach(() => vi.unstubAllGlobals());

describe("smoothing", () => {
  it("starts at the first reading, moves part of the way, and still sums to 1", () => {
    expect(smooth(null, only("sad"))).toEqual(only("sad"));
    const next = smooth(only("sad"), only("happy"), 0.4);
    expect(next.happy).toBeCloseTo(0.4);
    expect(topEmotion(next)).toBe("sad");
    expect(EMOTIONS.reduce((sum, e) => sum + next[e], 0)).toBeCloseTo(1);
  });
});

describe("WAV encoding", () => {
  it("writes a 16-bit mono header, clips loud samples and keeps the length", async () => {
    const blob = encodeWav(new Float32Array([0, 1, -1, 5]), 16_000);
    const bytes = await new Promise<ArrayBuffer>((resolve) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result as ArrayBuffer);
      reader.readAsArrayBuffer(blob);
    });
    const view = new DataView(bytes);
    expect(new TextDecoder().decode(bytes.slice(0, 4))).toBe("RIFF");
    expect([view.getUint16(22, true), view.getUint32(24, true), view.getUint16(34, true), view.getUint32(40, true)]).toEqual([1, 16_000, 16, 8]);
    expect([44, 46, 48, 50].map((i) => view.getInt16(i, true))).toEqual([0, 32767, -32767, 32767]);
  });
  it("finds waveform peaks", () => expect(peaks(new Float32Array([0, 0.5, -1, 0]), 2)).toEqual([0.5, 1]));
});

describe("history", () => {
  it("stores results and quotes CSV cells", () => {
    history.set([]);
    remember({ kind: "face", label: "sad", confidence: 0.5, probabilities: { sad: 0.5 }, emotions: null, note: 'a "quoted", note' });
    expect(JSON.parse(localStorage.getItem("mira.history") ?? "[]")).toHaveLength(1);
    const [header, row] = toCsv(history.get()).split("\r\n");
    expect(header).toContain('"p_sad"');
    expect(row).toContain('"a ""quoted"", note"');
  });
});

describe("API errors", () => {
  const reply = (status: number, body: string) => vi.stubGlobal("fetch", vi.fn(async () => new Response(body, { status })));
  it("keeps the server's code and message", async () => {
    reply(422, JSON.stringify({ code: "no_face", message: "No face was found." }));
    await expect(api.face(new Blob(), none)).rejects.toMatchObject({ code: "no_face", message: "No face was found." });
  });
  it("reports a stopped server as offline", async () => {
    reply(502, "");
    await expect(api.health()).rejects.toMatchObject({ code: "offline" });
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
    await expect(api.health()).rejects.toBeInstanceOf(ApiError);
  });
  it("never sends the user's file name", async () => {
    const send = vi.fn<typeof fetch>(async () => new Response("{}"));
    vi.stubGlobal("fetch", send);
    await api.voice(new File(["x"], "private name.wav"), none);
    const file = (send.mock.calls[0]?.[1]?.body as FormData).get("audio") as File;
    expect(file.name).toBe("audio");
  });
});
