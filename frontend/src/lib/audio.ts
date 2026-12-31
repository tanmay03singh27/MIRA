export const TARGET_RATE = 16_000;

/** 16-bit mono WAV. Browsers record WebM/Opus or MP4, which the server does not accept. */
export function encodeWav(samples: Float32Array, rate: number): Blob {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const text = (at: number, value: string) => [...value].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  text(8, "WAVEfmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // one channel
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, "data");
  view.setUint32(40, samples.length * 2, true);
  samples.forEach((s, i) => view.setInt16(44 + i * 2, Math.round(Math.max(-1, Math.min(1, s)) * 32767), true));
  return new Blob([view], { type: "audio/wav" });
}

export async function decode(blob: Blob): Promise<AudioBuffer> {
  const context = new AudioContext();
  try {
    return await context.decodeAudioData(await blob.arrayBuffer());
  } finally {
    void context.close();
  }
}

/** Any recording the browser can play -> 16 kHz mono WAV. */
export async function toWav16k(blob: Blob): Promise<Blob> {
  const buffer = await decode(blob);
  const offline = new OfflineAudioContext(1, Math.max(1, Math.round(buffer.duration * TARGET_RATE)), TARGET_RATE);
  const source = offline.createBufferSource();
  source.buffer = buffer;
  source.connect(offline.destination); // mixes down to one channel
  source.start();
  return encodeWav((await offline.startRendering()).getChannelData(0), TARGET_RATE);
}

export function peaks(samples: Float32Array, count: number): number[] {
  const size = Math.max(1, samples.length / count);
  const result = Array.from({ length: count }, (_, i) => {
    let max = 0;
    for (let j = Math.floor(i * size); j < Math.min(samples.length, Math.floor((i + 1) * size)); j++) max = Math.max(max, Math.abs(samples[j] ?? 0));
    return max;
  });
  const top = Math.max(...result, 1e-6);
  return result.map((p) => p / top);
}
