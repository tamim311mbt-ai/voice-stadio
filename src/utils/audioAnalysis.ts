export interface SpeechInterval {
  startMs: number;
  endMs: number;
}

export interface DecodedAudioMetrics {
  durationSec: number;
  durationMs: number;
  sampleRate: number;
  firstSpeechMs: number;
  lastSpeechMs: number;
  waveformPeaks: number[];
  speechIntervals: SpeechInterval[];
}

function getAudioContextConstructor(): typeof AudioContext | null {
  if (typeof window === "undefined") return null;
  const w = window as unknown as {
    AudioContext?: typeof AudioContext;
    webkitAudioContext?: typeof AudioContext;
  };
  return w.AudioContext || w.webkitAudioContext || null;
}

export function analyzeFloatSamples(
  samples: Float32Array,
  sampleRate: number,
  exactDurationSec: number
): DecodedAudioMetrics {
  const durationSec = Math.max(0.2, exactDurationSec);
  const durationMs = Math.max(200, Math.round(durationSec * 1000));
  const totalSamples = samples.length;

  const barCount = 96;
  const waveformPeaks: number[] = [];
  if (totalSamples === 0) {
    for (let i = 0; i < barCount; i++) waveformPeaks.push(0.1);
    return {
      durationSec,
      durationMs,
      sampleRate,
      firstSpeechMs: 0,
      lastSpeechMs: durationMs,
      waveformPeaks,
      speechIntervals: [{ startMs: 0, endMs: durationMs }],
    };
  }

  const samplesPerBar = Math.max(1, Math.floor(totalSamples / barCount));
  const rawPeaks: number[] = [];
  for (let i = 0; i < barCount; i++) {
    const startSample = i * samplesPerBar;
    const endSample = Math.min(totalSamples, startSample + samplesPerBar);
    let maxAmp = 0;
    const step = Math.max(1, Math.floor((endSample - startSample) / 64));
    for (let s = startSample; s < endSample; s += step) {
      const amp = Math.abs(samples[s]);
      if (amp > maxAmp) maxAmp = amp;
    }
    rawPeaks.push(maxAmp);
  }
  const peakMax = Math.max(...rawPeaks, 0.05);
  for (const v of rawPeaks) {
    waveformPeaks.push(Number(Math.max(0.08, Math.min(1, v / peakMax)).toFixed(3)));
  }

  // 10ms RMS frames for accurate speech onset, pause gaps, and tail detection
  const frameMs = 10;
  const frameSamples = Math.max(1, Math.floor((sampleRate * frameMs) / 1000));
  const rmsFrames: number[] = [];

  for (let start = 0; start < totalSamples; start += frameSamples) {
    const end = Math.min(totalSamples, start + frameSamples);
    let sumSq = 0;
    const count = end - start;
    for (let s = start; s < end; s++) {
      const v = samples[s];
      sumSq += v * v;
    }
    rmsFrames.push(count > 0 ? Math.sqrt(sumSq / count) : 0);
  }

  const maxRms = Math.max(...rmsFrames, 0.01);
  // Estimate quiet noise floor from lowest 15% of frames
  const sortedRms = [...rmsFrames].sort((a, b) => a - b);
  const noiseFloor = sortedRms[Math.floor(sortedRms.length * 0.15)] ?? 0;
  const speechThreshold = Math.max(0.008, noiseFloor * 3.0, maxRms * 0.035);

  const rawIntervals: SpeechInterval[] = [];
  let inSpeech = false;
  let speechStartFrame = 0;
  let silentFrames = 0;
  // Detect pauses >= 120ms so phrase breaks are clearly visible to Gemini
  const minSilenceFrames = 12;

  for (let i = 0; i < rmsFrames.length; i++) {
    const active = rmsFrames[i] > speechThreshold;
    if (active) {
      if (!inSpeech) {
        inSpeech = true;
        speechStartFrame = i;
      }
      silentFrames = 0;
    } else if (inSpeech) {
      silentFrames++;
      if (silentFrames >= minSilenceFrames) {
        const endFrame = i - silentFrames + 1;
        rawIntervals.push({
          startMs: Math.max(0, speechStartFrame * frameMs - 20),
          endMs: Math.min(durationMs, Math.max((speechStartFrame + 1) * frameMs, endFrame * frameMs + 40)),
        });
        inSpeech = false;
        silentFrames = 0;
      }
    }
  }

  if (inSpeech) {
    rawIntervals.push({
      startMs: Math.max(0, speechStartFrame * frameMs - 20),
      endMs: durationMs,
    });
  }

  // Also scan exact first and last active frame for tight start/end boundaries
  let firstActiveFrame = -1;
  let lastActiveFrame = -1;
  for (let i = 0; i < rmsFrames.length; i++) {
    if (rmsFrames[i] > speechThreshold) {
      if (firstActiveFrame === -1) firstActiveFrame = i;
      lastActiveFrame = i;
    }
  }

  const firstSpeechMs =
    firstActiveFrame >= 0 ? Math.max(0, firstActiveFrame * frameMs - 20) : 0;
  const lastSpeechMs =
    lastActiveFrame >= 0
      ? Math.min(durationMs, (lastActiveFrame + 1) * frameMs + 50)
      : durationMs;

  const speechIntervals = rawIntervals
    .filter((iv) => iv.endMs - iv.startMs >= 140)
    .map((iv) => ({
      startMs: Math.max(0, Math.min(durationMs, iv.startMs)),
      endMs: Math.max(0, Math.min(durationMs, iv.endMs)),
    }));

  return {
    durationSec,
    durationMs,
    sampleRate,
    firstSpeechMs,
    lastSpeechMs: Math.max(firstSpeechMs + 200, lastSpeechMs),
    waveformPeaks,
    speechIntervals:
      speechIntervals.length > 0
        ? speechIntervals
        : [{ startMs: firstSpeechMs, endMs: Math.max(firstSpeechMs + 200, lastSpeechMs) }],
  };
}

export async function decodeAudioBlobWithWebAudio(
  audioBlob: Blob
): Promise<DecodedAudioMetrics> {
  const Ctx = getAudioContextConstructor();
  if (!Ctx) {
    throw new Error("Web Audio API (AudioContext) is not supported in this browser.");
  }

  const arrayBuffer = await audioBlob.arrayBuffer();
  const ctx = new Ctx();
  try {
    const audioBuffer = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const channelData = audioBuffer.getChannelData(0);
    return analyzeFloatSamples(
      channelData,
      audioBuffer.sampleRate,
      audioBuffer.duration
    );
  } finally {
    await ctx.close().catch(() => {});
  }
}
