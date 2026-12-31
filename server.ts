import "dotenv/config";
import crypto from "crypto";
import express from "express";
import path from "path";
import { fileURLToPath } from "url";
import { GoogleGenAI } from "@google/genai";
import {
  buildAudioSyncedSrtPrompt,
  buildProportionalFallbackCues,
  normalizeAndAlignCues,
  serializeCuesToSrt,
  type RawAlignedCueInput,
} from "./src/utils/srtFormat";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const IS_PRODUCTION = process.env.NODE_ENV === "production";

// Strictly locked models & Charon investigative documentary narrator style
const TTS_MODEL = "gemini-2.5-flash-preview-tts";
const PRIMARY_SRT_MODEL = "gemini-2.5-flash";
const FALLBACK_SRT_MODEL = "gemini-3.5-flash-lite";
const CHARON_VOICE_NAME = "Charon";
const CHARON_LANGUAGE_CODE = "bn-BD";
const CHARON_STYLE_PROMPT_PREFIX =
  "Speak in pure, authentic Bangladeshi Standard Bengali (প্রমিত বাংলা) with a natural Dhaka pronunciation. Strictly avoid any Kolkata/West Bengal accent, Indian Bengali intonation, or Western/English phonetic accent. Pronounce every Bengali vowel, consonant, and conjunct (যুক্তবর্ণ) clearly and natively like an educated Bangladeshi documentary host. Use a deep bass male voice, speaking like a serious, analytical, investigative documentary narrator (like Decode Bangla) with measured, authoritative pacing and deliberate pauses at dari (।), commas, and paragraph breaks:\n\n";

interface ParsedPcm {
  sampleRate: number;
  channels: number;
  bitsPerSample: number;
  pcmData: Buffer;
}

interface SpeechInterval {
  startMs: number;
  endMs: number;
}

interface RawCue {
  startMs?: unknown;
  endMs?: unknown;
  text?: unknown;
}

interface NormalizedCue {
  index: number;
  startMs: number;
  endMs: number;
  text: string;
}

interface StudioJob {
  jobId: string;
  status: "synthesizing" | "aligning" | "completed" | "failed";
  progressMessage: string;
  createdAt: number;
  synthesis?: {
    audioBase64: string;
    mimeType: string;
    sampleRate: number;
    channels: number;
    ttsModel: string;
  };
  alignment?: {
    cues: NormalizedCue[];
    srt: string;
    captionModel: string;
  };
  result?: {
    audioBase64: string;
    mimeType: string;
    sampleRate: number;
    channels: number;
    durationMs: number;
    waveformPeaks: number[];
    cues: NormalizedCue[];
    srt: string;
    ttsModel: string;
    captionModel: string;
  };
  error?: string;
}

const jobs = new Map<string, StudioJob>();

// Periodically prune jobs older than 15 minutes
setInterval(() => {
  const cutoff = Date.now() - 15 * 60 * 1000;
  for (const [id, job] of jobs.entries()) {
    if (job.createdAt < cutoff) {
      jobs.delete(id);
    }
  }
}, 5 * 60 * 1000).unref();

function extractExactErrorMessage(error: unknown): string {
  const raw = error instanceof Error ? error.message : String(error);
  const trimmed = raw.trim();

  // Try parsing JSON payloads embedded in SDK error strings
  const jsonStart = trimmed.indexOf("{");
  if (jsonStart !== -1) {
    try {
      const parsed = JSON.parse(trimmed.slice(jsonStart)) as {
        error?: { code?: number; message?: string; status?: string };
        message?: string;
      };
      if (parsed.error?.message) {
        const codePart = parsed.error.code ? `${parsed.error.code} ` : "";
        const statusPart = parsed.error.status ? ` (${parsed.error.status})` : "";
        return `${codePart}${parsed.error.message}${statusPart}`;
      }
      if (parsed.message) {
        return parsed.message;
      }
    } catch {
      // Fall through to raw message
    }
  }

  return trimmed || "Unknown Gemini API error.";
}

function parseSampleRateFromMimeType(mimeType?: string): number {
  if (!mimeType) return 24000;
  const match = /rate=(\d+)/i.exec(mimeType);
  if (match) {
    const rate = Number(match[1]);
    if (Number.isFinite(rate) && rate >= 8000 && rate <= 96000) {
      return rate;
    }
  }
  return 24000;
}

function parseAudioBuffer(audioBuffer: Buffer, mimeType?: string): ParsedPcm {
  if (
    audioBuffer.length >= 44 &&
    audioBuffer.toString("ascii", 0, 4) === "RIFF" &&
    audioBuffer.toString("ascii", 8, 12) === "WAVE"
  ) {
    let offset = 12;
    let sampleRate = 24000;
    let channels = 1;
    let bitsPerSample = 16;
    let pcmData: Buffer = audioBuffer.subarray(44);

    while (offset + 8 <= audioBuffer.length) {
      const chunkId = audioBuffer.toString("ascii", offset, offset + 4);
      const chunkSize = audioBuffer.readUInt32LE(offset + 4);
      const chunkStart = offset + 8;

      if (chunkId === "fmt " && chunkStart + 16 <= audioBuffer.length) {
        channels = audioBuffer.readUInt16LE(chunkStart + 2);
        sampleRate = audioBuffer.readUInt32LE(chunkStart + 4);
        bitsPerSample = audioBuffer.readUInt16LE(chunkStart + 14);
      } else if (chunkId === "data") {
        const end = Math.min(chunkStart + chunkSize, audioBuffer.length);
        pcmData = audioBuffer.subarray(chunkStart, end);
        break;
      }

      offset = chunkStart + chunkSize + (chunkSize % 2);
    }

    return { sampleRate, channels, bitsPerSample, pcmData };
  }

  // gemini-2.5-flash-preview-tts returns raw L16 PCM (audio/L16;codec=pcm;rate=24000)
  return {
    sampleRate: parseSampleRateFromMimeType(mimeType),
    channels: 1,
    bitsPerSample: 16,
    pcmData: audioBuffer,
  };
}

function buildWavBuffer(
  pcmData: Buffer,
  sampleRate: number,
  channels: number,
  bitsPerSample: number
): Buffer {
  const header = Buffer.alloc(44);
  const byteRate = (sampleRate * channels * bitsPerSample) / 8;
  const blockAlign = (channels * bitsPerSample) / 8;

  header.write("RIFF", 0, "ascii");
  header.writeUInt32LE(36 + pcmData.length, 4);
  header.write("WAVE", 8, "ascii");
  header.write("fmt ", 12, "ascii");
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(channels, 22);
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(byteRate, 28);
  header.writeUInt16LE(blockAlign, 32);
  header.writeUInt16LE(bitsPerSample, 34);
  header.write("data", 36, "ascii");
  header.writeUInt32LE(pcmData.length, 40);

  return Buffer.concat([header, pcmData]);
}

function splitScriptIntoChunks(script: string, maxChunkLength = 2400): string[] {
  const cleaned = script.replace(/\r\n/g, "\n").trim();
  if (cleaned.length <= maxChunkLength) {
    return [cleaned];
  }

  const paragraphs = cleaned
    .split(/\n+/)
    .map((p) => p.trim())
    .filter(Boolean);

  const chunks: string[] = [];
  let current = "";

  for (const paragraph of paragraphs) {
    if (paragraph.length > maxChunkLength) {
      if (current) {
        chunks.push(current.trim());
        current = "";
      }
      const sentences = paragraph.split(/(?<=[।?!.])\s+/);
      for (const sentence of sentences) {
        if ((current + " " + sentence).trim().length > maxChunkLength && current) {
          chunks.push(current.trim());
          current = sentence;
        } else {
          current = current ? `${current} ${sentence}` : sentence;
        }
      }
    } else if ((current + "\n" + paragraph).trim().length > maxChunkLength && current) {
      chunks.push(current.trim());
      current = paragraph;
    } else {
      current = current ? `${current}\n${paragraph}` : paragraph;
    }
  }

  if (current.trim()) {
    chunks.push(current.trim());
  }

  return chunks;
}

function computeWaveformPeaks(pcmData: Buffer, barCount = 96): number[] {
  const totalSamples = Math.floor(pcmData.length / 2);
  if (totalSamples === 0) {
    return Array.from({ length: barCount }, () => 0.1);
  }

  const samplesPerBar = Math.max(1, Math.floor(totalSamples / barCount));
  const rawPeaks: number[] = [];

  for (let i = 0; i < barCount; i++) {
    const startSample = i * samplesPerBar;
    const endSample = Math.min(totalSamples, startSample + samplesPerBar);
    let maxAmp = 0;
    const step = Math.max(1, Math.floor((endSample - startSample) / 64));

    for (let s = startSample; s < endSample; s += step) {
      const sample = Math.abs(pcmData.readInt16LE(s * 2)) / 32768;
      if (sample > maxAmp) {
        maxAmp = sample;
      }
    }
    rawPeaks.push(maxAmp);
  }

  const peakMax = Math.max(...rawPeaks, 0.05);
  return rawPeaks.map((v) => Number(Math.max(0.08, Math.min(1, v / peakMax)).toFixed(3)));
}

function detectSpeechIntervals(
  pcmData: Buffer,
  sampleRate: number,
  channels: number
): SpeechInterval[] {
  const totalSamples = Math.floor(pcmData.length / (2 * channels));
  if (totalSamples === 0) return [];

  const windowSamples = Math.max(1, Math.floor((sampleRate * 20) / 1000));
  const rmsValues: number[] = [];

  for (let start = 0; start < totalSamples; start += windowSamples) {
    const end = Math.min(totalSamples, start + windowSamples);
    let sumSq = 0;
    let count = 0;
    for (let s = start; s < end; s++) {
      const val = pcmData.readInt16LE(s * 2 * channels) / 32768;
      sumSq += val * val;
      count++;
    }
    rmsValues.push(count > 0 ? Math.sqrt(sumSq / count) : 0);
  }

  const maxRms = Math.max(...rmsValues, 0.01);
  const silenceThreshold = Math.max(0.006, maxRms * 0.045);

  const rawIntervals: SpeechInterval[] = [];
  let inSpeech = false;
  let speechStartIdx = 0;
  let silentFrames = 0;
  const minSilenceFrames = 9; // ~180ms pause

  for (let i = 0; i < rmsValues.length; i++) {
    const isActive = rmsValues[i] > silenceThreshold;
    if (isActive) {
      if (!inSpeech) {
        inSpeech = true;
        speechStartIdx = i;
      }
      silentFrames = 0;
    } else if (inSpeech) {
      silentFrames++;
      if (silentFrames >= minSilenceFrames) {
        const endIdx = i - silentFrames + 1;
        rawIntervals.push({
          startMs: speechStartIdx * 20,
          endMs: Math.max((speechStartIdx + 1) * 20, endIdx * 20),
        });
        inSpeech = false;
        silentFrames = 0;
      }
    }
  }

  if (inSpeech) {
    rawIntervals.push({
      startMs: speechStartIdx * 20,
      endMs: Math.round((totalSamples / sampleRate) * 1000),
    });
  }

  return rawIntervals.filter((seg) => seg.endMs - seg.startMs >= 160);
}

async function synthesizeTtsChunk(
  text: string,
  client: GoogleGenAI
): Promise<ParsedPcm> {
  const response = await client.models.generateContent({
    model: TTS_MODEL,
    contents: [
      {
        parts: [
          {
            text: `${CHARON_STYLE_PROMPT_PREFIX}${text}`,
          },
        ],
      },
    ],
    config: {
      responseModalities: ["AUDIO"],
      speechConfig: {
        languageCode: CHARON_LANGUAGE_CODE,
        voiceConfig: {
          prebuiltVoiceConfig: {
            voiceName: CHARON_VOICE_NAME,
          },
        },
      },
    },
  });

  const parts = response.candidates?.[0]?.content?.parts ?? [];
  const audioPart = parts.find((p) => p.inlineData?.data);
  const inlineData = audioPart?.inlineData;

  if (!inlineData?.data) {
    throw new Error(
      `Gemini TTS (${TTS_MODEL}) returned no audio data. Finish reason: ${
        response.candidates?.[0]?.finishReason ?? "unknown"
      }`
    );
  }

  const rawBuffer = Buffer.from(inlineData.data, "base64");
  return parseAudioBuffer(rawBuffer, inlineData.mimeType);
}

function downsampleWavForAlignment(wavBuffer: Buffer): Buffer {
  const parsed = parseAudioBuffer(wavBuffer, "audio/wav");
  const totalSamples = Math.floor(parsed.pcmData.length / (2 * parsed.channels));
  if (totalSamples === 0) return wavBuffer;

  const downsampledCount = Math.floor(totalSamples / 2);
  const outPcm = Buffer.alloc(downsampledCount * 2);
  for (let i = 0; i < downsampledCount; i++) {
    const sample = parsed.pcmData.readInt16LE(i * 2 * 2 * parsed.channels);
    outPcm.writeInt16LE(sample, i * 2);
  }
  return buildWavBuffer(outPcm, Math.round(parsed.sampleRate / 2), 1, 16);
}

async function callSrtModel(
  model: string,
  script: string,
  wavBuffer: Buffer,
  exactDurationMs: number,
  exactDurationSec: number,
  firstSpeechMs: number,
  lastSpeechMs: number,
  speechIntervals: SpeechInterval[],
  client: GoogleGenAI
): Promise<NormalizedCue[]> {
  // Always send the actual generated audio blob (downsample only if > 14MB so long scripts stay inline)
  const audioForAlignment =
    wavBuffer.length > 14 * 1024 * 1024
      ? downsampleWavForAlignment(wavBuffer)
      : wavBuffer;

  const prompt = buildAudioSyncedSrtPrompt({
    script,
    exactDurationMs,
    exactDurationSec,
    firstSpeechMs,
    lastSpeechMs,
    speechIntervals,
  });

  const interaction = await client.interactions.create({
    model,
    input: [
      {
        type: "audio",
        mime_type: "audio/wav",
        data: audioForAlignment.toString("base64"),
      },
      {
        type: "text",
        text: prompt,
      },
    ],
    system_instruction:
      "You listen to spoken Bengali audio and output drift-free, millisecond-accurate forced-aligned 3-to-5-word subtitle cues in strict HH:MM:SS,mmm SRT format using exact Shuddho Bangla spelling from the reference script.",
    store: false,
    response_format: {
      type: "text",
      mime_type: "application/json",
      schema: {
        type: "object",
        properties: {
          cues: {
            type: "array",
            items: {
              type: "object",
              properties: {
                startTime: {
                  type: "string",
                  description: "Strict valid SRT start timestamp formatted as HH:MM:SS,mmm",
                },
                endTime: {
                  type: "string",
                  description: "Strict valid SRT end timestamp formatted as HH:MM:SS,mmm",
                },
                text: {
                  type: "string",
                  description: "Short 3-to-5-word exact Shuddho Bangla phrase",
                },
              },
              required: ["startTime", "endTime", "text"],
            },
          },
        },
        required: ["cues"],
      },
    },
  });

  const rawText = interaction.output_text?.trim();
  if (!rawText) {
    return buildProportionalFallbackCues(
      script,
      exactDurationMs,
      speechIntervals,
      firstSpeechMs,
      lastSpeechMs
    );
  }

  const parsed = JSON.parse(rawText) as { cues?: RawAlignedCueInput[] };
  const normalized = normalizeAndAlignCues(
    parsed.cues ?? [],
    exactDurationMs,
    firstSpeechMs,
    lastSpeechMs
  );
  if (normalized.length === 0) {
    return buildProportionalFallbackCues(
      script,
      exactDurationMs,
      speechIntervals,
      firstSpeechMs,
      lastSpeechMs
    );
  }
  return normalized;
}

async function generateAlignedSubtitles(
  script: string,
  wavBuffer: Buffer,
  exactDurationMs: number,
  exactDurationSec: number,
  firstSpeechMs: number,
  lastSpeechMs: number,
  speechIntervals: SpeechInterval[],
  client: GoogleGenAI
): Promise<{ cues: NormalizedCue[]; captionModel: string }> {
  try {
    const cues = await callSrtModel(
      PRIMARY_SRT_MODEL,
      script,
      wavBuffer,
      exactDurationMs,
      exactDurationSec,
      firstSpeechMs,
      lastSpeechMs,
      speechIntervals,
      client
    );
    return { cues, captionModel: PRIMARY_SRT_MODEL };
  } catch (err: unknown) {
    const msg = extractExactErrorMessage(err);
    const isModelUnavailable =
      msg.includes("404") ||
      msg.toLowerCase().includes("no longer available") ||
      msg.toLowerCase().includes("not_found");

    if (isModelUnavailable) {
      console.warn(
        `[Kotha Studio] ${PRIMARY_SRT_MODEL} unavailable for this key; using ${FALLBACK_SRT_MODEL} for audio-synced alignment.`
      );
      const cues = await callSrtModel(
        FALLBACK_SRT_MODEL,
        script,
        wavBuffer,
        exactDurationMs,
        exactDurationSec,
        firstSpeechMs,
        lastSpeechMs,
        speechIntervals,
        client
      );
      return { cues, captionModel: FALLBACK_SRT_MODEL };
    }

    throw err;
  }
}

async function runGenerationJob(
  jobId: string,
  script: string,
  customApiKey: string
): Promise<void> {
  const job = jobs.get(jobId);
  if (!job) return;

  const client = new GoogleGenAI({
    apiKey: customApiKey,
    httpOptions: { headers: { "User-Agent": "aistudio-build" } },
  });

  try {
    const chunks = splitScriptIntoChunks(script);
    const parsedChunks: ParsedPcm[] = [];

    for (let i = 0; i < chunks.length; i++) {
      job.status = "synthesizing";
      job.progressMessage =
        chunks.length > 1
          ? `Synthesizing Charon voiceover (${i + 1}/${chunks.length})...`
          : "Synthesizing Charon voiceover via gemini-2.5-flash-preview-tts...";

      const chunkPcm = await synthesizeTtsChunk(chunks[i], client);
      parsedChunks.push(chunkPcm);
    }

    const sampleRate = parsedChunks[0]?.sampleRate || 24000;
    const channels = parsedChunks[0]?.channels || 1;
    const bitsPerSample = parsedChunks[0]?.bitsPerSample || 16;

    const bytesPerMs = (sampleRate * channels * (bitsPerSample / 8)) / 1000;
    const interChunkSilence = Buffer.alloc(Math.round(280 * bytesPerMs));

    const pcmParts: Buffer[] = [];
    parsedChunks.forEach((chunk, index) => {
      if (index > 0) {
        pcmParts.push(interChunkSilence);
      }
      pcmParts.push(chunk.pcmData);
    });

    const combinedPcm = Buffer.concat(pcmParts);
    const finalWav = buildWavBuffer(combinedPcm, sampleRate, channels, bitsPerSample);

    const durationMs = Math.max(
      200,
      Math.round((combinedPcm.length / (sampleRate * channels * (bitsPerSample / 8))) * 1000)
    );

    const waveformPeaks = computeWaveformPeaks(combinedPcm, 96);
    const speechIntervals = detectSpeechIntervals(combinedPcm, sampleRate, channels);

    const firstSpeechMs = speechIntervals[0]?.startMs ?? 0;
    const lastSpeechMs = speechIntervals[speechIntervals.length - 1]?.endMs ?? durationMs;

    job.status = "aligning";
    job.progressMessage = "Aligning Bengali .SRT captions to voiceover pauses...";

    const { cues, captionModel } = await generateAlignedSubtitles(
      script,
      finalWav,
      durationMs,
      durationMs / 1000,
      firstSpeechMs,
      lastSpeechMs,
      speechIntervals,
      client
    );
    const srt = serializeCuesToSrt(cues);

    job.status = "completed";
    job.progressMessage = "Voiceover and captions ready.";
    job.result = {
      audioBase64: finalWav.toString("base64"),
      mimeType: "audio/wav",
      sampleRate,
      channels,
      durationMs,
      waveformPeaks,
      cues,
      srt,
      ttsModel: TTS_MODEL,
      captionModel,
    };
  } catch (error: unknown) {
    const exactMessage = extractExactErrorMessage(error);
    console.error(`[Kotha Studio] Job ${jobId} failed:`, error);
    job.status = "failed";
    job.progressMessage = "Generation failed.";
    job.error = exactMessage;
  }
}

async function runSynthesizeOnlyJob(
  jobId: string,
  script: string,
  customApiKey: string
): Promise<void> {
  const job = jobs.get(jobId);
  if (!job) return;

  const client = new GoogleGenAI({
    apiKey: customApiKey,
    httpOptions: { headers: { "User-Agent": "aistudio-build" } },
  });

  try {
    const chunks = splitScriptIntoChunks(script);
    const parsedChunks: ParsedPcm[] = [];

    for (let i = 0; i < chunks.length; i++) {
      job.status = "synthesizing";
      job.progressMessage =
        chunks.length > 1
          ? `Synthesizing Charon voiceover (${i + 1}/${chunks.length})...`
          : "Synthesizing Charon voiceover via gemini-2.5-flash-preview-tts...";
      parsedChunks.push(await synthesizeTtsChunk(chunks[i], client));
    }

    const sampleRate = parsedChunks[0]?.sampleRate || 24000;
    const channels = parsedChunks[0]?.channels || 1;
    const bitsPerSample = parsedChunks[0]?.bitsPerSample || 16;

    const bytesPerMs = (sampleRate * channels * (bitsPerSample / 8)) / 1000;
    const interChunkSilence = Buffer.alloc(Math.round(280 * bytesPerMs));

    const pcmParts: Buffer[] = [];
    parsedChunks.forEach((chunk, index) => {
      if (index > 0) {
        pcmParts.push(interChunkSilence);
      }
      pcmParts.push(chunk.pcmData);
    });

    const combinedPcm = Buffer.concat(pcmParts);
    const finalWav = buildWavBuffer(combinedPcm, sampleRate, channels, bitsPerSample);

    job.status = "completed";
    job.progressMessage = "Audio synthesized. Decoding exact duration...";
    job.synthesis = {
      audioBase64: finalWav.toString("base64"),
      mimeType: "audio/wav",
      sampleRate,
      channels,
      ttsModel: TTS_MODEL,
    };
  } catch (error: unknown) {
    const exactMessage = extractExactErrorMessage(error);
    console.error(`[Kotha Studio] Synthesize job ${jobId} failed:`, error);
    job.status = "failed";
    job.progressMessage = "Voice synthesis failed.";
    job.error = exactMessage;
  }
}

async function runAlignSubtitlesJob(
  jobId: string,
  params: {
    script: string;
    customApiKey: string;
    audioBase64: string;
    exactDurationMs: number;
    exactDurationSec: number;
    firstSpeechMs: number;
    lastSpeechMs: number;
    speechIntervals: SpeechInterval[];
  }
): Promise<void> {
  const job = jobs.get(jobId);
  if (!job) return;

  const client = new GoogleGenAI({
    apiKey: params.customApiKey,
    httpOptions: { headers: { "User-Agent": "aistudio-build" } },
  });

  try {
    job.status = "aligning";
    job.progressMessage = "Aligning 3-5 word Bengali .SRT phrases with zero drift...";

    const wavBuffer = Buffer.from(params.audioBase64, "base64");
    const { cues, captionModel } = await generateAlignedSubtitles(
      params.script,
      wavBuffer,
      params.exactDurationMs,
      params.exactDurationSec,
      params.firstSpeechMs,
      params.lastSpeechMs,
      params.speechIntervals,
      client
    );
    const srt = serializeCuesToSrt(cues);

    job.status = "completed";
    job.progressMessage = "Voiceover and captions ready.";
    job.alignment = {
      cues,
      srt,
      captionModel,
    };
  } catch (error: unknown) {
    const exactMessage = extractExactErrorMessage(error);
    console.error(`[Kotha Studio] Align job ${jobId} failed:`, error);
    job.status = "failed";
    job.progressMessage = "Subtitle alignment failed.";
    job.error = exactMessage;
  }
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: "30mb" }));

  app.post("/api/generate", (req, res) => {
    try {
      const customApiKey =
        typeof req.body?.customApiKey === "string" ? req.body.customApiKey.trim() : "";

      if (!customApiKey) {
        return res.status(400).json({
          error:
            "No Gemini API key provided. Please open Settings and save your Custom API Key.",
        });
      }

      const rawScript = typeof req.body?.script === "string" ? req.body.script.trim() : "";
      if (!rawScript) {
        return res.status(400).json({ error: "Please paste a Bengali script first." });
      }
      if (rawScript.length > 15000) {
        return res.status(400).json({
          error: "Script exceeds 15,000 characters. Please split it into shorter episodes.",
        });
      }

      const jobId = crypto.randomUUID();
      const job: StudioJob = {
        jobId,
        status: "synthesizing",
        progressMessage: "Synthesizing Charon voiceover...",
        createdAt: Date.now(),
      };
      jobs.set(jobId, job);

      void runGenerationJob(jobId, rawScript, customApiKey);

      return res.status(202).json({
        jobId,
        status: job.status,
        progressMessage: job.progressMessage,
      });
    } catch (error: unknown) {
      const exactMessage = extractExactErrorMessage(error);
      console.error("[Kotha Studio] POST /api/generate error:", error);
      return res.status(500).json({ error: exactMessage });
    }
  });

  app.post("/api/synthesize", (req, res) => {
    try {
      const customApiKey =
        typeof req.body?.customApiKey === "string" ? req.body.customApiKey.trim() : "";

      if (!customApiKey) {
        return res.status(400).json({
          error:
            "No Gemini API key provided. Please open Settings and save your Custom API Key.",
        });
      }

      const rawScript = typeof req.body?.script === "string" ? req.body.script.trim() : "";
      if (!rawScript) {
        return res.status(400).json({ error: "Please paste a Bengali script first." });
      }
      if (rawScript.length > 15000) {
        return res.status(400).json({
          error: "Script exceeds 15,000 characters. Please split it into shorter episodes.",
        });
      }

      const jobId = crypto.randomUUID();
      const job: StudioJob = {
        jobId,
        status: "synthesizing",
        progressMessage: "Synthesizing Charon voiceover...",
        createdAt: Date.now(),
      };
      jobs.set(jobId, job);

      void runSynthesizeOnlyJob(jobId, rawScript, customApiKey);

      return res.status(202).json({
        jobId,
        status: job.status,
        progressMessage: job.progressMessage,
      });
    } catch (error: unknown) {
      const exactMessage = extractExactErrorMessage(error);
      console.error("[Kotha Studio] POST /api/synthesize error:", error);
      return res.status(500).json({ error: exactMessage });
    }
  });

  app.post("/api/align-subtitles", (req, res) => {
    try {
      const customApiKey =
        typeof req.body?.customApiKey === "string" ? req.body.customApiKey.trim() : "";
      if (!customApiKey) {
        return res.status(400).json({
          error:
            "No Gemini API key provided. Please open Settings and save your Custom API Key.",
        });
      }

      const script = typeof req.body?.script === "string" ? req.body.script.trim() : "";
      const audioBase64 =
        typeof req.body?.audioBase64 === "string" ? req.body.audioBase64.trim() : "";
      const exactDurationMs = Number(req.body?.exactDurationMs);
      const exactDurationSec = Number(req.body?.exactDurationSec);
      const firstSpeechMs = Number.isFinite(Number(req.body?.firstSpeechMs))
        ? Math.max(0, Number(req.body.firstSpeechMs))
        : 0;
      const lastSpeechMs = Number.isFinite(Number(req.body?.lastSpeechMs))
        ? Math.max(0, Number(req.body.lastSpeechMs))
        : exactDurationMs;
      const speechIntervals = Array.isArray(req.body?.speechIntervals)
        ? (req.body.speechIntervals as SpeechInterval[]).filter(
            (iv) =>
              iv &&
              Number.isFinite(Number(iv.startMs)) &&
              Number.isFinite(Number(iv.endMs))
          )
        : [];

      if (!script || !audioBase64 || !Number.isFinite(exactDurationMs) || exactDurationMs <= 0) {
        return res.status(400).json({
          error: "Missing audio payload, exact decoded duration, or Bengali script.",
        });
      }

      const jobId = crypto.randomUUID();
      const job: StudioJob = {
        jobId,
        status: "aligning",
        progressMessage: "Aligning 3-5 word Bengali .SRT phrases with zero drift...",
        createdAt: Date.now(),
      };
      jobs.set(jobId, job);

      void runAlignSubtitlesJob(jobId, {
        script,
        customApiKey,
        audioBase64,
        exactDurationMs: Math.round(exactDurationMs),
        exactDurationSec:
          Number.isFinite(exactDurationSec) && exactDurationSec > 0
            ? exactDurationSec
            : exactDurationMs / 1000,
        firstSpeechMs,
        lastSpeechMs,
        speechIntervals,
      });

      return res.status(202).json({
        jobId,
        status: job.status,
        progressMessage: job.progressMessage,
      });
    } catch (error: unknown) {
      const exactMessage = extractExactErrorMessage(error);
      console.error("[Kotha Studio] POST /api/align-subtitles error:", error);
      return res.status(500).json({ error: exactMessage });
    }
  });

  app.get("/api/jobs/:jobId", (req, res) => {
    const job = jobs.get(req.params.jobId);
    if (!job) {
      return res.status(404).json({
        error: "Generation job not found or expired. Please try generating again.",
      });
    }
    return res.json({
      jobId: job.jobId,
      status: job.status,
      progressMessage: job.progressMessage,
      synthesis: job.synthesis,
      alignment: job.alignment,
      result: job.result,
      error: job.error,
    });
  });

  let cachedStandaloneHtml: string | null = null;

  app.get("/api/export-standalone", async (_req, res) => {
    try {
      if (!cachedStandaloneHtml || !IS_PRODUCTION) {
        const { build: viteBuild } = await import("vite");
        const buildOut = await viteBuild({
          logLevel: "silent",
          build: {
            write: false,
            assetsInlineLimit: 1000000,
            cssCodeSplit: false,
            rollupOptions: {
              output: {
                inlineDynamicImports: true,
                format: "iife",
                entryFileNames: "app.js",
                assetFileNames: "asset-[name].[ext]",
              },
            },
          },
        });

        const results = Array.isArray(buildOut) ? buildOut : [buildOut];
        const outputs = results.flatMap((r) => ("output" in r ? r.output : []));

        const htmlAsset = outputs.find((o) => o.fileName === "index.html");
        const jsChunk = outputs.find(
          (o) => o.type === "chunk" && o.fileName === "app.js"
        );
        const cssAssets = outputs.filter(
          (o) => o.type === "asset" && o.fileName.endsWith(".css")
        );

        if (!htmlAsset || htmlAsset.type !== "asset" || !jsChunk || jsChunk.type !== "chunk") {
          throw new Error("Failed to bundle standalone application assets.");
        }

        let html =
          typeof htmlAsset.source === "string"
            ? htmlAsset.source
            : Buffer.from(htmlAsset.source).toString("utf8");

        const cssText = cssAssets
          .map((asset) =>
            asset.type === "asset"
              ? typeof asset.source === "string"
                ? asset.source
                : Buffer.from(asset.source).toString("utf8")
              : ""
          )
          .join("\n")
          .replace(/<\/style/gi, "<\\/style");

        const safeJs = jsChunk.code.replace(/<\/script/gi, "<\\/script");

        // Remove external stylesheet/script tags emitted by Vite and inline everything
        html = html.replace(/<link\b[^>]*rel=["']stylesheet["'][^>]*>/gi, "");
        html = html.replace(/<script\b[^>]*src=["'][^"']*app\.js["'][^>]*><\/script>/gi, "");

        const headInjection = [
          `<style>${cssText}</style>`,
          `<script src="https://cdn.jsdelivr.net/npm/lamejs@1.2.1/lame.min.js"></script>`,
          `<script>window.__KOTHA_STANDALONE__ = true;</script>`,
        ].join("\n    ");

        html = html.replace("</head>", () => `    ${headInjection}\n  </head>`);
        html = html.replace("</body>", () => `    <script>${safeJs}</script>\n  </body>`);

        cachedStandaloneHtml = html;
      }

      res.setHeader("Content-Type", "text/html; charset=utf-8");
      res.setHeader("Content-Disposition", 'attachment; filename="kotha-studio.html"');
      return res.send(cachedStandaloneHtml);
    } catch (error: unknown) {
      const exactMessage = extractExactErrorMessage(error);
      console.error("[Kotha Studio] Failed to build standalone HTML:", error);
      return res.status(500).json({ error: exactMessage });
    }
  });

  // Ensure unknown /api/* routes always return JSON rather than SPA HTML
  app.use("/api", (_req, res) => {
    res.status(404).json({ error: "API route not found." });
  });

  // Ensure Express middleware errors (e.g. malformed JSON body) return JSON, never HTML
  app.use(
    (
      err: unknown,
      _req: express.Request,
      res: express.Response,
      _next: express.NextFunction
    ) => {
      const exactMessage = extractExactErrorMessage(err);
      console.error("[Kotha Studio] Express middleware error:", err);
      res.status(500).json({ error: exactMessage });
    }
  );

  if (!IS_PRODUCTION) {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, "dist");
    app.use(express.static(distPath));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Kotha Studio server listening on http://0.0.0.0:${PORT}`);
  });
}

createServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
