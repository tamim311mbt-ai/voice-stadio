import type { StudioGenerationResponse, SubtitleCue } from "../types";
import { decodeAudioBlobWithWebAudio, type SpeechInterval } from "./audioAnalysis";
import {
  buildAudioSyncedSrtPrompt,
  buildProportionalFallbackCues,
  normalizeAndAlignCues,
  serializeCuesToSrt,
  type RawAlignedCueInput,
} from "./srtFormat";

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
  pcmData: Uint8Array;
}

function base64ToUint8Array(base64: string): Uint8Array {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

function uint8ArrayToBase64(bytes: Uint8Array): string {
  const chunkSize = 0x8000;
  let binary = "";
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const slice = bytes.subarray(i, i + chunkSize);
    binary += String.fromCharCode(...slice);
  }
  return btoa(binary);
}

function readAscii(view: DataView, start: number, len: number): string {
  let out = "";
  for (let i = 0; i < len; i++) {
    out += String.fromCharCode(view.getUint8(start + i));
  }
  return out;
}

function writeAscii(view: DataView, start: number, text: string): void {
  for (let i = 0; i < text.length; i++) {
    view.setUint8(start + i, text.charCodeAt(i));
  }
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

function parseAudioBytes(audioBytes: Uint8Array, mimeType?: string): ParsedPcm {
  if (audioBytes.length >= 44) {
    const view = new DataView(
      audioBytes.buffer,
      audioBytes.byteOffset,
      audioBytes.byteLength
    );
    if (readAscii(view, 0, 4) === "RIFF" && readAscii(view, 8, 4) === "WAVE") {
      let offset = 12;
      let sampleRate = 24000;
      let channels = 1;
      let bitsPerSample = 16;
      let pcmData = audioBytes.subarray(44);

      while (offset + 8 <= audioBytes.length) {
        const chunkId = readAscii(view, offset, 4);
        const chunkSize = view.getUint32(offset + 4, true);
        const chunkStart = offset + 8;

        if (chunkId === "fmt " && chunkStart + 16 <= audioBytes.length) {
          channels = view.getUint16(chunkStart + 2, true);
          sampleRate = view.getUint32(chunkStart + 4, true);
          bitsPerSample = view.getUint16(chunkStart + 14, true);
        } else if (chunkId === "data") {
          const end = Math.min(chunkStart + chunkSize, audioBytes.length);
          pcmData = audioBytes.subarray(chunkStart, end);
          break;
        }

        offset = chunkStart + chunkSize + (chunkSize % 2);
      }

      return { sampleRate, channels, bitsPerSample, pcmData };
    }
  }

  return {
    sampleRate: parseSampleRateFromMimeType(mimeType),
    channels: 1,
    bitsPerSample: 16,
    pcmData: audioBytes,
  };
}

function buildWavBytes(
  pcmData: Uint8Array,
  sampleRate: number,
  channels: number,
  bitsPerSample: number
): Uint8Array {
  const out = new Uint8Array(44 + pcmData.length);
  const view = new DataView(out.buffer);
  const byteRate = (sampleRate * channels * bitsPerSample) / 8;
  const blockAlign = (channels * bitsPerSample) / 8;

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + pcmData.length, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitsPerSample, true);
  writeAscii(view, 36, "data");
  view.setUint32(40, pcmData.length, true);
  out.set(pcmData, 44);

  return out;
}

function downsampleWavBytes(wavBytes: Uint8Array): Uint8Array {
  const parsed = parseAudioBytes(wavBytes, "audio/wav");
  const totalSamples = Math.floor(parsed.pcmData.length / (2 * parsed.channels));
  if (totalSamples === 0) return wavBytes;

  const pcmView = new DataView(
    parsed.pcmData.buffer,
    parsed.pcmData.byteOffset,
    parsed.pcmData.byteLength
  );
  const downsampledCount = Math.floor(totalSamples / 2);
  const outPcm = new Uint8Array(downsampledCount * 2);
  const outView = new DataView(outPcm.buffer);

  for (let i = 0; i < downsampledCount; i++) {
    const sample = pcmView.getInt16(i * 2 * 2 * parsed.channels, true);
    outView.setInt16(i * 2, sample, true);
  }
  return buildWavBytes(outPcm, Math.round(parsed.sampleRate / 2), 1, 16);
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

async function callGeminiRest(
  model: string,
  apiKey: string,
  body: Record<string, unknown>
): Promise<Record<string, unknown>> {
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(
    model
  )}:generateContent?key=${encodeURIComponent(apiKey)}`;

  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

  const text = await res.text();
  let parsed: Record<string, unknown> = {};
  try {
    parsed = JSON.parse(text) as Record<string, unknown>;
  } catch {
    throw new Error(`Gemini API error (HTTP ${res.status}): ${text.slice(0, 200)}`);
  }

  if (!res.ok) {
    const errObj = parsed.error as
      | { code?: number; message?: string; status?: string }
      | undefined;
    const code = errObj?.code ?? res.status;
    const msg = errObj?.message || `Gemini API error (HTTP ${res.status})`;
    const status = errObj?.status ? ` (${errObj.status})` : "";
    throw new Error(`${code} ${msg}${status}`);
  }

  return parsed;
}

async function synthesizeTtsChunkBrowser(text: string, apiKey: string): Promise<ParsedPcm> {
  const data = await callGeminiRest(TTS_MODEL, apiKey, {
    contents: [{ parts: [{ text: `${CHARON_STYLE_PROMPT_PREFIX}${text}` }] }],
    generationConfig: {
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

  const candidates =
    (data.candidates as Array<{
      finishReason?: string;
      content?: { parts?: Array<{ inlineData?: { data?: string; mimeType?: string } }> };
    }>) ?? [];

  const parts = candidates[0]?.content?.parts ?? [];
  const audioPart = parts.find((p) => p.inlineData?.data);
  if (!audioPart?.inlineData?.data) {
    throw new Error(
      `Gemini TTS (${TTS_MODEL}) returned no audio data. Finish reason: ${
        candidates[0]?.finishReason ?? "unknown"
      }`
    );
  }

  const rawBytes = base64ToUint8Array(audioPart.inlineData.data);
  return parseAudioBytes(rawBytes, audioPart.inlineData.mimeType);
}

async function alignSubtitlesWithModelBrowser(
  model: string,
  apiKey: string,
  script: string,
  wavBytes: Uint8Array,
  exactDurationMs: number,
  exactDurationSec: number,
  firstSpeechMs: number,
  lastSpeechMs: number,
  speechIntervals: SpeechInterval[]
): Promise<SubtitleCue[]> {
  const audioForAlignment =
    wavBytes.length > 14 * 1024 * 1024 ? downsampleWavBytes(wavBytes) : wavBytes;

  const prompt = buildAudioSyncedSrtPrompt({
    script,
    exactDurationMs,
    exactDurationSec,
    firstSpeechMs,
    lastSpeechMs,
    speechIntervals,
  });

  const data = await callGeminiRest(model, apiKey, {
    systemInstruction: {
      parts: [
        {
          text: "You listen to spoken Bengali audio and output drift-free, millisecond-accurate forced-aligned 3-to-5-word subtitle cues in strict HH:MM:SS,mmm SRT format using exact Shuddho Bangla spelling from the reference script.",
        },
      ],
    },
    contents: [
      {
        parts: [
          {
            inlineData: {
              mimeType: "audio/wav",
              data: uint8ArrayToBase64(audioForAlignment),
            },
          },
          { text: prompt },
        ],
      },
    ],
    generationConfig: {
      responseMimeType: "application/json",
      responseSchema: {
        type: "OBJECT",
        properties: {
          cues: {
            type: "ARRAY",
            items: {
              type: "OBJECT",
              properties: {
                startTime: {
                  type: "STRING",
                  description: "Strict valid SRT start timestamp formatted as HH:MM:SS,mmm",
                },
                endTime: {
                  type: "STRING",
                  description: "Strict valid SRT end timestamp formatted as HH:MM:SS,mmm",
                },
                text: {
                  type: "STRING",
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

  const candidates =
    (data.candidates as Array<{
      content?: { parts?: Array<{ text?: string }> };
    }>) ?? [];
  const rawText = candidates[0]?.content?.parts?.[0]?.text?.trim();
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
  return normalized.length > 0
    ? normalized
    : buildProportionalFallbackCues(
        script,
        exactDurationMs,
        speechIntervals,
        firstSpeechMs,
        lastSpeechMs
      );
}

export async function generateVoiceAndCaptionsInBrowser(
  script: string,
  apiKey: string,
  onProgress: (message: string) => void
): Promise<StudioGenerationResponse> {
  const chunks = splitScriptIntoChunks(script);
  const parsedChunks: ParsedPcm[] = [];

  for (let i = 0; i < chunks.length; i++) {
    onProgress(
      chunks.length > 1
        ? `Synthesizing Charon voiceover (${i + 1}/${chunks.length})...`
        : "Synthesizing Charon voiceover via gemini-2.5-flash-preview-tts..."
    );
    parsedChunks.push(await synthesizeTtsChunkBrowser(chunks[i], apiKey));
  }

  const sampleRate = parsedChunks[0]?.sampleRate || 24000;
  const channels = parsedChunks[0]?.channels || 1;
  const bitsPerSample = parsedChunks[0]?.bitsPerSample || 16;

  const bytesPerMs = (sampleRate * channels * (bitsPerSample / 8)) / 1000;
  const silenceLen = Math.round(280 * bytesPerMs);
  const totalPcmLen =
    parsedChunks.reduce((sum, c) => sum + c.pcmData.length, 0) +
    Math.max(0, parsedChunks.length - 1) * silenceLen;

  const combinedPcm = new Uint8Array(totalPcmLen);
  let offset = 0;
  parsedChunks.forEach((chunk, index) => {
    if (index > 0) {
      offset += silenceLen;
    }
    combinedPcm.set(chunk.pcmData, offset);
    offset += chunk.pcmData.length;
  });

  const finalWav = buildWavBytes(combinedPcm, sampleRate, channels, bitsPerSample);
  const wavBlob = new Blob([finalWav.slice().buffer], { type: "audio/wav" });

  onProgress("Decoding exact audio duration & speech waveform...");
  const decoded = await decodeAudioBlobWithWebAudio(wavBlob);

  onProgress("Aligning 3-5 word Bengali .SRT phrases with zero drift...");

  let cues: SubtitleCue[];
  let captionModel = PRIMARY_SRT_MODEL;

  try {
    cues = await alignSubtitlesWithModelBrowser(
      PRIMARY_SRT_MODEL,
      apiKey,
      script,
      finalWav,
      decoded.durationMs,
      decoded.durationSec,
      decoded.firstSpeechMs,
      decoded.lastSpeechMs,
      decoded.speechIntervals
    );
  } catch (err: unknown) {
    const msg = err instanceof Error ? err.message : String(err);
    const isModelUnavailable =
      msg.includes("404") ||
      msg.toLowerCase().includes("no longer available") ||
      msg.toLowerCase().includes("not_found");

    if (isModelUnavailable) {
      captionModel = FALLBACK_SRT_MODEL;
      cues = await alignSubtitlesWithModelBrowser(
        FALLBACK_SRT_MODEL,
        apiKey,
        script,
        finalWav,
        decoded.durationMs,
        decoded.durationSec,
        decoded.firstSpeechMs,
        decoded.lastSpeechMs,
        decoded.speechIntervals
      );
    } else {
      throw err;
    }
  }

  return {
    audioBase64: uint8ArrayToBase64(finalWav),
    mimeType: "audio/wav",
    sampleRate,
    channels,
    durationMs: decoded.durationMs,
    waveformPeaks: decoded.waveformPeaks,
    cues,
    srt: serializeCuesToSrt(cues),
    ttsModel: TTS_MODEL,
    captionModel,
  };
}
