import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  Check,
  Copy,
  Download,
  Eye,
  EyeOff,
  FileText,
  KeyRound,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  RotateCw,
  Settings,
  Volume2,
  X,
} from "lucide-react";
import { SAMPLE_BENGALI_SCRIPTS } from "./data/sampleScripts";
import type {
  GenerationJobResponse,
  StudioGenerationResponse,
  SubtitleCue,
} from "./types";
import { decodeAudioBlobWithWebAudio } from "./utils/audioAnalysis";
import { convertWavBase64ToMp3Blob } from "./utils/mp3Encoder";
import { generateVoiceAndCaptionsInBrowser } from "./utils/standaloneGemini";
import {
  formatCueRange,
  formatShortClock,
  serializeCuesToSrt,
} from "./utils/srtFormat";

function isStandaloneRuntime(): boolean {
  if (typeof window === "undefined") return false;
  const win = window as unknown as { __KOTHA_STANDALONE__?: boolean };
  return Boolean(win.__KOTHA_STANDALONE__) || window.location.protocol === "file:";
}

type CaptionViewMode = "timeline" | "raw";

const PLAYBACK_RATES = [0.9, 1.0, 1.15] as const;
const CUSTOM_API_KEY_STORAGE_KEY = "kotha_studio_custom_api_key";
const BASS_BOOST_STORAGE_KEY = "kotha_studio_bass_boost_db";

function loadSavedBassBoost(): number {
  try {
    const raw = localStorage.getItem(BASS_BOOST_STORAGE_KEY);
    if (raw === null) return 0;
    const num = Number(raw);
    if (!Number.isFinite(num)) return 0;
    return Math.max(0, Math.min(12, Math.round(num * 2) / 2));
  } catch {
    return 0;
  }
}

async function parseApiJson<T>(response: Response): Promise<T> {
  const rawBody = await response.text();
  const contentType = response.headers.get("content-type") || "";

  if (!rawBody) {
    throw new Error(
      `Empty response from server (HTTP ${response.status} ${response.statusText}).`
    );
  }

  try {
    return JSON.parse(rawBody) as T;
  } catch {
    const preview = rawBody.replace(/\s+/g, " ").slice(0, 180);
    throw new Error(
      `Server returned non-JSON response (HTTP ${response.status}, ${
        contentType || "unknown type"
      }): ${preview}`
    );
  }
}

export default function App() {
  const [script, setScript] = useState<string>(SAMPLE_BENGALI_SCRIPTS[0].content);
  const [sampleIndex, setSampleIndex] = useState<number>(0);
  const [savedApiKey, setSavedApiKey] = useState<string>(() => {
    try {
      return (localStorage.getItem(CUSTOM_API_KEY_STORAGE_KEY) ?? "").trim();
    } catch {
      return "";
    }
  });
  const [showSettingsModal, setShowSettingsModal] = useState<boolean>(false);
  const [draftApiKey, setDraftApiKey] = useState<string>("");
  const [showApiKey, setShowApiKey] = useState<boolean>(false);

  const [isGenerating, setIsGenerating] = useState<boolean>(false);
  const [isExportingStandalone, setIsExportingStandalone] = useState<boolean>(false);
  const [progressMessage, setProgressMessage] = useState<string>(
    "Generating Voice & SRT..."
  );
  const [isEncodingMp3, setIsEncodingMp3] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const [studioResult, setStudioResult] = useState<StudioGenerationResponse | null>(null);
  const [cues, setCues] = useState<SubtitleCue[]>([]);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);

  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [currentTimeMs, setCurrentTimeMs] = useState<number>(0);
  const [playbackRate, setPlaybackRate] = useState<number>(1.0);
  const [bassBoostDb, setBassBoostDb] = useState<number>(loadSavedBassBoost);
  const [captionView, setCaptionView] = useState<CaptionViewMode>("timeline");
  const [copiedSrt, setCopiedSrt] = useState<boolean>(false);
  const [showProfileModal, setShowProfileModal] = useState<boolean>(false);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const waveformRef = useRef<HTMLDivElement | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const mediaSourceRef = useRef<MediaElementAudioSourceNode | null>(null);
  const bassFilterRef = useRef<BiquadFilterNode | null>(null);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    try {
      localStorage.setItem(BASS_BOOST_STORAGE_KEY, String(bassBoostDb));
    } catch {
      // Ignore storage errors in restricted contexts
    }
    if (bassFilterRef.current && audioCtxRef.current) {
      bassFilterRef.current.gain.setTargetAtTime(
        bassBoostDb,
        audioCtxRef.current.currentTime,
        0.015
      );
    }
  }, [bassBoostDb]);

  useEffect(() => {
    return () => {
      if (audioUrl) {
        URL.revokeObjectURL(audioUrl);
      }
    };
  }, [audioUrl]);

  useEffect(() => {
    return () => {
      if (audioCtxRef.current) {
        void audioCtxRef.current.close().catch(() => {});
        audioCtxRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (!showProfileModal && !showSettingsModal) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setShowProfileModal(false);
        setShowSettingsModal(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [showProfileModal, showSettingsModal]);

  const scriptMetrics = useMemo(() => {
    const trimmed = script.trim();
    const words = trimmed ? trimmed.split(/\s+/).length : 0;
    const chars = script.length;
    const estSeconds = words > 0 ? Math.max(2, Math.round(words / 2.2)) : 0;
    return { words, chars, estSeconds };
  }, [script]);

  const serializedSrt = useMemo(() => {
    if (cues.length === 0) return studioResult?.srt ?? "";
    return serializeCuesToSrt(cues);
  }, [cues, studioResult]);

  const activeCueIndex = useMemo(() => {
    if (cues.length === 0) return -1;
    return cues.findIndex(
      (cue) => currentTimeMs >= cue.startMs && currentTimeMs <= cue.endMs
    );
  }, [cues, currentTimeMs]);

  const activeCue = activeCueIndex >= 0 ? cues[activeCueIndex] : null;

  const handleLoadSample = useCallback(() => {
    const nextIdx = (sampleIndex + 1) % SAMPLE_BENGALI_SCRIPTS.length;
    setSampleIndex(nextIdx);
    setScript(SAMPLE_BENGALI_SCRIPTS[nextIdx].content);
    setErrorMessage(null);
    textareaRef.current?.focus();
  }, [sampleIndex]);

  const handleClearOrReset = useCallback(() => {
    if (script.trim().length > 0) {
      setScript("");
      setErrorMessage(null);
      textareaRef.current?.focus();
    } else {
      handleLoadSample();
    }
  }, [script, handleLoadSample]);

  const openSettingsModal = useCallback(() => {
    setDraftApiKey(savedApiKey);
    setShowApiKey(false);
    setShowSettingsModal(true);
  }, [savedApiKey]);

  const handleSaveApiKey = useCallback(() => {
    const trimmed = draftApiKey.trim();
    try {
      if (trimmed) {
        localStorage.setItem(CUSTOM_API_KEY_STORAGE_KEY, trimmed);
      } else {
        localStorage.removeItem(CUSTOM_API_KEY_STORAGE_KEY);
      }
    } catch {
      // Ignore storage errors in restricted contexts
    }
    setSavedApiKey(trimmed);
    setErrorMessage(null);
    setShowSettingsModal(false);
  }, [draftApiKey]);

  const handleRemoveSavedApiKey = useCallback(() => {
    try {
      localStorage.removeItem(CUSTOM_API_KEY_STORAGE_KEY);
    } catch {
      // Ignore storage errors in restricted contexts
    }
    setDraftApiKey("");
    setSavedApiKey("");
  }, []);

  const handleDownloadStandalone = async () => {
    if (isExportingStandalone) return;
    setIsExportingStandalone(true);
    setErrorMessage(null);

    try {
      if (isStandaloneRuntime()) {
        const htmlContent = "<!doctype html>\n" + document.documentElement.outerHTML;
        const blob = new Blob([htmlContent], { type: "text/html;charset=utf-8" });
        const url = URL.createObjectURL(blob);
        const anchor = document.createElement("a");
        anchor.href = url;
        anchor.download = "kotha-studio.html";
        document.body.appendChild(anchor);
        anchor.click();
        anchor.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        return;
      }

      const res = await fetch("/api/export-standalone");
      if (!res.ok) {
        const errPayload = await parseApiJson<{ error?: string }>(res);
        throw new Error(errPayload.error || `Export failed (HTTP ${res.status}).`);
      }
      const htmlBlob = await res.blob();
      const url = URL.createObjectURL(htmlBlob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = "kotha-studio.html";
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (err: unknown) {
      const msg =
        err instanceof Error ? err.message : "Failed to bundle standalone app.";
      console.error("[Kotha Studio] Standalone export failed:", err);
      setErrorMessage(msg);
    } finally {
      setIsExportingStandalone(false);
    }
  };

  const handleGenerate = async () => {
    const trimmedKey = savedApiKey.trim();
    if (!trimmedKey) {
      setErrorMessage(
        "Please open Settings and save your Gemini API key before generating voiceovers and captions."
      );
      return;
    }

    const trimmed = script.trim();
    if (!trimmed) {
      setErrorMessage("Paste a standard Bengali (Shuddho Bangla) script to begin.");
      textareaRef.current?.focus();
      return;
    }

    setIsGenerating(true);
    setProgressMessage("Synthesizing Charon voiceover...");
    setErrorMessage(null);

    if (audioRef.current) {
      audioRef.current.pause();
    }
    setIsPlaying(false);
    setCurrentTimeMs(0);

    try {
      let completedResult: StudioGenerationResponse | null = null;
      let wavBlob: Blob | null = null;

      if (isStandaloneRuntime()) {
        completedResult = await generateVoiceAndCaptionsInBrowser(
          trimmed,
          trimmedKey,
          setProgressMessage
        );
      } else {
        const pollJob = async (jobId: string): Promise<GenerationJobResponse> => {
          while (true) {
            await new Promise((resolve) => setTimeout(resolve, 1000));
            const pollRes = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
            const job = await parseApiJson<Partial<GenerationJobResponse>>(pollRes);

            if (!pollRes.ok) {
              throw new Error(
                job.error || `Failed to check generation status (HTTP ${pollRes.status}).`
              );
            }
            if (job.progressMessage) {
              setProgressMessage(job.progressMessage);
            }
            if (job.status === "failed") {
              throw new Error(job.error || "Gemini processing failed.");
            }
            if (job.status === "completed") {
              return job as GenerationJobResponse;
            }
          }
        };

        // Step 1: Synthesize Charon TTS audio
        const synthStartRes = await fetch("/api/synthesize", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            script: trimmed,
            customApiKey: trimmedKey,
          }),
        });
        const synthStartPayload =
          await parseApiJson<Partial<GenerationJobResponse>>(synthStartRes);
        if (!synthStartRes.ok || !synthStartPayload.jobId) {
          throw new Error(
            synthStartPayload.error ||
              `Failed to start voice synthesis (HTTP ${synthStartRes.status}).`
          );
        }

        const synthDone = await pollJob(synthStartPayload.jobId);
        const synthesis = synthDone.synthesis;
        if (!synthesis?.audioBase64) {
          throw new Error("Voice synthesis completed without audio payload.");
        }

        // Step 2: Decode the generated WAV blob with Web Audio API to get exact duration & speech boundaries
        setProgressMessage("Decoding exact audio duration & speech waveform...");
        const binary = atob(synthesis.audioBase64);
        const bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i++) {
          bytes[i] = binary.charCodeAt(i);
        }
        wavBlob = new Blob([bytes], {
          type: synthesis.mimeType || "audio/wav",
        });

        const decoded = await decodeAudioBlobWithWebAudio(wavBlob);

        // Step 3: Send exact decoded duration, speech boundaries, base64 audio & script to Gemini
        setProgressMessage("Aligning 3-5 word Bengali .SRT phrases with zero drift...");
        const alignStartRes = await fetch("/api/align-subtitles", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            script: trimmed,
            customApiKey: trimmedKey,
            audioBase64: synthesis.audioBase64,
            mimeType: synthesis.mimeType,
            exactDurationMs: decoded.durationMs,
            exactDurationSec: decoded.durationSec,
            firstSpeechMs: decoded.firstSpeechMs,
            lastSpeechMs: decoded.lastSpeechMs,
            speechIntervals: decoded.speechIntervals,
          }),
        });
        const alignStartPayload =
          await parseApiJson<Partial<GenerationJobResponse>>(alignStartRes);
        if (!alignStartRes.ok || !alignStartPayload.jobId) {
          throw new Error(
            alignStartPayload.error ||
              `Failed to start subtitle alignment (HTTP ${alignStartRes.status}).`
          );
        }

        const alignDone = await pollJob(alignStartPayload.jobId);
        const alignment = alignDone.alignment;
        if (!alignment?.cues) {
          throw new Error("Subtitle alignment completed without caption data.");
        }

        completedResult = {
          audioBase64: synthesis.audioBase64,
          mimeType: synthesis.mimeType,
          sampleRate: synthesis.sampleRate,
          channels: synthesis.channels,
          durationMs: decoded.durationMs,
          waveformPeaks: decoded.waveformPeaks,
          cues: alignment.cues,
          srt: alignment.srt,
          ttsModel: synthesis.ttsModel,
          captionModel: alignment.captionModel,
        };
      }

      if (!wavBlob) {
        const binary = atob(completedResult.audioBase64);
        const bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i++) {
          bytes[i] = binary.charCodeAt(i);
        }
        wavBlob = new Blob([bytes], {
          type: completedResult.mimeType || "audio/wav",
        });
      }
      const nextUrl = URL.createObjectURL(wavBlob);

      setAudioUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return nextUrl;
      });

      setStudioResult(completedResult);
      setCues(completedResult.cues ?? []);
      setPlaybackRate(1.0);
    } catch (err: unknown) {
      const exactMessage =
        err instanceof Error
          ? err.message
          : "An unexpected error occurred while calling Gemini.";
      console.error("[Kotha Studio] Generation failed:", exactMessage, err);
      setErrorMessage(exactMessage);
    } finally {
      setIsGenerating(false);
    }
  };

  const ensureAudioGraph = useCallback(async () => {
    const audio = audioRef.current;
    if (!audio) return;

    if (!audioCtxRef.current) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext })
          .webkitAudioContext;
      const ctx = new AudioCtx();
      const source = ctx.createMediaElementSource(audio);

      const bassFilter = ctx.createBiquadFilter();
      bassFilter.type = "lowshelf";
      bassFilter.frequency.value = 120;
      bassFilter.gain.value = bassBoostDb;

      const limiter = ctx.createDynamicsCompressor();
      limiter.threshold.value = -1.5;
      limiter.knee.value = 4;
      limiter.ratio.value = 12;
      limiter.attack.value = 0.002;
      limiter.release.value = 0.05;

      source.connect(bassFilter);
      bassFilter.connect(limiter);
      limiter.connect(ctx.destination);

      audioCtxRef.current = ctx;
      mediaSourceRef.current = source;
      bassFilterRef.current = bassFilter;
    }

    if (audioCtxRef.current.state === "suspended") {
      await audioCtxRef.current.resume();
    }
  }, [bassBoostDb]);

  const togglePlayPause = useCallback(async () => {
    const audio = audioRef.current;
    if (!audio || !audioUrl) return;

    if (audio.paused) {
      await ensureAudioGraph();
      audio.playbackRate = playbackRate;
      await audio.play();
      setIsPlaying(true);
    } else {
      audio.pause();
      setIsPlaying(false);
    }
  }, [audioUrl, ensureAudioGraph, playbackRate]);

  const seekToMs = useCallback(
    (targetMs: number, autoPlay = false) => {
      const audio = audioRef.current;
      if (!audio || !studioResult) return;
      const clampedMs = Math.max(0, Math.min(studioResult.durationMs, targetMs));
      audio.currentTime = clampedMs / 1000;
      setCurrentTimeMs(clampedMs);
      if (autoPlay && audio.paused) {
        void ensureAudioGraph().then(() => {
          audio.playbackRate = playbackRate;
          void audio.play();
          setIsPlaying(true);
        });
      }
    },
    [ensureAudioGraph, playbackRate, studioResult]
  );

  const cyclePlaybackRate = useCallback(() => {
    const idx = PLAYBACK_RATES.indexOf(playbackRate as (typeof PLAYBACK_RATES)[number]);
    const next = PLAYBACK_RATES[(idx + 1) % PLAYBACK_RATES.length];
    setPlaybackRate(next);
    if (audioRef.current) {
      audioRef.current.playbackRate = next;
    }
  }, [playbackRate]);

  const handleWaveformClick = useCallback(
    (e: React.MouseEvent<HTMLDivElement>) => {
      if (!waveformRef.current || !studioResult) return;
      const rect = waveformRef.current.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      seekToMs(ratio * studioResult.durationMs);
    },
    [seekToMs, studioResult]
  );

  const handleDownloadMp3 = async () => {
    if (!studioResult?.audioBase64 || isEncodingMp3) return;
    setIsEncodingMp3(true);
    setErrorMessage(null);

    try {
      const mp3Blob = await convertWavBase64ToMp3Blob(
        studioResult.audioBase64,
        studioResult.sampleRate,
        studioResult.channels,
        bassBoostDb
      );
      const url = URL.createObjectURL(mp3Blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = "charon-bengali-voiceover.mp3";
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Failed to encode audio to MP3.";
      console.error("[Kotha Studio] MP3 encoding failed:", err);
      setErrorMessage(msg);
    } finally {
      setIsEncodingMp3(false);
    }
  };

  const handleDownloadSrt = () => {
    if (!serializedSrt) return;
    const blob = new Blob([serializedSrt], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "charon-bengali-captions.srt";
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const handleCopySrt = async () => {
    if (!serializedSrt) return;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(serializedSrt);
      } else {
        throw new Error("Clipboard API unavailable");
      }
    } catch {
      try {
        const helper = document.createElement("textarea");
        helper.value = serializedSrt;
        helper.setAttribute("readonly", "");
        helper.style.position = "fixed";
        helper.style.opacity = "0";
        document.body.appendChild(helper);
        helper.select();
        const copied = document.execCommand("copy");
        helper.remove();
        if (!copied) {
          throw new Error("Fallback copy failed");
        }
      } catch {
        setErrorMessage("Clipboard access denied. Use Download SRT instead.");
        return;
      }
    }

    if (copyTimerRef.current !== null) {
      window.clearTimeout(copyTimerRef.current);
    }
    setCopiedSrt(true);
    copyTimerRef.current = window.setTimeout(() => {
      setCopiedSrt(false);
      copyTimerRef.current = null;
    }, 2000);
  };

  const handleCueTextChange = (index: number, nextText: string) => {
    setCues((prev) =>
      prev.map((cue, i) => (i === index ? { ...cue, text: nextText } : cue))
    );
  };

  const durationMs = studioResult?.durationMs ?? 0;
  const progressRatio = durationMs > 0 ? Math.min(1, currentTimeMs / durationMs) : 0;

  return (
    <div className="min-h-screen bg-[#0A0B0E] text-[#F1F5F9] flex flex-col">
      {/* Top Bar Contract: 3 zones separated by gap-8 */}
      <header className="border-b border-[#1F242D] bg-[#0A0B0E]/95">
        <div className="max-w-[1360px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <a
            href="#studio"
            onClick={(e) => {
              e.preventDefault();
              textareaRef.current?.focus();
            }}
            className="font-['Outfit'] text-lg font-semibold tracking-tight text-[#F1F5F9] whitespace-nowrap shrink-0"
          >
            Kotha Studio
          </a>

          <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-400">
            <a
              href="#studio"
              onClick={(e) => {
                e.preventDefault();
                textareaRef.current?.focus();
              }}
              className="hover:text-slate-100 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Script Editor
            </a>
            <button
              type="button"
              onClick={handleLoadSample}
              className="hover:text-slate-100 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Cycle Sample
            </button>
            <button
              type="button"
              onClick={() => setShowProfileModal(true)}
              className="hover:text-slate-100 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Narrator Profile
            </button>
          </nav>

          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={openSettingsModal}
              aria-label="Settings"
              title="Settings"
              className={`w-9 h-9 rounded-lg border flex items-center justify-center transition-colors duration-150 cursor-pointer shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-500 ${
                savedApiKey
                  ? "border-[#262C37] bg-[#14171F] hover:bg-[#1B1F2A] text-slate-300 hover:text-slate-100"
                  : "border-amber-500/40 bg-amber-500/10 hover:bg-amber-500/20 text-amber-400"
              }`}
            >
              <Settings className="w-4 h-4" />
            </button>

            <button
              type="button"
              onClick={handleClearOrReset}
              className="px-4 py-2 text-xs font-medium text-slate-200 border border-[#262C37] bg-[#14171F] hover:bg-[#1B1F2A] rounded-lg transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-500"
            >
              {script.trim().length > 0 ? "Clear Script" : "Load Sample"}
            </button>
          </div>
        </div>
      </header>

      {/* Main Studio Workspace */}
      <main
        id="studio"
        className="flex-1 max-w-[1360px] w-full mx-auto px-6 py-8 flex flex-col gap-6"
      >
        {/* Clean Editorial Header + Unboxed Inline Metadata */}
        <div className="flex flex-col gap-2">
          <h1 className="font-['Outfit'] text-2xl sm:text-[28px] font-semibold tracking-tight text-slate-100">
            Bengali Voiceover &amp; Subtitle Studio
          </h1>
          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs sm:text-[13px] text-slate-400">
            <span>Narrator: Charon (Deep Bass)</span>
            <span aria-hidden="true" className="text-slate-600">
              ·
            </span>
            <span>Delivery: Investigative Documentary (Decode Bangla)</span>
            <span aria-hidden="true" className="text-slate-600">
              ·
            </span>
            <span>Language: Articulate Bangladeshi Shuddho Bangla</span>
            <span aria-hidden="true" className="text-slate-600">
              ·
            </span>
            <span>
              {savedApiKey ? "API Key: Saved in Browser" : "API Key: Not Set"}
            </span>
          </div>
        </div>

        {/* Polite prompt when no Custom API Key is saved */}
        {!savedApiKey && !errorMessage && (
          <div className="flex flex-wrap items-center justify-between gap-4 px-4 py-3 rounded-lg bg-[#14171F] border border-[#262C37] text-sm text-slate-200">
            <div className="flex items-center gap-2.5">
              <KeyRound className="w-4 h-4 text-amber-400 shrink-0" />
              <span>
                Please open Settings and enter your Gemini API key to generate voiceovers
                and subtitles.
              </span>
            </div>
            <button
              type="button"
              onClick={openSettingsModal}
              className="px-3.5 py-1.5 rounded-md bg-amber-500 hover:bg-amber-400 text-[#0A0B0E] text-xs font-semibold transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Open Settings
            </button>
          </div>
        )}

        {/* Inline Error Notice displaying exact API error */}
        {errorMessage && (
          <div
            role="alert"
            className="flex items-start justify-between gap-4 px-4 py-3 rounded-lg bg-red-950/50 border border-red-900/70 text-red-200 text-sm"
          >
            <div className="flex items-start gap-2.5">
              <AlertCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
              <span className="break-words">{errorMessage}</span>
            </div>
            <div className="flex items-center gap-3 shrink-0">
              {!savedApiKey && (
                <button
                  type="button"
                  onClick={openSettingsModal}
                  className="px-3 py-1 rounded-md bg-amber-500 hover:bg-amber-400 text-[#0A0B0E] text-xs font-semibold whitespace-nowrap cursor-pointer"
                >
                  Open Settings
                </button>
              )}
              <button
                type="button"
                onClick={() => setErrorMessage(null)}
                aria-label="Dismiss error"
                className="text-red-300 hover:text-red-100 cursor-pointer shrink-0"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          </div>
        )}

        {/* 2-Column Balanced Studio Split */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch flex-1">
          {/* Left Pane: Shuddho Bangla Script Input */}
          <section
            aria-label="Bengali Script Input"
            className="lg:col-span-6 bg-[#111318] border border-[#1F242D] rounded-xl flex flex-col overflow-hidden"
          >
            <div className="px-6 py-4 border-b border-[#1F242D] flex items-center justify-between gap-4">
              <h2 className="font-['Outfit'] text-sm font-semibold text-slate-200">
                Shuddho Bangla Script
              </h2>
              <div className="flex items-center gap-3 text-xs font-mono tabular-nums text-slate-400">
                <span>{scriptMetrics.words} words</span>
                <span aria-hidden="true" className="text-slate-600">
                  ·
                </span>
                <span>{scriptMetrics.chars} chars</span>
                <span aria-hidden="true" className="text-slate-600">
                  ·
                </span>
                <span>~{formatShortClock(scriptMetrics.estSeconds * 1000)}</span>
              </div>
            </div>

            <div className="p-6 flex-1 flex flex-col">
              <textarea
                ref={textareaRef}
                lang="bn"
                dir="ltr"
                value={script}
                onChange={(e) => setScript(e.target.value)}
                placeholder="এখানে আপনার প্রমিত বাংলা (শুদ্ধ বাংলা) ডকুমেন্টারি স্ক্রিপ্ট পেস্ট করুন..."
                aria-label="Standard Bengali (Shuddho Bangla) Script"
                className="w-full flex-1 min-h-[360px] lg:min-h-[430px] bg-transparent resize-none font-['Noto_Sans_Bengali'] text-[17px] leading-[1.85] text-slate-100 placeholder:text-slate-600 focus:outline-none"
              />
            </div>

            <div className="px-6 py-4 border-t border-[#1F242D] bg-[#0E1015] flex flex-wrap items-center justify-between gap-4">
              <p className="text-xs text-slate-400">
                Use dari (।) and line breaks to shape documentary pauses.
              </p>

              <button
                type="button"
                onClick={handleGenerate}
                disabled={isGenerating}
                className="inline-flex items-center justify-center gap-2 px-5 py-2.5 min-h-[44px] rounded-lg bg-amber-500 hover:bg-amber-400 disabled:bg-amber-500/50 disabled:cursor-not-allowed text-[#0A0B0E] font-semibold text-sm transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-300"
              >
                {isGenerating ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    <span>Generating Voice &amp; SRT...</span>
                  </>
                ) : (
                  <>
                    <Volume2 className="w-4 h-4" />
                    <span>Generate Voice &amp; Captions</span>
                  </>
                )}
              </button>
            </div>
          </section>

          {/* Right Pane: Audio Preview, MP3/SRT Export & Synchronized Captions */}
          <section
            aria-label="Voiceover Preview and Subtitles"
            className="lg:col-span-6 bg-[#111318] border border-[#1F242D] rounded-xl flex flex-col overflow-hidden"
          >
            <div className="px-6 py-4 border-b border-[#1F242D] flex items-center justify-between gap-4">
              <h2 className="font-['Outfit'] text-sm font-semibold text-slate-200">
                Voiceover &amp; Synchronized Captions
              </h2>
              <div className="text-xs font-mono tabular-nums text-slate-400">
                {studioResult
                  ? `${cues.length} cues · ${formatShortClock(studioResult.durationMs)}`
                  : isGenerating
                    ? "Processing"
                    : "Standby"}
              </div>
            </div>

            <audio
              ref={audioRef}
              src={audioUrl ?? undefined}
              onTimeUpdate={(e) =>
                setCurrentTimeMs(Math.round(e.currentTarget.currentTime * 1000))
              }
              onEnded={() => setIsPlaying(false)}
              onPause={() => setIsPlaying(false)}
              onPlay={() => setIsPlaying(true)}
            />

            {isGenerating ? (
              /* Pending Skeleton State */
              <div className="p-6 flex-1 flex flex-col gap-6">
                <div className="flex items-center gap-4">
                  <div className="w-11 h-11 rounded-full bg-[#1A1E27] animate-pulse shrink-0" />
                  <div className="flex-1 flex flex-col gap-2">
                    <div className="h-3 w-48 bg-[#1A1E27] rounded animate-pulse" />
                    <div className="h-8 w-full bg-[#1A1E27] rounded animate-pulse" />
                  </div>
                </div>
                <div className="h-14 rounded-lg bg-[#161922] animate-pulse" />
                <div className="flex-1 flex flex-col gap-3">
                  {[0, 1, 2, 3, 4].map((row) => (
                    <div
                      key={row}
                      className="h-14 rounded-lg bg-[#161922] animate-pulse"
                    />
                  ))}
                </div>
                <p className="text-xs text-slate-400 text-center">{progressMessage}</p>
              </div>
            ) : !studioResult ? (
              /* Empty State */
              <div className="p-8 flex-1 flex flex-col items-center justify-center text-center gap-4">
                <div className="w-12 h-12 rounded-full border border-[#252B36] bg-[#151820] flex items-center justify-center text-amber-400">
                  <Volume2 className="w-5 h-5" />
                </div>
                <div className="max-w-sm flex flex-col gap-1.5">
                  <h3 className="font-['Outfit'] text-base font-medium text-slate-200">
                    Ready to Narrate
                  </h3>
                  <p className="text-sm text-slate-400 leading-relaxed">
                    Generate a deep-bass Charon documentary voiceover along with an
                    audio-matched Bengali .SRT subtitle track.
                  </p>
                </div>
                <div className="text-xs text-slate-500 flex items-center gap-2">
                  <span>WAV Preview</span>
                  <span aria-hidden="true">·</span>
                  <span>Browser MP3 Export</span>
                  <span aria-hidden="true">·</span>
                  <span>UTF-8 .SRT</span>
                </div>
              </div>
            ) : (
              /* Populated Studio Output */
              <div className="flex-1 flex flex-col min-h-0">
                {/* Audio Player & Real PCM Waveform */}
                <div className="p-6 border-b border-[#1F242D] flex flex-col gap-5">
                  <div className="flex items-center justify-between gap-4">
                    <div className="flex items-center gap-3">
                      <button
                        type="button"
                        onClick={togglePlayPause}
                        aria-label={isPlaying ? "Pause voiceover" : "Play voiceover"}
                        className="w-11 h-11 rounded-full bg-amber-500 hover:bg-amber-400 text-[#0A0B0E] flex items-center justify-center transition-colors duration-150 shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-amber-300"
                      >
                        {isPlaying ? (
                          <Pause className="w-5 h-5 fill-current" />
                        ) : (
                          <Play className="w-5 h-5 fill-current ml-0.5" />
                        )}
                      </button>

                      <button
                        type="button"
                        onClick={() => seekToMs(currentTimeMs - 5000)}
                        aria-label="Rewind 5 seconds"
                        className="w-9 h-9 rounded-lg border border-[#232834] bg-[#161922] hover:bg-[#1E2330] text-slate-300 flex items-center justify-center transition-colors cursor-pointer"
                      >
                        <RotateCcw className="w-4 h-4" />
                      </button>

                      <button
                        type="button"
                        onClick={() => seekToMs(currentTimeMs + 5000)}
                        aria-label="Forward 5 seconds"
                        className="w-9 h-9 rounded-lg border border-[#232834] bg-[#161922] hover:bg-[#1E2330] text-slate-300 flex items-center justify-center transition-colors cursor-pointer"
                      >
                        <RotateCw className="w-4 h-4" />
                      </button>
                    </div>

                    <div className="flex items-center gap-3">
                      <button
                        type="button"
                        onClick={cyclePlaybackRate}
                        className="px-2.5 py-1 rounded-md border border-[#232834] bg-[#161922] hover:bg-[#1E2330] text-xs font-mono tabular-nums text-slate-300 transition-colors cursor-pointer whitespace-nowrap shrink-0"
                      >
                        {playbackRate
                          .toFixed(playbackRate === 1 ? 1 : 2)
                          .replace(/\.00$/, ".0")}
                        x
                      </button>

                      <div className="font-mono tabular-nums text-sm text-slate-200 whitespace-nowrap shrink-0">
                        <span>{formatShortClock(currentTimeMs)}</span>
                        <span className="text-slate-600 mx-1">/</span>
                        <span className="text-slate-400">
                          {formatShortClock(studioResult.durationMs)}
                        </span>
                      </div>
                    </div>
                  </div>

                  {/* Interactive Waveform + Range Scrubber */}
                  <div className="flex flex-col gap-2">
                    <div
                      ref={waveformRef}
                      onClick={handleWaveformClick}
                      role="presentation"
                      className="h-12 flex items-center gap-[2px] cursor-pointer select-none"
                    >
                      {studioResult.waveformPeaks.map((peak, idx) => {
                        const barProgress = idx / studioResult.waveformPeaks.length;
                        const isPlayed = barProgress <= progressRatio;
                        return (
                          <div
                            key={idx}
                            className={`flex-1 rounded-full transition-colors duration-100 ${
                              isPlayed ? "bg-amber-500" : "bg-[#262C38]"
                            }`}
                            style={{ height: `${Math.max(12, Math.round(peak * 100))}%` }}
                          />
                        );
                      })}
                    </div>

                    <input
                      type="range"
                      min={0}
                      max={studioResult.durationMs}
                      value={currentTimeMs}
                      onChange={(e) => seekToMs(Number(e.target.value))}
                      aria-label="Audio playback position"
                      className="studio-range w-full"
                      style={{
                        background: `linear-gradient(to right, #f59e0b ${
                          progressRatio * 100
                        }%, #232834 ${progressRatio * 100}%)`,
                        height: "4px",
                        borderRadius: "9999px",
                      }}
                    />
                  </div>

                  {/* Persistent Bass Boost Control (120 Hz Lowshelf) */}
                  <div className="flex flex-col gap-2 px-3.5 py-3 rounded-lg bg-[#0D0F14] border border-[#1D222B]">
                    <div className="flex items-center justify-between gap-4">
                      <label
                        htmlFor="bass-boost-slider"
                        className="text-xs font-medium text-slate-300"
                      >
                        Bass Boost (120 Hz)
                      </label>
                      <div className="flex items-center gap-3">
                        {bassBoostDb > 0 && (
                          <button
                            type="button"
                            onClick={() => setBassBoostDb(0)}
                            className="text-[11px] font-medium text-slate-400 hover:text-slate-200 transition-colors cursor-pointer"
                          >
                            Reset
                          </button>
                        )}
                        <span className="font-mono tabular-nums text-xs font-semibold text-amber-400 min-w-[54px] text-right">
                          +{bassBoostDb.toFixed(1)} dB
                        </span>
                      </div>
                    </div>

                    <input
                      id="bass-boost-slider"
                      type="range"
                      min={0}
                      max={12}
                      step={0.5}
                      value={bassBoostDb}
                      onChange={(e) => setBassBoostDb(Number(e.target.value))}
                      aria-label="Bass Boost in decibels"
                      className="studio-range w-full"
                      style={{
                        background: `linear-gradient(to right, #f59e0b ${
                          (bassBoostDb / 12) * 100
                        }%, #232834 ${(bassBoostDb / 12) * 100}%)`,
                        height: "4px",
                        borderRadius: "9999px",
                      }}
                    />

                    <div className="flex items-center justify-between text-[11px] font-mono tabular-nums text-slate-500">
                      <span>0 dB</span>
                      <span>+6 dB</span>
                      <span>+12 dB</span>
                    </div>
                  </div>

                  {/* Live Caption Monitor */}
                  <div className="px-4 py-3 rounded-lg bg-[#0B0D11] border border-[#1D222B] min-h-[56px] flex items-center justify-center text-center">
                    <p
                      lang="bn"
                      className={`font-['Noto_Sans_Bengali'] text-[15px] leading-relaxed ${
                        activeCue ? "text-slate-100" : "text-slate-500"
                      }`}
                    >
                      {activeCue
                        ? activeCue.text
                        : "Play voiceover to preview synchronized Bengali captions"}
                    </p>
                  </div>

                  {/* Export Buttons */}
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div className="text-xs text-slate-400 font-mono tabular-nums">
                      {(studioResult.sampleRate / 1000).toFixed(0)} kHz Mono · 128 kbps MP3
                      {bassBoostDb > 0 ? ` · Bass +${bassBoostDb.toFixed(1)} dB` : ""}
                    </div>

                    <div className="flex flex-wrap items-center gap-2.5">
                      <button
                        type="button"
                        onClick={handleDownloadMp3}
                        disabled={isEncodingMp3}
                        className="inline-flex items-center gap-2 px-4 py-2 min-h-[40px] rounded-lg bg-[#1A1E27] hover:bg-[#232834] border border-[#2C3342] text-slate-100 text-xs font-semibold transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-60"
                      >
                        {isEncodingMp3 ? (
                          <>
                            <Loader2 className="w-3.5 h-3.5 animate-spin text-amber-400" />
                            <span>Encoding MP3...</span>
                          </>
                        ) : (
                          <>
                            <Download className="w-3.5 h-3.5 text-amber-400" />
                            <span>Download MP3</span>
                          </>
                        )}
                      </button>

                      <button
                        type="button"
                        onClick={handleDownloadSrt}
                        className="inline-flex items-center gap-2 px-4 py-2 min-h-[40px] rounded-lg bg-[#1A1E27] hover:bg-[#232834] border border-[#2C3342] text-slate-100 text-xs font-semibold transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
                      >
                        <FileText className="w-3.5 h-3.5 text-amber-400" />
                        <span>Download SRT</span>
                      </button>

                      <button
                        type="button"
                        onClick={handleCopySrt}
                        disabled={!serializedSrt}
                        className="inline-flex items-center gap-2 px-4 py-2 min-h-[40px] rounded-lg bg-[#1A1E27] hover:bg-[#232834] border border-[#2C3342] text-slate-100 text-xs font-semibold transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-60"
                      >
                        {copiedSrt ? (
                          <>
                            <Check className="w-3.5 h-3.5 text-emerald-400" />
                            <span className="text-emerald-300">Copied!</span>
                          </>
                        ) : (
                          <>
                            <Copy className="w-3.5 h-3.5 text-amber-400" />
                            <span>Copy SRT</span>
                          </>
                        )}
                      </button>
                    </div>
                  </div>
                </div>

                {/* Subtitle Inspector Controls */}
                <div className="px-6 py-3 border-b border-[#1F242D] bg-[#0E1015] flex items-center justify-between gap-4">
                  <div className="flex items-center gap-1 p-1 bg-[#161922] rounded-lg border border-[#222733]">
                    <button
                      type="button"
                      onClick={() => setCaptionView("timeline")}
                      className={`px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        captionView === "timeline"
                          ? "bg-[#232834] text-slate-100"
                          : "text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      Timeline
                    </button>
                    <button
                      type="button"
                      onClick={() => setCaptionView("raw")}
                      className={`px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        captionView === "raw"
                          ? "bg-[#232834] text-slate-100"
                          : "text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      Raw .SRT
                    </button>
                  </div>

                  <span className="text-xs text-slate-500 whitespace-nowrap">
                    {captionView === "timeline"
                      ? "Click a timestamp to seek · Edit cues inline"
                      : "Full UTF-8 .SRT preview"}
                  </span>
                </div>

                {/* Caption List / Raw SRT View */}
                <div className="flex-1 max-h-[290px] overflow-y-auto">
                  {captionView === "timeline" ? (
                    <div className="divide-y divide-[#1A1E26]">
                      {cues.map((cue, idx) => {
                        const isActive = idx === activeCueIndex;
                        return (
                          <div
                            key={`${cue.index}-${cue.startMs}`}
                            className={`px-6 py-3.5 flex items-start gap-4 transition-colors ${
                              isActive ? "bg-[#171B24]" : "hover:bg-[#14171F]"
                            }`}
                          >
                            <button
                              type="button"
                              onClick={() => seekToMs(cue.startMs, true)}
                              title="Jump audio to this cue"
                              className={`font-mono tabular-nums text-xs pt-1 whitespace-nowrap shrink-0 cursor-pointer ${
                                isActive
                                  ? "text-amber-400 font-medium"
                                  : "text-slate-400 hover:text-slate-200"
                              }`}
                            >
                              {formatCueRange(cue.startMs, cue.endMs)}
                            </button>

                            <input
                              type="text"
                              lang="bn"
                              value={cue.text}
                              onChange={(e) => handleCueTextChange(idx, e.target.value)}
                              aria-label={`Subtitle cue ${idx + 1}`}
                              className="w-full bg-transparent font-['Noto_Sans_Bengali'] text-sm leading-relaxed text-slate-200 focus:outline-none focus:text-white"
                            />
                          </div>
                        );
                      })}
                    </div>
                  ) : (
                    <pre
                      lang="bn"
                      className="p-6 font-mono text-xs leading-relaxed text-slate-300 whitespace-pre-wrap break-words"
                    >
                      {serializedSrt}
                    </pre>
                  )}
                </div>
              </div>
            )}
          </section>
        </div>
      </main>

      {/* Narrator Profile Modal */}
      {showProfileModal && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="narrator-profile-title"
          className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4"
          onClick={() => setShowProfileModal(false)}
        >
          <div
            className="w-full max-w-lg bg-[#111318] border border-[#242934] rounded-xl p-6 flex flex-col gap-5"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between gap-4">
              <h2
                id="narrator-profile-title"
                className="font-['Outfit'] text-lg font-semibold text-slate-100"
              >
                Locked Narrator Profile
              </h2>
              <button
                type="button"
                onClick={() => setShowProfileModal(false)}
                aria-label="Close narrator profile"
                className="w-8 h-8 rounded-lg flex items-center justify-center text-slate-400 hover:text-slate-100 hover:bg-[#1A1E27] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="flex flex-col gap-4 text-sm text-slate-300 leading-relaxed">
              <div className="flex flex-col gap-1 pb-3 border-b border-[#1F242D]">
                <span className="text-xs text-slate-400">Voice &amp; Models</span>
                <span className="font-medium text-slate-100">
                  Charon — gemini-2.5-flash-preview-tts · SRT — gemini-2.5-flash
                </span>
              </div>

              <div className="flex flex-col gap-1 pb-3 border-b border-[#1F242D]">
                <span className="text-xs text-slate-400">Style Directive</span>
                <span className="text-slate-200">
                  Serious, analytical, investigative documentary narrator (Decode Bangla
                  tone) in articulate Bangladeshi standard Bengali (Shuddho Bangla), with
                  deliberate pacing and clear pauses at punctuation.
                </span>
              </div>

              <div className="flex flex-col gap-1">
                <span className="text-xs text-slate-400">Output Format</span>
                <span className="text-slate-200 font-mono text-xs tabular-nums">
                  24 kHz Mono WAV Preview → 128 kbps MP3 (lamejs) + Audio-Synced UTF-8 .SRT
                </span>
              </div>
            </div>

            <div className="flex justify-end">
              <button
                type="button"
                onClick={() => setShowProfileModal(false)}
                className="px-4 py-2 rounded-lg bg-amber-500 hover:bg-amber-400 text-[#0A0B0E] text-xs font-semibold cursor-pointer whitespace-nowrap shrink-0"
              >
                Done
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Settings Modal (Custom API Key) */}
      {showSettingsModal && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="settings-modal-title"
          className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4"
          onClick={() => setShowSettingsModal(false)}
        >
          <div
            className="w-full max-w-md bg-[#111318] border border-[#242934] rounded-xl p-6 flex flex-col gap-5"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between gap-4">
              <h2
                id="settings-modal-title"
                className="font-['Outfit'] text-lg font-semibold text-slate-100"
              >
                Settings
              </h2>
              <button
                type="button"
                onClick={() => setShowSettingsModal(false)}
                aria-label="Close settings"
                className="w-8 h-8 rounded-lg flex items-center justify-center text-slate-400 hover:text-slate-100 hover:bg-[#1A1E27] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleSaveApiKey();
              }}
              className="flex flex-col gap-4"
            >
              <div className="flex flex-col gap-2">
                <label
                  htmlFor="custom-api-key-input"
                  className="text-xs font-medium text-slate-300"
                >
                  Custom Gemini API Key
                </label>
                <div className="flex items-center h-11 px-3 gap-2.5 rounded-lg border border-[#282F3D] bg-[#0B0D11] focus-within:border-amber-500 transition-colors">
                  <KeyRound className="w-4 h-4 text-amber-400 shrink-0" />
                  <input
                    id="custom-api-key-input"
                    type={showApiKey ? "text" : "password"}
                    value={draftApiKey}
                    onChange={(e) => setDraftApiKey(e.target.value)}
                    placeholder="AIza..."
                    autoComplete="off"
                    spellCheck={false}
                    className="w-full bg-transparent text-sm font-mono text-slate-100 placeholder:text-slate-600 focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => setShowApiKey((prev) => !prev)}
                    aria-label={showApiKey ? "Hide API key" : "Show API key"}
                    className="text-slate-400 hover:text-slate-200 transition-colors cursor-pointer shrink-0"
                  >
                    {showApiKey ? (
                      <EyeOff className="w-4 h-4" />
                    ) : (
                      <Eye className="w-4 h-4" />
                    )}
                  </button>
                </div>
                <p className="text-xs text-slate-400 leading-relaxed">
                  Saved strictly in your browser&apos;s localStorage and used for all
                  Charon voiceover and Bengali SRT caption requests.
                </p>
              </div>

              <div className="flex items-center justify-between gap-3 pt-2 border-t border-[#1F242D]">
                <div>
                  {savedApiKey && (
                    <button
                      type="button"
                      onClick={handleRemoveSavedApiKey}
                      className="text-xs font-medium text-red-400 hover:text-red-300 transition-colors cursor-pointer whitespace-nowrap"
                    >
                      Remove Key
                    </button>
                  )}
                </div>

                <div className="flex items-center gap-2.5">
                  <button
                    type="button"
                    onClick={() => setShowSettingsModal(false)}
                    className="px-4 py-2 rounded-lg border border-[#262C37] bg-[#14171F] hover:bg-[#1B1F2A] text-slate-200 text-xs font-medium cursor-pointer whitespace-nowrap shrink-0"
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    className="px-4 py-2 rounded-lg bg-amber-500 hover:bg-amber-400 text-[#0A0B0E] text-xs font-semibold cursor-pointer whitespace-nowrap shrink-0"
                  >
                    Save Key
                  </button>
                </div>
              </div>
            </form>

            <div className="pt-4 border-t border-[#1F242D] flex flex-col gap-2.5">
              <div className="flex items-center justify-between gap-3">
                <div className="flex flex-col gap-0.5">
                  <span className="text-xs font-medium text-slate-200">
                    Offline / Local Portable App
                  </span>
                  <span className="text-xs text-slate-400">
                    Save a self-contained HTML file to run directly in Chrome or Edge.
                  </span>
                </div>
              </div>
              <button
                type="button"
                onClick={handleDownloadStandalone}
                disabled={isExportingStandalone}
                className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-lg border border-[#2C3342] bg-[#161922] hover:bg-[#1F2430] text-slate-100 text-xs font-semibold transition-colors cursor-pointer disabled:opacity-60 whitespace-nowrap"
              >
                {isExportingStandalone ? (
                  <>
                    <Loader2 className="w-3.5 h-3.5 animate-spin text-amber-400" />
                    <span>Bundling kotha-studio.html...</span>
                  </>
                ) : (
                  <>
                    <Download className="w-3.5 h-3.5 text-amber-400" />
                    <span>Download Standalone App (.html)</span>
                  </>
                )}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
