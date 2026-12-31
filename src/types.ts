export interface SubtitleCue {
  index: number;
  startMs: number;
  endMs: number;
  text: string;
}

export interface StudioGenerationResponse {
  audioBase64: string;
  mimeType: string;
  sampleRate: number;
  channels: number;
  durationMs: number;
  waveformPeaks: number[];
  cues: SubtitleCue[];
  srt: string;
  ttsModel: string;
  captionModel: string;
}

export type GenerationJobState =
  | "synthesizing"
  | "aligning"
  | "completed"
  | "failed";

export interface SynthesisJobResult {
  audioBase64: string;
  mimeType: string;
  sampleRate: number;
  channels: number;
  ttsModel: string;
}

export interface AlignmentJobResult {
  cues: SubtitleCue[];
  srt: string;
  captionModel: string;
}

export interface GenerationJobResponse {
  jobId: string;
  status: GenerationJobState;
  progressMessage: string;
  synthesis?: SynthesisJobResult;
  alignment?: AlignmentJobResult;
  result?: StudioGenerationResponse;
  error?: string;
}
