import lameMinUrl from "lamejs/lame.min.js?url";

interface LameWavHeader {
  channels: number;
  sampleRate: number;
  dataOffset: number;
  dataLen: number;
}

interface LameMp3Encoder {
  encodeBuffer(left: Int16Array, right?: Int16Array): Int8Array;
  flush(): Int8Array;
}

interface LameJsGlobal {
  Mp3Encoder: new (channels: number, sampleRate: number, kbps: number) => LameMp3Encoder;
  WavHeader: {
    readHeader(dataView: DataView): LameWavHeader | null;
  };
}

declare global {
  interface Window {
    lamejs?: LameJsGlobal;
  }
}

let loadPromise: Promise<LameJsGlobal> | null = null;

function ensureLameJs(): Promise<LameJsGlobal> {
  if (window.lamejs && window.lamejs.Mp3Encoder) {
    return Promise.resolve(window.lamejs);
  }
  if (loadPromise) {
    return loadPromise;
  }

  loadPromise = new Promise<LameJsGlobal>((resolve, reject) => {
    const script = document.createElement("script");
    script.src = lameMinUrl;
    script.async = true;
    script.onload = () => {
      if (window.lamejs && window.lamejs.Mp3Encoder) {
        resolve(window.lamejs);
      } else {
        loadPromise = null;
        reject(new Error("MP3 encoder failed to initialize."));
      }
    };
    script.onerror = () => {
      loadPromise = null;
      reject(new Error("Unable to load MP3 encoder script."));
    };
    document.head.appendChild(script);
  });

  return loadPromise;
}

function base64ToUint8Array(base64: string): Uint8Array {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

function float32ToInt16(floatData: Float32Array): Int16Array {
  const int16 = new Int16Array(floatData.length);
  for (let i = 0; i < floatData.length; i++) {
    const clamped = Math.max(-1, Math.min(1, floatData[i]));
    int16[i] = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
  }
  return int16;
}

async function applyLowshelfBassBoost(
  wavBytes: Uint8Array,
  bassBoostDb: number
): Promise<{
  sampleRate: number;
  channels: number;
  leftPcm: Int16Array;
  rightPcm?: Int16Array;
}> {
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const decodeCtx = new AudioCtx();

  try {
    const copiedBuffer = wavBytes.slice().buffer;
    const decoded = await decodeCtx.decodeAudioData(copiedBuffer);

    const offlineCtx = new OfflineAudioContext(
      decoded.numberOfChannels,
      decoded.length,
      decoded.sampleRate
    );

    const source = offlineCtx.createBufferSource();
    source.buffer = decoded;

    const bassFilter = offlineCtx.createBiquadFilter();
    bassFilter.type = "lowshelf";
    bassFilter.frequency.value = 120;
    bassFilter.gain.value = bassBoostDb;

    // Gentle safety limiter prevents digital clipping when boosting bass up to +12 dB
    const limiter = offlineCtx.createDynamicsCompressor();
    limiter.threshold.value = -1.5;
    limiter.knee.value = 4;
    limiter.ratio.value = 12;
    limiter.attack.value = 0.002;
    limiter.release.value = 0.05;

    source.connect(bassFilter);
    bassFilter.connect(limiter);
    limiter.connect(offlineCtx.destination);
    source.start(0);

    const rendered = await offlineCtx.startRendering();
    const channels = rendered.numberOfChannels;
    const leftPcm = float32ToInt16(rendered.getChannelData(0));
    const rightPcm =
      channels >= 2 ? float32ToInt16(rendered.getChannelData(1)) : undefined;

    return {
      sampleRate: rendered.sampleRate,
      channels,
      leftPcm,
      rightPcm,
    };
  } finally {
    await decodeCtx.close().catch(() => {});
  }
}

export async function convertWavBase64ToMp3Blob(
  wavBase64: string,
  fallbackSampleRate = 24000,
  fallbackChannels = 1,
  bassBoostDb = 0
): Promise<Blob> {
  const lame = await ensureLameJs();
  const wavBytes = base64ToUint8Array(wavBase64);

  let sampleRate = fallbackSampleRate;
  let channels = fallbackChannels;
  let leftPcm: Int16Array;
  let rightPcm: Int16Array | undefined;

  if (bassBoostDb > 0) {
    const boosted = await applyLowshelfBassBoost(wavBytes, bassBoostDb);
    sampleRate = boosted.sampleRate;
    channels = boosted.channels;
    leftPcm = boosted.leftPcm;
    rightPcm = boosted.rightPcm;
  } else {
    const dataView = new DataView(
      wavBytes.buffer,
      wavBytes.byteOffset,
      wavBytes.byteLength
    );
    const header = lame.WavHeader.readHeader(dataView);
    channels = header?.channels || fallbackChannels;
    sampleRate = header?.sampleRate || fallbackSampleRate;
    const dataOffset = header?.dataOffset ?? (wavBytes.length > 44 ? 44 : 0);
    const dataLen = header?.dataLen ?? wavBytes.length - dataOffset;

    const pcmByteLength = Math.max(0, Math.min(dataLen, wavBytes.length - dataOffset));
    const totalInt16Samples = Math.floor(pcmByteLength / 2);

    const alignedBytes = wavBytes.slice(dataOffset, dataOffset + totalInt16Samples * 2);
    const pcmSamples = new Int16Array(alignedBytes.buffer);

    if (channels === 2) {
      const frameCount = Math.floor(pcmSamples.length / 2);
      leftPcm = new Int16Array(frameCount);
      rightPcm = new Int16Array(frameCount);
      for (let i = 0; i < frameCount; i++) {
        leftPcm[i] = pcmSamples[i * 2];
        rightPcm[i] = pcmSamples[i * 2 + 1];
      }
    } else {
      leftPcm = pcmSamples;
    }
  }

  const mp3Encoder = new lame.Mp3Encoder(channels, sampleRate, 128);
  const mp3Chunks: BlobPart[] = [];
  const blockSize = 1152;

  if (channels === 2 && rightPcm) {
    for (let i = 0; i < leftPcm.length; i += blockSize) {
      const leftChunk = leftPcm.subarray(i, i + blockSize);
      const rightChunk = rightPcm.subarray(i, i + blockSize);
      const encoded = mp3Encoder.encodeBuffer(leftChunk, rightChunk);
      if (encoded.length > 0) {
        mp3Chunks.push(new Uint8Array(encoded));
      }
    }
  } else {
    for (let i = 0; i < leftPcm.length; i += blockSize) {
      const chunk = leftPcm.subarray(i, i + blockSize);
      const encoded = mp3Encoder.encodeBuffer(chunk);
      if (encoded.length > 0) {
        mp3Chunks.push(new Uint8Array(encoded));
      }
    }
  }

  const endChunk = mp3Encoder.flush();
  if (endChunk.length > 0) {
    mp3Chunks.push(new Uint8Array(endChunk));
  }

  return new Blob(mp3Chunks, { type: "audio/mpeg" });
}
