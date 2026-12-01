/**
 * Voice-Based Authentication System - Audio Recorder & WAV Encoder
 * Captures microphone audio using the browser MediaRecorder API (with Web Audio API
 * analyser for live visualization), converts recorded audio to 16-bit PCM WAV (16kHz mono),
 * and provides API communication helpers.
 */

class VoiceRecorder {
  constructor(options = {}) {
    this.targetSampleRate = options.sampleRate || 16000;
    this.onStateChange = options.onStateChange || null;
    this.onVisualizerTick = options.onVisualizerTick || null;
    this.onPermissionError = options.onPermissionError || null;

    this.audioContext = null;
    this.mediaStream = null;
    this.mediaRecorder = null;
    this.mediaChunks = [];
    this.sourceNode = null;
    this.analyserNode = null;
    this.processorNode = null;
    this.pcmChunks = [];
    this.isRecording = false;
    this.recordedBlob = null;
    this.startTime = null;
    this.usingMediaRecorder = false;
  }

  /**
   * Request microphone permission and initialize MediaRecorder + AnalyserNode.
   */
  async init() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Your browser does not support microphone audio capture.");
    }

    try {
      this.mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
    } catch (err) {
      let friendlyMsg = err.message || "Microphone access failed.";
      if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
        friendlyMsg = "Microphone permission was denied. Please allow microphone access in your browser settings and try again.";
      } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
        friendlyMsg = "No microphone device was found. Please connect a microphone and try again.";
      } else if (err.name === "NotReadableError") {
        friendlyMsg = "Microphone is currently in use by another application.";
      }
      if (this.onPermissionError) this.onPermissionError(friendlyMsg);
      throw new Error(friendlyMsg);
    }

    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    this.audioContext = new AudioContextClass();
    if (this.audioContext.state === "suspended") {
      await this.audioContext.resume();
    }

    this.sourceNode = this.audioContext.createMediaStreamSource(this.mediaStream);
    this.analyserNode = this.audioContext.createAnalyser();
    this.analyserNode.fftSize = 256;
    this.sourceNode.connect(this.analyserNode);

    // Prefer MediaRecorder API when supported
    if (typeof MediaRecorder !== "undefined") {
      const preferredTypes = [
        "audio/webm;codecs=opus",
        "audio/webm",
        "audio/ogg;codecs=opus",
        "audio/mp4",
      ];
      let chosenMime = "";
      for (const mime of preferredTypes) {
        if (MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(mime)) {
          chosenMime = mime;
          break;
        }
      }
      this.mediaRecorder = chosenMime
        ? new MediaRecorder(this.mediaStream, { mimeType: chosenMime })
        : new MediaRecorder(this.mediaStream);
      this.usingMediaRecorder = true;
    } else {
      // Fallback for legacy browsers without MediaRecorder
      this.usingMediaRecorder = false;
      const bufferSize = 4096;
      this.processorNode = this.audioContext.createScriptProcessor(bufferSize, 1, 1);
      this.analyserNode.connect(this.processorNode);
      this.processorNode.connect(this.audioContext.destination);
      this.processorNode.onaudioprocess = (e) => {
        if (!this.isRecording) return;
        this.pcmChunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
      };
    }

    return true;
  }

  /**
   * Start recording audio.
   */
  async start() {
    if (!this.mediaStream || !this.audioContext || this.audioContext.state === "closed") {
      await this.init();
    } else if (this.audioContext.state === "suspended") {
      await this.audioContext.resume();
    }

    this.mediaChunks = [];
    this.pcmChunks = [];
    this.recordedBlob = null;
    this.isRecording = true;
    this.startTime = Date.now();

    if (this.usingMediaRecorder && this.mediaRecorder) {
      this.mediaRecorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          this.mediaChunks.push(event.data);
        }
      };
      this.mediaRecorder.start(100);
    }

    if (this.onStateChange) this.onStateChange("recording");
    this._startVisualizerLoop();
  }

  /**
   * Stop recording audio, decode MediaRecorder blob, and export 16kHz 16-bit PCM WAV Blob.
   */
  async stop() {
    if (!this.isRecording) return null;
    this.isRecording = false;

    let wavBlob = null;

    if (this.usingMediaRecorder && this.mediaRecorder && this.mediaRecorder.state !== "inactive") {
      const rawBlob = await new Promise((resolve) => {
        this.mediaRecorder.onstop = () => {
          const mimeType = this.mediaRecorder.mimeType || "audio/webm";
          resolve(new Blob(this.mediaChunks, { type: mimeType }));
        };
        this.mediaRecorder.stop();
      });

      try {
        wavBlob = await this._blobTo16kWav(rawBlob);
      } catch (_err) {
        // Fallback: send raw MediaRecorder blob if decodeAudioData is unavailable
        wavBlob = rawBlob;
      }
    } else {
      const totalLength = this.pcmChunks.reduce((acc, chunk) => acc + chunk.length, 0);
      const merged = new Float32Array(totalLength);
      let offset = 0;
      for (const chunk of this.pcmChunks) {
        merged.set(chunk, offset);
        offset += chunk.length;
      }
      const resampled = this._resampleAudio(
        merged,
        this.audioContext ? this.audioContext.sampleRate : this.targetSampleRate,
        this.targetSampleRate
      );
      wavBlob = this._encodeWav(resampled, this.targetSampleRate);
    }

    this.recordedBlob = wavBlob;

    // Release microphone hardware tracks cleanly
    this._releaseTracks();

    if (this.onStateChange) this.onStateChange("stopped");
    return this.recordedBlob;
  }

  /**
   * Release microphone stream & audio context resources.
   */
  _releaseTracks() {
    if (this.mediaStream) {
      this.mediaStream.getTracks().forEach((track) => track.stop());
      this.mediaStream = null;
    }
    if (this.processorNode) {
      try {
        this.processorNode.disconnect();
      } catch (_e) {}
      this.processorNode = null;
    }
    this.mediaRecorder = null;
  }

  /**
   * Decode a MediaRecorder Blob and re-encode as mono 16kHz 16-bit PCM WAV.
   */
  async _blobTo16kWav(blob) {
    const arrayBuffer = await blob.arrayBuffer();
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    const decodeCtx = new AudioContextClass();
    try {
      const audioBuffer = await decodeCtx.decodeAudioData(arrayBuffer);
      const numChannels = audioBuffer.numberOfChannels;
      const length = audioBuffer.length;
      const mono = new Float32Array(length);

      for (let ch = 0; ch < numChannels; ch++) {
        const channelData = audioBuffer.getChannelData(ch);
        for (let i = 0; i < length; i++) {
          mono[i] += channelData[i] / numChannels;
        }
      }

      const resampled = this._resampleAudio(mono, audioBuffer.sampleRate, this.targetSampleRate);
      return this._encodeWav(resampled, this.targetSampleRate);
    } finally {
      if (decodeCtx.state !== "closed") {
        await decodeCtx.close();
      }
    }
  }

  /**
   * Resample float32 buffer from sourceRate to targetRate using linear interpolation.
   */
  _resampleAudio(buffer, sourceRate, targetRate) {
    if (sourceRate === targetRate || targetRate <= 0) {
      return buffer;
    }
    const ratio = sourceRate / targetRate;
    const newLength = Math.max(1, Math.round(buffer.length / ratio));
    const result = new Float32Array(newLength);
    let offsetResult = 0;
    let offsetBuffer = 0;

    while (offsetResult < result.length) {
      const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
      let accum = 0;
      let count = 0;
      for (let i = offsetBuffer; i < nextOffsetBuffer && i < buffer.length; i++) {
        accum += buffer[i];
        count++;
      }
      result[offsetResult] = count > 0 ? accum / count : 0;
      offsetResult++;
      offsetBuffer = nextOffsetBuffer;
    }
    return result;
  }

  /**
   * Encode 16-bit PCM WAV audio file with RIFF header.
   */
  _encodeWav(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);

    this._writeString(view, 0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    this._writeString(view, 8, "WAVE");
    this._writeString(view, 12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    this._writeString(view, 36, "data");
    view.setUint32(40, samples.length * 2, true);

    let index = 44;
    for (let i = 0; i < samples.length; i++) {
      let s = Math.max(-1, Math.min(1, samples[i]));
      s = s < 0 ? s * 0x8000 : s * 0x7fff;
      view.setInt16(index, s, true);
      index += 2;
    }

    return new Blob([buffer], { type: "audio/wav" });
  }

  _writeString(view, offset, string) {
    for (let i = 0; i < string.length; i++) {
      view.setUint8(offset + i, string.charCodeAt(i));
    }
  }

  _startVisualizerLoop() {
    const update = () => {
      if (!this.isRecording) return;
      if (this.analyserNode && this.onVisualizerTick) {
        const dataArray = new Uint8Array(this.analyserNode.frequencyBinCount);
        this.analyserNode.getByteFrequencyData(dataArray);
        this.onVisualizerTick(dataArray);
      }
      requestAnimationFrame(update);
    };
    requestAnimationFrame(update);
  }
}

/**
 * Voice API Client methods
 */
const VoiceAuthAPI = {
  async enroll(audioBlob) {
    const formData = new FormData();
    const ext = audioBlob.type && audioBlob.type.includes("webm") ? "webm" : "wav";
    formData.append("audio", audioBlob, `enrollment.${ext}`);

    const response = await fetch("/voice/enroll", {
      method: "POST",
      body: formData,
    });
    return await response.json();
  },

  async verify(audioBlob, username = null) {
    const formData = new FormData();
    const ext = audioBlob.type && audioBlob.type.includes("webm") ? "webm" : "wav";
    formData.append("audio", audioBlob, `verification.${ext}`);
    if (username) {
      formData.append("username", username);
    }

    const response = await fetch("/verify", {
      method: "POST",
      body: formData,
    });
    return await response.json();
  },

  async reset() {
    const response = await fetch("/voice/reset", {
      method: "POST",
    });
    return await response.json();
  },

  async checkStatus(username = null) {
    const url = username
      ? `/voice/status?username=${encodeURIComponent(username)}`
      : `/voice/status`;
    const response = await fetch(url);
    return await response.json();
  },

  async getChallengePhrase() {
    const response = await fetch("/voice/challenge");
    return await response.json();
  },
};

window.VoiceRecorder = VoiceRecorder;
window.VoiceAuthAPI = VoiceAuthAPI;
