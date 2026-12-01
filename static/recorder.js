/**
 * Voice-Based Authentication System - Browser microphone capture (deliverable 7).
 *
 * Uses the MediaRecorder API to capture the microphone, an AnalyserNode for
 * the live spectrum, and encodes the result as a 16-bit PCM mono WAV file at
 * 16 kHz before uploading it to the Flask backend.
 */

class VoiceRecorder {
  constructor(options = {}) {
    this.targetSampleRate = options.sampleRate || 16000;
    this.onStateChange = options.onStateChange || null;
    this.onVisualizerTick = options.onVisualizerTick || null;

    this.audioContext = null;
    this.mediaStream = null;
    this.sourceNode = null;
    this.analyserNode = null;
    this.mediaRecorder = null;

    this.audioChunks = [];
    this.recordedBlob = null;
    this.isRecording = false;
    this.startTime = null;
    this.visualizerFrame = null;
  }

  /** Ask for microphone permission and prepare MediaRecorder + analyser. */
  async init() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("Your browser does not support microphone audio capture.");
    }
    if (typeof MediaRecorder === "undefined") {
      throw new Error("Your browser does not support the MediaRecorder API.");
    }

    this.mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });

    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    this.audioContext = new AudioContextClass();
    if (this.audioContext.state === "suspended") {
      await this.audioContext.resume();
    }

    this.sourceNode = this.audioContext.createMediaStreamSource(this.mediaStream);
    this.analyserNode = this.audioContext.createAnalyser();
    this.analyserNode.fftSize = 256;
    this.sourceNode.connect(this.analyserNode);

    // Pick a container the browser can both record and decode back to PCM.
    const candidates = [
      "audio/webm;codecs=opus",
      "audio/webm",
      "audio/ogg;codecs=opus",
      "audio/mp4",
    ];
    const mimeType = candidates.find((type) => MediaRecorder.isTypeSupported(type));
    this.mediaRecorder = new MediaRecorder(
      this.mediaStream,
      mimeType ? { mimeType } : undefined,
    );

    this.mediaRecorder.ondataavailable = (event) => {
      if (event.data && event.data.size > 0) {
        this.audioChunks.push(event.data);
      }
    };

    return true;
  }

  /** Start recording the microphone. */
  async start() {
    if (!this.mediaRecorder || !this.mediaStream) {
      await this.init();
    } else if (this.audioContext.state === "suspended") {
      await this.audioContext.resume();
    }

    this.audioChunks = [];
    this.recordedBlob = null;
    this.isRecording = true;
    this.startTime = Date.now();

    // A timeslice guarantees data is delivered even if stop() is called early.
    this.mediaRecorder.start(250);
    if (this.onStateChange) this.onStateChange("recording");
    this._startVisualizerLoop();
  }

  /** Stop recording and return a 16 kHz mono WAV Blob ready for upload. */
  async stop() {
    if (!this.isRecording) return null;
    this.isRecording = false;

    if (this.visualizerFrame !== null) {
      cancelAnimationFrame(this.visualizerFrame);
      this.visualizerFrame = null;
    }
    if (this.onStateChange) this.onStateChange("stopped");

    // Wait for the final dataavailable / stop events from MediaRecorder.
    const stopped = new Promise((resolve) => {
      this.mediaRecorder.onstop = resolve;
    });
    this.mediaRecorder.stop();
    await stopped;

    const rawBlob = new Blob(this.audioChunks, {
      type: this.mediaRecorder.mimeType || "audio/webm",
    });

    // decodeAudioData converts the recorded container to raw float samples and
    // resamples it to the AudioContext's sample rate.
    const samples = await this._decodeToMono(rawBlob);
    const resampled = this._resampleAudio(
      samples,
      this.audioContext.sampleRate,
      this.targetSampleRate,
    );
    this.recordedBlob = this._encodeWav(resampled, this.targetSampleRate);

    this._release();
    return this.recordedBlob;
  }

  /** Decode the recorded blob and downmix all channels to one float array. */
  async _decodeToMono(blob) {
    const encoded = await blob.arrayBuffer();
    const decoded = await this.audioContext.decodeAudioData(encoded);
    const channels = decoded.numberOfChannels;
    const mono = new Float32Array(decoded.length);

    for (let channel = 0; channel < channels; channel++) {
      const data = decoded.getChannelData(channel);
      for (let i = 0; i < mono.length; i++) {
        mono[i] += data[i] / channels;
      }
    }
    return mono;
  }

  /** Linear-interpolation resampler used when the device rate is not 16 kHz. */
  _resampleAudio(buffer, sourceRate, targetRate) {
    if (sourceRate === targetRate || targetRate <= 0) {
      return buffer;
    }
    const ratio = sourceRate / targetRate;
    const newLength = Math.round(buffer.length / ratio);
    const result = new Float32Array(newLength);
    let resultIndex = 0;
    let sourceIndex = 0;

    while (resultIndex < result.length) {
      const nextSourceIndex = Math.round((resultIndex + 1) * ratio);
      let sum = 0;
      let count = 0;
      for (let i = sourceIndex; i < nextSourceIndex && i < buffer.length; i++) {
        sum += buffer[i];
        count++;
      }
      result[resultIndex] = count > 0 ? sum / count : 0;
      resultIndex++;
      sourceIndex = nextSourceIndex;
    }
    return result;
  }

  /** Build a mono 16-bit PCM WAV file (RIFF header + samples). */
  _encodeWav(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);

    this._writeString(view, 0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    this._writeString(view, 8, "WAVE");
    this._writeString(view, 12, "fmt ");
    view.setUint32(16, 16, true); // PCM sub-chunk size
    view.setUint16(20, 1, true); // PCM format
    view.setUint16(22, 1, true); // mono
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true); // byte rate
    view.setUint16(32, 2, true); // block align
    view.setUint16(34, 16, true); // bits per sample
    this._writeString(view, 36, "data");
    view.setUint32(40, samples.length * 2, true);

    let offset = 44;
    for (let i = 0; i < samples.length; i++) {
      let sample = Math.max(-1, Math.min(1, samples[i]));
      sample = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
      view.setInt16(offset, sample, true);
      offset += 2;
    }

    return new Blob([buffer], { type: "audio/wav" });
  }

  _writeString(view, offset, text) {
    for (let i = 0; i < text.length; i++) {
      view.setUint8(offset + i, text.charCodeAt(i));
    }
  }

  _startVisualizerLoop() {
    const draw = () => {
      if (!this.isRecording) return;
      if (this.analyserNode && this.onVisualizerTick) {
        const data = new Uint8Array(this.analyserNode.frequencyBinCount);
        this.analyserNode.getByteFrequencyData(data);
        this.onVisualizerTick(data);
      }
      this.visualizerFrame = requestAnimationFrame(draw);
    };
    this.visualizerFrame = requestAnimationFrame(draw);
  }

  /** Release the microphone and audio graph when a recording is finished. */
  _release() {
    if (this.mediaStream) {
      this.mediaStream.getTracks().forEach((track) => track.stop());
      this.mediaStream = null;
    }
    if (this.sourceNode) {
      this.sourceNode.disconnect();
      this.sourceNode = null;
    }
    if (this.analyserNode) {
      this.analyserNode.disconnect();
      this.analyserNode = null;
    }
    if (this.audioContext) {
      this.audioContext.close().catch(() => {});
      this.audioContext = null;
    }
    this.mediaRecorder = null;
  }
}

/** Browser-side client for the voice endpoints. */
const VoiceAuthAPI = {
  async enroll(audioBlob) {
    const formData = new FormData();
    formData.append("audio", audioBlob, "enrollment.wav");

    const response = await fetch("/voice/enroll", {
      method: "POST",
      body: formData,
    });
    return await response.json();
  },

  async verify(audioBlob, username = null) {
    const formData = new FormData();
    formData.append("audio", audioBlob, "verification.wav");
    if (username) {
      formData.append("username", username);
    }

    const response = await fetch("/voice/verify", {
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
};

window.VoiceRecorder = VoiceRecorder;
window.VoiceAuthAPI = VoiceAuthAPI;
