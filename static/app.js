const canvas = document.getElementById("draw-canvas");
const ctx = canvas.getContext("2d");
const predictBtn = document.getElementById("predict-btn");
const clearBtn = document.getElementById("clear-btn");
const predValue = document.getElementById("pred-value");
const barsContainer = document.getElementById("bars");
const siuuuBanner = document.getElementById("siuuu-banner");
const ronaldoImage = document.getElementById("ronaldo-image");
const siuuuOverlay = document.getElementById("siuuu-overlay");
const ronaldoOverlayImage = document.getElementById("ronaldo-overlay-image");

const siuuuAudioPrimary = new Audio("/static/siuuu_real.mp3");
const siuuuAudioFallback = new Audio("/static/siuuu.wav");
siuuuAudioPrimary.preload = "auto";
siuuuAudioFallback.preload = "auto";

let overlayTimer = null;
let audioContext = null;

function getAudioContext() {
  if (!audioContext) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) {
      return null;
    }
    audioContext = new AudioCtx();
  }
  return audioContext;
}

function createImpulseResponse(ctx, durationSec = 1.9, decay = 2.2) {
  const sampleRate = ctx.sampleRate;
  const length = Math.floor(sampleRate * durationSec);
  const impulse = ctx.createBuffer(2, length, sampleRate);

  for (let channel = 0; channel < 2; channel += 1) {
    const buffer = impulse.getChannelData(channel);
    for (let i = 0; i < length; i += 1) {
      const t = i / length;
      const env = Math.pow(1 - t, decay);
      buffer[i] = (Math.random() * 2 - 1) * env;
    }
  }
  return impulse;
}

function ensureStadiumChain(audioEl) {
  if (audioEl._stadiumWired) {
    return;
  }

  const ctx = getAudioContext();
  if (!ctx) {
    return;
  }

  const source = ctx.createMediaElementSource(audioEl);
  const input = ctx.createGain();
  const dry = ctx.createGain();
  const wet = ctx.createGain();
  const master = ctx.createGain();

  const highpass = ctx.createBiquadFilter();
  highpass.type = "highpass";
  highpass.frequency.value = 220;

  const delay = ctx.createDelay(0.4);
  delay.delayTime.value = 0.075;

  const feedback = ctx.createGain();
  feedback.gain.value = 0.28;

  const convolver = ctx.createConvolver();
  convolver.buffer = createImpulseResponse(ctx, 2.1, 2.5);

  const lowpass = ctx.createBiquadFilter();
  lowpass.type = "lowpass";
  lowpass.frequency.value = 4300;

  dry.gain.value = 0.65;
  wet.gain.value = 0.95;
  master.gain.value = 0.92;

  source.connect(input);
  input.connect(dry);
  dry.connect(master);

  input.connect(highpass);
  highpass.connect(delay);
  delay.connect(convolver);
  convolver.connect(lowpass);
  lowpass.connect(wet);
  wet.connect(master);

  delay.connect(feedback);
  feedback.connect(delay);

  master.connect(ctx.destination);

  audioEl._stadiumWired = true;
}

async function playWithStadiumEffects(audioEl) {
  const ctx = getAudioContext();
  if (ctx && ctx.state === "suspended") {
    await ctx.resume();
  }

  ensureStadiumChain(audioEl);
  audioEl.currentTime = 0;
  return audioEl.play();
}

function speakSiuuu() {
  if (!("speechSynthesis" in window)) {
    return;
  }
  const utterance = new SpeechSynthesisUtterance("Siuuuuu!");
  utterance.lang = "en-US";
  utterance.rate = 0.95;
  utterance.pitch = 0.9;
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(utterance);
}

function triggerSiuuuMode() {
  siuuuBanner.classList.add("active");
  siuuuOverlay.classList.add("active");
  siuuuOverlay.setAttribute("aria-hidden", "false");
  if (overlayTimer) {
    clearTimeout(overlayTimer);
  }
  overlayTimer = setTimeout(() => {
    siuuuOverlay.classList.remove("active");
    siuuuOverlay.setAttribute("aria-hidden", "true");
  }, 2400);

  playWithStadiumEffects(siuuuAudioPrimary).catch(() => {
    playWithStadiumEffects(siuuuAudioFallback).catch(() => {
      speakSiuuu();
    });
  });
}

function stopSiuuuMode() {
  siuuuBanner.classList.remove("active");
  siuuuOverlay.classList.remove("active");
  siuuuOverlay.setAttribute("aria-hidden", "true");
  if (overlayTimer) {
    clearTimeout(overlayTimer);
    overlayTimer = null;
  }
  siuuuAudioPrimary.pause();
  siuuuAudioFallback.pause();
  siuuuAudioPrimary.currentTime = 0;
  siuuuAudioFallback.currentTime = 0;
}

ctx.fillStyle = "black";
ctx.fillRect(0, 0, canvas.width, canvas.height);
ctx.strokeStyle = "white";
ctx.lineWidth = 20;
ctx.lineCap = "round";
ctx.lineJoin = "round";

let drawing = false;

function buildBars() {
  for (let i = 0; i < 10; i += 1) {
    const row = document.createElement("div");
    row.className = "bar-row";

    const label = document.createElement("span");
    label.textContent = String(i);

    const track = document.createElement("div");
    track.className = "bar-track";

    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.id = `bar-${i}`;
    track.appendChild(fill);

    const score = document.createElement("span");
    score.textContent = "0.0%";
    score.id = `score-${i}`;

    row.append(label, track, score);
    barsContainer.appendChild(row);
  }
}

function getPoint(event) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;

  const clientX = event.touches ? event.touches[0].clientX : event.clientX;
  const clientY = event.touches ? event.touches[0].clientY : event.clientY;

  return {
    x: (clientX - rect.left) * scaleX,
    y: (clientY - rect.top) * scaleY,
  };
}

function startDraw(event) {
  drawing = true;
  const p = getPoint(event);
  ctx.beginPath();
  ctx.moveTo(p.x, p.y);
}

function draw(event) {
  if (!drawing) {
    return;
  }
  event.preventDefault();
  const p = getPoint(event);
  ctx.lineTo(p.x, p.y);
  ctx.stroke();
}

function stopDraw() {
  drawing = false;
}

function clearCanvas() {
  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  predValue.textContent = "-";
  stopSiuuuMode();
  for (let i = 0; i < 10; i += 1) {
    document.getElementById(`bar-${i}`).style.width = "0%";
    document.getElementById(`score-${i}`).textContent = "0.0%";
  }
}

async function predict() {
  const image = canvas.toDataURL("image/png");
  const response = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image }),
  });

  if (!response.ok) {
    const err = await response.json();
    throw new Error(err.error || "Prediction failed");
  }

  return response.json();
}

function updatePrediction(result) {
  predValue.textContent = result.prediction;
  if (result.prediction === 7) {
    triggerSiuuuMode();
  } else {
    stopSiuuuMode();
  }

  result.probabilities.forEach((p, i) => {
    const pct = (p * 100).toFixed(1);
    document.getElementById(`bar-${i}`).style.width = `${pct}%`;
    document.getElementById(`score-${i}`).textContent = `${pct}%`;
  });
}

ronaldoImage.addEventListener("error", () => {
  ronaldoImage.style.display = "none";
});

ronaldoOverlayImage.addEventListener("error", () => {
  ronaldoOverlayImage.style.display = "none";
});

canvas.addEventListener("mousedown", startDraw);
canvas.addEventListener("mousemove", draw);
window.addEventListener("mouseup", stopDraw);
canvas.addEventListener("touchstart", startDraw, { passive: false });
canvas.addEventListener("touchmove", draw, { passive: false });
window.addEventListener("touchend", stopDraw);

predictBtn.addEventListener("click", async () => {
  try {
    predictBtn.disabled = true;
    predictBtn.textContent = "Predicting...";
    const result = await predict();
    updatePrediction(result);
  } catch (error) {
    alert(error.message);
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = "Predict";
  }
});

clearBtn.addEventListener("click", clearCanvas);

buildBars();
