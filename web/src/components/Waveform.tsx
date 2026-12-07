import { useEffect, useRef } from 'react';

export function Waveform({ stream }: { stream: MediaStream | null }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const painter = canvas.getContext('2d');
    if (!painter) return;
    let animation = 0;
    let context: AudioContext | undefined;
    let analyser: AnalyserNode | undefined;
    let source: MediaStreamAudioSourceNode | undefined;
    let values: Uint8Array<ArrayBuffer> | undefined;
    if (stream && window.AudioContext) {
      context = new AudioContext();
      analyser = context.createAnalyser(); analyser.fftSize = 256;
      source = context.createMediaStreamSource(stream); source.connect(analyser);
      values = new Uint8Array(analyser.frequencyBinCount);
      void context.resume().catch(() => {});
    }
    const draw = () => {
      const width = canvas.clientWidth || 320;
      const height = canvas.clientHeight || 62;
      const ratio = window.devicePixelRatio || 1;
      if (canvas.width !== width * ratio || canvas.height !== height * ratio) {
        canvas.width = width * ratio; canvas.height = height * ratio;
      }
      painter.setTransform(ratio, 0, 0, ratio, 0, 0);
      painter.clearRect(0, 0, width, height);
      if (analyser && values) analyser.getByteFrequencyData(values);
      const bars = 54, gap = width / bars;
      painter.lineWidth = 3; painter.lineCap = 'round';
      for (let i = 0; i < bars; i++) {
        const value = values ? values[Math.floor(i * values.length / bars)] / 255 : 0;
        const bar = Math.max(2, value * (height - 8));
        painter.strokeStyle = stream ? '#b47753' : '#d9d6cd';
        painter.beginPath(); painter.moveTo(i * gap + gap / 2, (height - bar) / 2); painter.lineTo(i * gap + gap / 2, (height + bar) / 2); painter.stroke();
      }
      if (stream) animation = requestAnimationFrame(draw);
    };
    draw();
    const resize = new ResizeObserver(() => { if (!stream) draw(); }); resize.observe(canvas);
    return () => { cancelAnimationFrame(animation); resize.disconnect(); source?.disconnect(); if (context) void context.close(); };
  }, [stream]);
  return <canvas ref={canvasRef} className="waveform" role="img" aria-label={stream ? 'Live microphone level' : 'Microphone is not recording'} />;
}
