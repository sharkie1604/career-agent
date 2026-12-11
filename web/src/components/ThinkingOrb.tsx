import { useEffect, useRef } from "react";

export type OrbMode = "idle" | "typing" | "thinking";

interface ThinkingOrbProps {
  mode: OrbMode;
  intensity: number; // 0..1
  hasKey: boolean;
}

interface OrbParticle {
  // Base 3D unit sphere point
  sx: number;
  sy: number;
  sz: number;
  // Target 3D structured lattice/ring point
  lx: number;
  ly: number;
  lz: number;
  // Visual attributes
  size: number;
  isAccent: boolean;
  phase: number;
}

const PARTICLE_COUNT = 640;

function createParticles(): OrbParticle[] {
  const particles: OrbParticle[] = [];
  const goldenAngle = Math.PI * (3 - Math.sqrt(5));

  for (let i = 0; i < PARTICLE_COUNT; i += 1) {
    const t = i / (PARTICLE_COUNT - 1);
    const sy = 1 - 2 * t;
    const radiusAtY = Math.sqrt(Math.max(0, 1 - sy * sy));
    const theta = goldenAngle * i;

    const sx = Math.cos(theta) * radiusAtY;
    const sz = Math.sin(theta) * radiusAtY;

    // Structured lattice target: 3 tilted orbital rings + inner cubic lattice
    let lx = sx;
    let ly = sy;
    let lz = sz;

    if (i < PARTICLE_COUNT * 0.65) {
      const ringIndex = i % 3;
      const ringAngle = (i / (PARTICLE_COUNT * 0.65)) * Math.PI * 2 * 3;
      const r = ringIndex === 0 ? 0.92 : ringIndex === 1 ? 0.72 : 0.52;
      const rx = Math.cos(ringAngle) * r;
      const ry = Math.sin(ringAngle) * r * 0.34;
      const rz = Math.sin(ringAngle) * r * 0.94;
      if (ringIndex === 0) {
        lx = rx;
        ly = ry;
        lz = rz;
      } else if (ringIndex === 1) {
        lx = ry;
        ly = rx;
        lz = rz;
      } else {
        lx = rx * 0.85 - ry * 0.5;
        ly = rx * 0.5 + ry * 0.85;
        lz = rz;
      }
    } else {
      // Quantize remaining particles onto a crisp architectural grid inside the orb
      const gx = (Math.round(sx * 4) / 4) * 0.78;
      const gy = (Math.round(sy * 4) / 4) * 0.78;
      const gz = (Math.round(sz * 4) / 4) * 0.78;
      lx = gx;
      ly = gy;
      lz = gz;
    }

    particles.push({
      sx,
      sy,
      sz,
      lx,
      ly,
      lz,
      size: i % 9 === 0 ? 2.0 : 1.35,
      isAccent: i % 7 === 0,
      phase: (i * 0.37) % (Math.PI * 2),
    });
  }

  return particles;
}

export function ThinkingOrb({ mode, intensity, hasKey }: ThinkingOrbProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const modeRef = useRef<OrbMode>(mode);
  const intensityRef = useRef<number>(intensity);

  useEffect(() => {
    modeRef.current = mode;
    intensityRef.current = intensity;
  }, [mode, intensity]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const particles = createParticles();
    const reducedMotion = window.matchMedia(
      "(prefers-reduced-motion: reduce)",
    ).matches;

    let width = 360;
    let height = 360;
    let dpr = Math.min(window.devicePixelRatio || 1, 2);

    const updateSize = () => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        width = rect.width;
        height = rect.height;
        dpr = Math.min(window.devicePixelRatio || 1, 2);
        canvas.width = Math.round(width * dpr);
        canvas.height = Math.round(height * dpr);
      }
    };

    updateSize();
    const observer = new ResizeObserver(updateSize);
    observer.observe(canvas);

    let rotY = 0.4;
    let rotX = 0.28;
    let morph = 0;
    let pointerX = 0;
    let pointerY = 0;
    let isHovered = false;
    let rafId = 0;
    let lastTime = performance.now();

    const handlePointerMove = (e: PointerEvent) => {
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      pointerX = ((e.clientX - rect.left) / rect.width - 0.5) * 2;
      pointerY = ((e.clientY - rect.top) / rect.height - 0.5) * 2;
      isHovered = true;
    };

    const handlePointerLeave = () => {
      isHovered = false;
      pointerX = 0;
      pointerY = 0;
    };

    canvas.addEventListener("pointermove", handlePointerMove);
    canvas.addEventListener("pointerleave", handlePointerLeave);

    const renderFrame = (now: number) => {
      const dt = Math.min((now - lastTime) / 1000, 0.05);
      lastTime = now;

      const currentMode = modeRef.current;
      const targetIntensity = Math.max(
        intensityRef.current,
        isHovered ? 0.55 : 0,
      );
      const targetMorph =
        currentMode === "thinking"
          ? 0.92
          : currentMode === "typing"
            ? 0.35 + targetIntensity * 0.45
            : isHovered
              ? 0.35
              : 0;

      morph += (targetMorph - morph) * Math.min(1, dt * 4.5);

      const speed =
        currentMode === "thinking"
          ? 0.78
          : currentMode === "typing"
            ? 0.42
            : 0.18;
      if (!reducedMotion) {
        rotY += dt * speed;
        rotX += (0.28 + pointerY * 0.25 - rotX) * Math.min(1, dt * 3);
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const cx = width / 2;
      const cy = height / 2;
      const radius = Math.min(width, height) * 0.37;

      // Subtle architectural wireframe guides appear as morph rises (matching Forma AI frames 00:02-00:03)
      if (morph > 0.12) {
        const frameAlpha = (morph - 0.12) * 0.22;
        const boxSize = radius * 1.92;
        ctx.save();
        ctx.strokeStyle = `rgba(244, 244, 245, ${frameAlpha.toFixed(3)})`;
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 5]);
        ctx.strokeRect(
          cx - boxSize / 2,
          cy - boxSize / 2,
          boxSize,
          boxSize,
        );
        ctx.beginPath();
        ctx.arc(cx, cy, radius * 1.06, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }

      const cosY = Math.cos(rotY + pointerX * 0.35);
      const sinY = Math.sin(rotY + pointerX * 0.35);
      const cosX = Math.cos(rotX);
      const sinX = Math.sin(rotX);

      const projected: Array<{
        x: number;
        y: number;
        z: number;
        size: number;
        alpha: number;
        isAccent: boolean;
      }> = [];

      const tSec = now * 0.001;

      for (let i = 0; i < particles.length; i += 1) {
        const p = particles[i]!;
        const drift = reducedMotion
          ? 0
          : Math.sin(tSec * 1.2 + p.phase) * 0.025 * (1 - morph * 0.7);

        const bx = p.sx * (1 - morph) + p.lx * morph + drift;
        const by = p.sy * (1 - morph) + p.ly * morph;
        const bz = p.sz * (1 - morph) + p.lz * morph;

        // Rotate around Y then X
        const x1 = bx * cosY - bz * sinY;
        const z1 = bx * sinY + bz * cosY;
        const y2 = by * cosX - z1 * sinX;
        const z2 = by * sinX + z1 * cosX;

        const perspective = 2.6 / (2.6 - z2);
        const px = cx + x1 * radius * perspective;
        const py = cy + y2 * radius * perspective;

        const depthAlpha = Math.max(0.14, Math.min(0.92, (z2 + 1.15) * 0.45));

        projected.push({
          x: px,
          y: py,
          z: z2,
          size: p.size * (0.75 + perspective * 0.25),
          alpha: depthAlpha,
          isAccent: p.isAccent,
        });
      }

      projected.sort((a, b) => a.z - b.z);

      for (let i = 0; i < projected.length; i += 1) {
        const pt = projected[i]!;
        if (pt.isAccent) {
          ctx.fillStyle = `rgba(217, 130, 91, ${Math.min(1, pt.alpha * 1.05).toFixed(3)})`;
        } else {
          ctx.fillStyle = `rgba(244, 244, 245, ${pt.alpha.toFixed(3)})`;
        }
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, pt.size, 0, Math.PI * 2);
        ctx.fill();
      }

      if (!reducedMotion) {
        rafId = window.requestAnimationFrame(renderFrame);
      }
    };

    if (reducedMotion) {
      renderFrame(performance.now());
    } else {
      rafId = window.requestAnimationFrame(renderFrame);
    }

    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      observer.disconnect();
      canvas.removeEventListener("pointermove", handlePointerMove);
      canvas.removeEventListener("pointerleave", handlePointerLeave);
    };
  }, []);

  const telemetryText =
    mode === "thinking"
      ? "03 / GROUNDING POSTINGS · STAGE 3 SCORING"
      : mode === "typing"
        ? "02 / STRUCTURING FILTERS · VECTOR + FTS"
        : hasKey
          ? "01 / READY FOR QUERY · HYBRID RRF + PGVECTOR"
          : "01 / STANDBY · CONFIGURE BYOK KEY TO SEARCH";

  const pctValue =
    mode === "thinking"
      ? 100
      : mode === "typing"
        ? Math.min(95, Math.max(24, Math.round(intensity * 100)))
        : 12;

  return (
    <div className="hero-right">
      <div className="orb-stage">
        <canvas
          ref={canvasRef}
          className="orb-canvas"
          aria-label="Interactive particle orb representing hybrid retrieval state"
          role="img"
        />
      </div>

      <div className="telemetry-bar" aria-live="polite">
        <span
          className={
            mode === "idle"
              ? "telemetry-dot"
              : "telemetry-dot telemetry-dot--active"
          }
          aria-hidden="true"
        />
        <span className="telemetry-track" aria-hidden="true">
          <span
            className="telemetry-fill"
            style={{ width: `${pctValue}%` }}
          />
        </span>
        <span className="telemetry-label" translate="no">
          {telemetryText}
        </span>
        <span className="telemetry-pct">{pctValue}%</span>
      </div>
    </div>
  );
}
