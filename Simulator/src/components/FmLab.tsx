import { useMemo, useState } from 'react';

const FS = 100000; // sample rate, Hz
const N = 10000; // 0.1 s: whole periods for every slider step, so spectral lines are exact
const AC = 1;
const TAU = 2 * Math.PI;

// Zero-phase windowed-sinc low-pass (circular, since all signals are periodic over N)
function lowpass(x: Float64Array, cutoff: number) {
  const M = 150;
  const h = new Float64Array(2 * M + 1);
  let sum = 0;
  for (let k = -M; k <= M; k++) {
    const sinc = k === 0 ? (2 * cutoff) / FS : Math.sin((TAU * cutoff * k) / FS) / (Math.PI * k);
    h[k + M] = sinc * (0.54 + 0.46 * Math.cos((Math.PI * k) / M));
    sum += h[k + M];
  }
  return x.map((_, n) => {
    let y = 0;
    for (let k = -M; k <= M; k++) y += h[k + M] * x[(n - k + N) % N];
    return y / sum;
  });
}

// Bessel function of the first kind, J_n(beta)
function besselJ(n: number, beta: number) {
  let s = 0;
  for (let i = 0; i <= 400; i++) {
    const t = (Math.PI * i) / 400;
    s += (i === 0 || i === 400 ? 0.5 : 1) * Math.cos(n * t - beta * Math.sin(t));
  }
  return s / 400;
}

// Fixed pseudo-random Gaussian noise so plots do not flicker between renders
const NOISE = (() => {
  let seed = 7;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  return Float64Array.from({ length: N }, () => Math.sqrt(-2 * Math.log(rnd())) * Math.cos(TAU * rnd()));
})();

function simulate(am: number, fm: number, fc: number, kf: number, sigma: number) {
  const t = (n: number) => n / FS;
  const df = kf * am;
  const beta = df / fm;
  const msg = Float64Array.from({ length: N }, (_, n) => am * Math.cos(TAU * fm * t(n)));
  const s = Float64Array.from({ length: N }, (_, n) =>
    AC * Math.cos(TAU * fc * t(n) + beta * Math.sin(TAU * fm * t(n))));
  const r = s.map((v, n) => v + sigma * NOISE[n]);

  // Discriminator: mix to baseband, then differentiate the phase
  const cutoff = Math.min(0.9 * fc, df + 3 * fm + 200);
  const i = lowpass(r.map((v, n) => 2 * v * Math.cos(TAU * fc * t(n))), cutoff);
  const q = lowpass(r.map((v, n) => -2 * v * Math.sin(TAU * fc * t(n))), cutoff);
  const raw = i.map((_, n) => {
    const p = (n - 1 + N) % N;
    return (Math.atan2(q[n] * i[p] - i[n] * q[p], i[n] * i[p] + q[n] * q[p]) * FS) / TAU / kf;
  });
  const rec = lowpass(raw, 2 * fm + 500);

  let err = 0;
  let ref = 0;
  for (let n = 0; n < N; n++) {
    err += (rec[n] - msg[n]) ** 2;
    ref += msg[n] ** 2;
  }

  const carson = 2 * (df + fm);
  const span = Math.max(carson * 0.8, 5 * fm);
  const lines: { f: number; a: number }[] = [];
  for (let k = Math.max(0, Math.floor((fc - span) / 10)); k <= (fc + span) / 10; k++) {
    let re = 0;
    let im = 0;
    for (let n = 0; n < N; n++) {
      const ph = (TAU * ((k * n) % N)) / N;
      re += r[n] * Math.cos(ph);
      im -= r[n] * Math.sin(ph);
    }
    lines.push({ f: k * 10, a: (2 * Math.hypot(re, im)) / N });
  }

  const theory: { f: number; a: number }[] = [];
  const order = Math.ceil(span / fm);
  for (let n = -order; n <= order; n++) theory.push({ f: fc + n * fm, a: AC * Math.abs(besselJ(n, beta)) });

  return { msg, r, rec, df, beta, carson, nrmse: 100 * Math.sqrt(err / ref), lines, theory };
}

function Wave({ title, traces, samples }: {
  title: string;
  traces: { data: Float64Array; color: string; label: string }[];
  samples: number;
}) {
  const peak = Math.max(0.1, ...traces.map((tr) => tr.data.reduce((m, v) => Math.max(m, Math.abs(v)), 0))) * 1.1;
  return (
    <figure className="bg-white border border-slate-200 rounded-lg p-3">
      <figcaption className="flex flex-wrap justify-between gap-2 text-xs text-slate-700 mb-2">
        <span className="font-semibold">{title}</span>
        <span className="flex gap-3">
          {traces.map((tr) => <span key={tr.label} style={{ color: tr.color }}>{tr.label}</span>)}
        </span>
      </figcaption>
      <svg viewBox="0 0 800 140" preserveAspectRatio="none" className="w-full h-36" role="img" aria-label={title}>
        <line x1="0" x2="800" y1="70" y2="70" stroke="#e2e8f0" />
        {traces.map((tr) => (
          <polyline key={tr.label} fill="none" stroke={tr.color} strokeWidth="1.5" vectorEffect="non-scaling-stroke"
            points={Array.from(tr.data.subarray(0, samples), (v, n) =>
              `${(n / (samples - 1)) * 800},${70 - (v / peak) * 68}`).join(' ')} />
        ))}
      </svg>
      <div className="flex justify-between text-[11px] text-slate-500">
        <span>0 ms</span><span>±{peak.toFixed(2)} V</span><span>{((samples / FS) * 1000).toFixed(1)} ms</span>
      </div>
    </figure>
  );
}

export function FmLab() {
  const [p, setP] = useState({ am: 1, fm: 100, fc: 5000, kf: 400, sigma: 0 });
  const sim = useMemo(() => simulate(p.am, p.fm, p.fc, p.kf, p.sigma), [p]);

  const sliders = [
    { key: 'am', label: 'Message amplitude Am', min: 0.2, max: 2, step: 0.1, unit: 'V' },
    { key: 'fm', label: 'Message frequency fm', min: 50, max: 500, step: 10, unit: 'Hz' },
    { key: 'fc', label: 'Carrier frequency fc', min: 4000, max: 8000, step: 100, unit: 'Hz' },
    { key: 'kf', label: 'Frequency sensitivity kf', min: 50, max: 1000, step: 50, unit: 'Hz/V' },
    { key: 'sigma', label: 'Channel noise σ', min: 0, max: 1, step: 0.05, unit: 'V' },
  ] as const;

  const stats = [
    ['Frequency deviation Δf', `${sim.df.toFixed(0)} Hz`],
    ['Modulation index β', sim.beta.toFixed(2)],
    ['Carson bandwidth', `${sim.carson.toFixed(0)} Hz`],
    ['Recovery error (NRMSE)', `${sim.nrmse.toFixed(1)} %`],
  ];

  const lo = sim.lines[0].f;
  const hi = sim.lines[sim.lines.length - 1].f;
  const x = (f: number) => ((f - lo) / (hi - lo)) * 800;
  const peak = Math.max(...sim.lines.map((l) => l.a), 0.1) * 1.1;
  const y = (a: number) => 160 - (a / peak) * 155;
  const samples = Math.round((3 * FS) / p.fm); // three message cycles

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-semibold text-slate-900">Chapter 3: Frequency Modulation</h1>
        <p className="text-xs text-slate-500 mt-0.5">s(t) = Ac cos(2πfc t + β sin 2πfm t), with β = kf Am / fm</p>
      </div>
      <div className="flex flex-col lg:flex-row gap-5 items-start">
        <div className="w-full lg:w-[345px] shrink-0 bg-white border border-slate-200 rounded-lg p-4 space-y-4">
          {sliders.map((s) => (
            <label key={s.key} className="block text-xs text-slate-700">
              <span className="flex justify-between"><span>{s.label}</span><span>{p[s.key]} {s.unit}</span></span>
              <input type="range" className="w-full" min={s.min} max={s.max} step={s.step} value={p[s.key]}
                onChange={(e) => setP({ ...p, [s.key]: Number(e.target.value) })} />
            </label>
          ))}
          <dl className="border-t border-slate-200 pt-3 space-y-1 text-xs">
            {stats.map(([k, v]) => (
              <div key={k} className="flex justify-between"><dt className="text-slate-500">{k}</dt><dd className="font-semibold">{v}</dd></div>
            ))}
          </dl>
        </div>
        <div className="flex-1 w-full min-w-0 space-y-3">
          <Wave title="Message m(t)" samples={samples} traces={[{ data: sim.msg, color: '#2563eb', label: 'm(t)' }]} />
          <Wave title="Received FM signal" samples={samples} traces={[{ data: sim.r, color: '#0f172a', label: 's(t) + noise' }]} />
          <Wave title="Demodulated output" samples={samples} traces={[
            { data: sim.msg, color: '#2563eb', label: 'original' },
            { data: sim.rec, color: '#dc2626', label: 'recovered' },
          ]} />
          <figure className="bg-white border border-slate-200 rounded-lg p-3">
            <figcaption className="text-xs text-slate-700 mb-2">
              <span className="font-semibold">Spectrum.</span> Bars are measured; dots are Ac |Jn(β)|.
            </figcaption>
            <svg viewBox="0 0 800 160" preserveAspectRatio="none" className="w-full h-44" role="img" aria-label="FM amplitude spectrum">
              {sim.lines.map((l) => (
                <line key={l.f} x1={x(l.f)} x2={x(l.f)} y1="160" y2={y(l.a)} stroke="#0f172a" strokeWidth="2" vectorEffect="non-scaling-stroke" />
              ))}
              {sim.theory.filter((l) => l.f >= lo && l.f <= hi).map((l) => (
                <circle key={l.f} cx={x(l.f)} cy={y(l.a)} r="3" fill="#dc2626" />
              ))}
            </svg>
            <div className="flex justify-between text-[11px] text-slate-500">
              <span>{lo} Hz</span><span>fc = {p.fc} Hz</span><span>{hi} Hz</span>
            </div>
          </figure>
        </div>
      </div>
    </div>
  );
}
