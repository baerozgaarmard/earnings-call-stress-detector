import { useCallback, useEffect, useState } from "react";
import { motion } from "motion/react";
import { BarChart } from "@/components/charts/bar-chart";
import { Bar } from "@/components/charts/bar";
import { BarXAxis } from "@/components/charts/bar-x-axis";
import { Gauge } from "@/components/charts/gauge";
import { Grid } from "@/components/charts/grid";
import { ChartTooltip } from "@/components/charts/tooltip/chart-tooltip";

type Segment = {
  start: number;
  end: number;
  text: string;
  f0_mean: number | null;
  f0_std: number | null;
  speech_rate_wpm: number;
  pause_ratio: number;
  energy_mean: number;
  sentiment_neg: number | null;
  stress_score: number;
};

type Analysis = {
  ticker: string;
  call_date: string;
  stress_score: number | null;
  sentiment_unavailable: boolean;
  segments: Segment[];
  returns: {
    return_1d_pct: number | null;
    return_5d_pct: number | null;
    reason: string | null;
    source: string | null;
    base_close?: number;
    base_date?: string;
  };
};

type BacktestRow = {
  ticker: string;
  call_date: string;
  stress_score: number | null;
  return_1d_pct: number | null;
  return_5d_pct: number | null;
};

type Backtest = {
  n_calls: number;
  n_usable: number;
  correlation_stress_vs_return_5d: number | null;
  note: string;
  rows: BacktestRow[];
};

function stressColor(score: number): string {
  if (score >= 66) return "#b91c1c";
  if (score >= 50) return "#b45309";
  return "#15803d";
}

export default function App() {
  const [file, setFile] = useState<File | null>(null);
  const [ticker, setTicker] = useState("AAPL");
  const [callDate, setCallDate] = useState("2025-01-30");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<Analysis | null>(null);
  const [backtest, setBacktest] = useState<Backtest | null>(null);

  const refreshBacktest = useCallback(async () => {
    try {
      const res = await fetch("/api/backtest");
      if (res.ok) setBacktest(await res.json());
    } catch {
      /* backtest panel is secondary; a failed refresh must not block results */
    }
  }, []);

  useEffect(() => {
    void refreshBacktest();
  }, [refreshBacktest]);

  async function analyze(f: File, tick: string, date: string) {
    setBusy(true);
    setError(null);
    try {
      const form = new FormData();
      form.append("file", f);
      form.append("ticker", tick);
      form.append("call_date", date);
      const res = await fetch("/api/analyze", { method: "POST", body: form });
      const body = await res.json();
      if (!res.ok) throw new Error(body.detail ?? `request failed (${res.status})`);
      setResult(body as Analysis);
      await refreshBacktest();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function useSample() {
    setBusy(true);
    setError(null);
    try {
      const res = await fetch("/api/sample");
      if (!res.ok) throw new Error("sample clip unavailable");
      const blob = await res.blob();
      const f = new File([blob], "sample_call.wav", { type: "audio/wav" });
      setFile(f);
      setTicker("AAPL");
      setCallDate("2025-01-30");
      await analyze(f, "AAPL", "2025-01-30");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  }

  const segmentBars = (result?.segments ?? []).map((s, i) => ({
    label: `Seg ${i + 1}`,
    stress: s.stress_score,
  }));

  const backtestBars = (backtest?.rows ?? []).map((r) => ({
    label: `${r.ticker} ${r.call_date.slice(5)}`,
    stress: r.stress_score ?? 0,
    return5d: r.return_5d_pct ?? 0,
  }));

  return (
    <div className="mx-auto max-w-4xl px-4 py-8">
      <motion.header initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}>
        <h1 className="text-3xl font-bold">Earnings Call Stress Detector</h1>
        <p className="mt-2 text-neutral-600">
          Upload an earnings call clip. Whisper transcribes it, librosa measures
          prosody (pitch, pace, pauses), FinBERT scores the words, and the
          combined stress score is checked against the stock&apos;s real
          post-call return. Scores are a documented heuristic — not a
          prediction, and not a clinical measure.
        </p>
      </motion.header>

      <motion.section
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.05 }}
        className="mt-6 rounded-lg border bg-white p-4 shadow-sm"
      >
        <div className="flex flex-wrap items-end gap-3">
          <label className="flex flex-col gap-1 text-sm font-medium">
            Audio clip (wav / mp3 / m4a / flac / ogg, max 100 MB)
            <input
              type="file"
              accept=".wav,.mp3,.m4a,.flac,.ogg"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              className="text-sm font-normal"
            />
          </label>
          <label className="flex flex-col gap-1 text-sm font-medium">
            Ticker
            <input
              value={ticker}
              onChange={(e) => setTicker(e.target.value)}
              className="rounded border px-2 py-1"
              size={8}
            />
          </label>
          <label className="flex flex-col gap-1 text-sm font-medium">
            Call date
            <input
              type="date"
              value={callDate}
              onChange={(e) => setCallDate(e.target.value)}
              className="rounded border px-2 py-1"
            />
          </label>
          <button
            type="button"
            disabled={!file || busy}
            onClick={() => file && void analyze(file, ticker, callDate)}
            className="rounded bg-neutral-900 px-4 py-2 text-sm font-medium text-white disabled:opacity-40"
          >
            {busy ? "Analysing…" : "Analyse"}
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => void useSample()}
            className="rounded border px-4 py-2 text-sm font-medium disabled:opacity-40"
          >
            Use sample clip
          </button>
        </div>
        <p className="mt-2 text-xs text-neutral-500">
          Sample clip: 37.5 s of Piper TTS (synthetic voice, not a real CEO)
          reading an earnings-style script. Suggested ticker/date: AAPL /
          2025-01-30. Transcription runs locally (Whisper tiny, CPU); first
          run downloads the model (~75 MB) and FinBERT (~440 MB).
        </p>
        {error && (
          <p className="mt-3 rounded bg-red-50 px-3 py-2 text-sm text-red-700">
            {error}
          </p>
        )}
      </motion.section>

      {result && (
        <motion.section
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          className="mt-6 space-y-6"
        >
          <div className="grid gap-4 md:grid-cols-2">
            <div className="rounded-lg border bg-white p-4 shadow-sm">
              <h2 className="text-sm font-semibold text-neutral-500">
                CALL STRESS — {result.ticker} · {result.call_date}
              </h2>
              {result.stress_score !== null ? (
                <Gauge
                  value={result.stress_score}
                  centerValue={result.stress_score}
                  suffix=" / 100"
                />
              ) : (
                <p className="py-8 text-sm">No score — no segments found.</p>
              )}
              {result.sentiment_unavailable && (
                <p className="text-xs text-amber-700">
                  FinBERT was unavailable for this run, so scores use prosody
                  only (no sentiment component).
                </p>
              )}
            </div>
            <div className="rounded-lg border bg-white p-4 shadow-sm">
              <h2 className="text-sm font-semibold text-neutral-500">
                POST-CALL RETURN (REAL MARKET DATA)
              </h2>
              <dl className="mt-4 space-y-2 text-sm">
                <div className="flex justify-between">
                  <dt>Base close ({result.returns.base_date})</dt>
                  <dd className="font-mono">
                    {result.returns.base_close !== undefined
                      ? `$${result.returns.base_close}`
                      : "—"}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt>Next trading day</dt>
                  <dd className="font-mono">
                    {result.returns.return_1d_pct !== null
                      ? `${result.returns.return_1d_pct > 0 ? "+" : ""}${result.returns.return_1d_pct}%`
                      : "—"}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt>5 trading days</dt>
                  <dd className="font-mono">
                    {result.returns.return_5d_pct !== null
                      ? `${result.returns.return_5d_pct > 0 ? "+" : ""}${result.returns.return_5d_pct}%`
                      : "—"}
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt>Source</dt>
                  <dd className="font-mono">{result.returns.source ?? "—"}</dd>
                </div>
              </dl>
              {result.returns.reason && (
                <p className="mt-2 text-xs text-neutral-500">
                  {result.returns.reason}
                </p>
              )}
            </div>
          </div>

          <div className="rounded-lg border bg-white p-4 shadow-sm">
            <h2 className="text-sm font-semibold text-neutral-500">
              STRESS BY SEGMENT
            </h2>
            <BarChart data={segmentBars} xDataKey="label">
              <Grid />
              <Bar dataKey="stress" fill="#b91c1c" />
              <BarXAxis />
              <ChartTooltip />
            </BarChart>
          </div>

          <div className="rounded-lg border bg-white p-4 shadow-sm">
            <h2 className="text-sm font-semibold text-neutral-500">
              TRANSCRIPT — SEGMENTS COLOURED BY STRESS
            </h2>
            <ol className="mt-3 space-y-3">
              {result.segments.map((s, i) => (
                <li
                  key={i}
                  className="border-l-4 pl-3 text-sm"
                  style={{ borderColor: stressColor(s.stress_score) }}
                >
                  <div className="flex flex-wrap gap-x-3 text-xs text-neutral-500">
                    <span>
                      {s.start.toFixed(1)}s – {s.end.toFixed(1)}s
                    </span>
                    <span>stress {s.stress_score}</span>
                    <span>
                      pitch {s.f0_mean !== null ? `${s.f0_mean} Hz` : "—"}
                      {s.f0_std !== null ? ` ± ${s.f0_std}` : ""}
                    </span>
                    <span>{s.speech_rate_wpm} wpm</span>
                    <span>pauses {(s.pause_ratio * 100).toFixed(0)}%</span>
                    <span>
                      FinBERT neg{" "}
                      {s.sentiment_neg !== null
                        ? s.sentiment_neg.toFixed(2)
                        : "n/a"}
                    </span>
                  </div>
                  <p className="mt-1">{s.text}</p>
                </li>
              ))}
            </ol>
          </div>
        </motion.section>
      )}

      {backtest && backtest.n_calls > 0 && (
        <motion.section
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          className="mt-6 rounded-lg border bg-white p-4 shadow-sm"
        >
          <h2 className="text-sm font-semibold text-neutral-500">
            BACKTEST — STRESS VS 5-DAY RETURN ({backtest.n_calls} CALL
            {backtest.n_calls === 1 ? "" : "S"})
          </h2>
          <p className="mt-2 text-sm">
            Pearson r (stress vs 5-day return):{" "}
            <span className="font-mono font-semibold">
              {backtest.correlation_stress_vs_return_5d !== null
                ? backtest.correlation_stress_vs_return_5d
                : "n/a"}
            </span>
          </p>
          <p className="mt-1 text-xs text-neutral-500">{backtest.note}</p>
          <div className="mt-3">
            <BarChart data={backtestBars} xDataKey="label">
              <Grid />
              <Bar dataKey="stress" fill="#b91c1c" />
              <Bar dataKey="return5d" fill="#15803d" />
              <BarXAxis />
              <ChartTooltip />
            </BarChart>
            <p className="text-xs text-neutral-500">
              Red: stress score (0–100). Green: 5-day return (%). Bars share
              one axis — compare direction, not magnitude.
            </p>
          </div>
          <table className="mt-4 w-full text-sm">
            <thead>
              <tr className="text-left text-neutral-500">
                <th className="py-1">Ticker</th>
                <th>Call date</th>
                <th>Stress</th>
                <th>1-day</th>
                <th>5-day</th>
              </tr>
            </thead>
            <tbody>
              {backtest.rows.map((r, i) => (
                <tr key={i} className="border-t">
                  <td className="py-1 font-mono">{r.ticker}</td>
                  <td className="font-mono">{r.call_date}</td>
                  <td className="font-mono">{r.stress_score ?? "—"}</td>
                  <td className="font-mono">
                    {r.return_1d_pct !== null ? `${r.return_1d_pct}%` : "—"}
                  </td>
                  <td className="font-mono">
                    {r.return_5d_pct !== null ? `${r.return_5d_pct}%` : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </motion.section>
      )}
    </div>
  );
}
