import React, { useEffect, useRef } from "react";
import Chart from "chart.js/auto";

function tierColor(tier) {
  if (tier === "High" || tier === "Critical") return "#dc2626";
  if (tier === "Elevated") return "#ea580c";
  if (tier === "Moderate") return "#d97706";
  return "#0d9488";
}

export function AttributionBarChart({ attributions }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    if (!canvasRef.current || !attributions?.length) return;
    const labels = attributions.map((a) =>
      a.label.length > 34 ? a.label.slice(0, 32) + "…" : a.label
    );
    const values = attributions.map((a) => a.log_odds_contribution);
    const colors = values.map((v) => (v >= 0 ? "rgba(234, 88, 12, 0.85)" : "rgba(13, 148, 136, 0.85)"));

    const chart = new Chart(canvasRef.current, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "Log-Odds Contribution",
            data: values,
            backgroundColor: colors,
            borderRadius: 4,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const a = attributions[ctx.dataIndex];
                const sign = a.log_odds_contribution >= 0 ? "+" : "";
                return `${sign}${a.log_odds_contribution.toFixed(3)} log-odds (${a.share_pct}% share, value=${a.raw_value})`;
              },
            },
          },
        },
        scales: {
          x: {
            grid: { color: "#e2e8f0" },
            title: { display: true, text: "Additive Log-Odds Impact (← Reduces Risk | Increases Risk →)", font: { size: 11 } },
          },
          y: {
            grid: { display: false },
            ticks: { font: { size: 11 } },
          },
        },
      },
    });
    return () => chart.destroy();
  }, [attributions]);

  return (
    <div className="chart-box" style={{ height: 270 }}>
      <canvas ref={canvasRef} />
    </div>
  );
}

export function MultiHazardBarChart({ profile, activeType }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    if (!canvasRef.current || !profile) return;
    const types = Object.keys(profile);
    const scores = types.map((t) => profile[t].risk_score);
    const colors = types.map((t) => {
      const base = tierColor(profile[t].risk_tier);
      return t === activeType ? base : `${base}aa`;
    });

    const chart = new Chart(canvasRef.current, {
      type: "bar",
      data: {
        labels: types.map((t) => (t === activeType ? `${t} ★` : t)),
        datasets: [
          {
            label: "Risk Score (0–100)",
            data: scores,
            backgroundColor: colors,
            borderRadius: 6,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const t = types[ctx.dataIndex];
                const item = profile[t];
                return `Score: ${item.risk_score}/100 (${item.risk_tier}) · ML Prob: ${item.ml_probability_pct}%`;
              },
            },
          },
        },
        scales: {
          x: { min: 0, max: 100, grid: { color: "#e2e8f0" } },
          y: { grid: { display: false }, ticks: { font: { weight: "600" } } },
        },
      },
    });
    return () => chart.destroy();
  }, [profile, activeType]);

  return (
    <div className="chart-box" style={{ height: 270 }}>
      <canvas ref={canvasRef} />
    </div>
  );
}

export function PrecursorTimelineChart({ series }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    if (!canvasRef.current || !series?.length) return;
    const labels = series.map((s) => (s.missing ? `${s.date.slice(5)} (gap)` : s.date.slice(5)));
    const rainfall = series.map((s) => (s.missing ? null : s.rainfall_mm));
    const wind = series.map((s) => (s.missing ? null : s.wind_speed_kmh));
    const temp = series.map((s) => (s.missing ? null : s.temperature_c));

    const chart = new Chart(canvasRef.current, {
      data: {
        labels,
        datasets: [
          {
            type: "bar",
            label: "Rainfall (mm)",
            data: rainfall,
            backgroundColor: "rgba(2, 132, 199, 0.65)",
            borderRadius: 3,
            yAxisID: "yRain",
          },
          {
            type: "line",
            label: "Wind Speed (km/h)",
            data: wind,
            borderColor: "#7c3aed",
            backgroundColor: "#7c3aed",
            borderWidth: 2.2,
            tension: 0.25,
            spanGaps: false,
            yAxisID: "yEnv",
          },
          {
            type: "line",
            label: "Temperature (°C)",
            data: temp,
            borderColor: "#ea580c",
            backgroundColor: "#ea580c",
            borderWidth: 2.2,
            tension: 0.25,
            spanGaps: false,
            yAxisID: "yEnv",
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: "index", intersect: false },
        plugins: {
          legend: { position: "top" },
        },
        scales: {
          yRain: {
            type: "linear",
            position: "left",
            beginAtZero: true,
            title: { display: true, text: "Rainfall (mm)" },
          },
          yEnv: {
            type: "linear",
            position: "right",
            beginAtZero: true,
            grid: { drawOnChartArea: false },
            title: { display: true, text: "Wind (km/h) / Temp (°C)" },
          },
        },
      },
    });
    return () => chart.destroy();
  }, [series]);

  return (
    <div className="chart-box" style={{ height: 260 }}>
      <canvas ref={canvasRef} />
    </div>
  );
}

export function BacktestTypeChart({ byType }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    if (!canvasRef.current || !byType) return;
    const types = Object.keys(byType);
    const rates = types.map((t) => byType[t].elevated_detection_rate_pct);
    const meanScores = types.map((t) => byType[t].mean_risk_score);

    const chart = new Chart(canvasRef.current, {
      type: "bar",
      data: {
        labels: types.map((t) => `${t} (${byType[t].total_events})`),
        datasets: [
          {
            label: "Elevated-Tier Detection Rate (%)",
            data: rates,
            backgroundColor: "rgba(2, 132, 199, 0.85)",
            borderRadius: 5,
          },
          {
            label: "Mean Out-of-Sample Risk Score",
            data: meanScores,
            backgroundColor: "rgba(13, 148, 136, 0.8)",
            borderRadius: 5,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: { min: 0, max: 105 },
        },
      },
    });
    return () => chart.destroy();
  }, [byType]);

  return (
    <div className="chart-box" style={{ height: 230 }}>
      <canvas ref={canvasRef} />
    </div>
  );
}
