import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AttributionBarChart,
  BacktestTypeChart,
  PrecursorTimelineChart,
} from "./components/Charts.jsx";
import { LeafletExposureMap } from "./components/LeafletMap.jsx";

function tierBg(tier) {
  if (tier === "High" || tier === "Critical") return "#fecaca";
  if (tier === "Elevated") return "#fed7aa";
  if (tier === "Moderate") return "#fde68a";
  return "#bbf7d0";
}

async function fetchJson(url, options = {}) {
  const resp = await fetch(url, options);
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error(data.detail || data.error || `HTTP ${resp.status}`);
  }
  return data;
}

export default function App() {
  // 5 clean, focused windows so nothing feels crowded
  const [activeWindow, setActiveWindow] = useState("overview");
  const [metadata, setMetadata] = useState(null);
  const [overview, setOverview] = useState(null);
  const [backtest, setBacktest] = useState(null);

  const [locationId, setLocationId] = useState("LOC-01");
  const [disasterType, setDisasterType] = useState("Flood");
  const [targetDate, setTargetDate] = useState("2019-08-12");
  const [scenarioId, setScenarioId] = useState("historical_observed");
  const [showAllValidationRows, setShowAllValidationRows] = useState(false);

  const [analysis, setAnalysis] = useState(null);
  const [liveWeather, setLiveWeather] = useState(null);
  const [loadingAnalysis, setLoadingAnalysis] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");
  const [btFilter, setBtFilter] = useState("ALL");

  // Ollama + Chatbot state
  const [ollamaStatus, setOllamaStatus] = useState({ available: false, model: null, models: [] });
  const [selectedOllamaModel, setSelectedOllamaModel] = useState("");
  const [chatInput, setChatInput] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const [chatMessages, setChatMessages] = useState([
    {
      role: "assistant",
      text: "Hi! Ask me anything about the selected location's disaster risk, what actions to prepare, missing sensor data, or live weather.",
      meta: "Ready",
    },
  ]);
  const chatEndRef = useRef(null);

  const locationsById = useMemo(() => {
    const map = {};
    metadata?.locations?.forEach((l) => {
      map[l.location_id] = l;
    });
    return map;
  }, [metadata]);

  const currentLoc = locationsById[locationId];

  const refreshOllama = useCallback(async () => {
    try {
      const st = await fetchJson("/api/ollama/status?refresh=true");
      setOllamaStatus(st);
      if (st.model && !selectedOllamaModel) {
        setSelectedOllamaModel(st.model);
      }
    } catch {
      // ignore
    }
  }, [selectedOllamaModel]);

  const loadLiveWeather = useCallback(async (locId) => {
    try {
      const data = await fetchJson(`/api/weather/live/${locId}`);
      setLiveWeather(data);
    } catch {
      setLiveWeather({ available: false, notice: "Live weather feed unreachable." });
    }
  }, []);

  const runAnalysis = useCallback(
    async (params = {}) => {
      const loc = params.locationId ?? locationId;
      const dis = params.disasterType ?? disasterType;
      const dt = params.targetDate ?? targetDate;
      const sc = params.scenarioId ?? scenarioId;

      setLoadingAnalysis(true);
      setErrorMsg("");
      try {
        const data = await fetchJson("/api/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            location_id: loc,
            disaster_type: dis,
            target_date: dt,
            scenario_id: sc,
          }),
        });
        setAnalysis(data);
      } catch (err) {
        setErrorMsg(err.message);
      } finally {
        setLoadingAnalysis(false);
      }
    },
    [locationId, disasterType, targetDate, scenarioId]
  );

  useEffect(() => {
    let cancelled = false;
    async function boot() {
      const meta = await fetchJson("/api/metadata");
      if (cancelled) return;
      setMetadata(meta);
      if (meta.ollama) {
        setOllamaStatus(meta.ollama);
        if (meta.ollama.model) setSelectedOllamaModel(meta.ollama.model);
      }
      const [ovData, btData] = await Promise.all([
        fetchJson("/api/overview"),
        fetchJson("/api/backtest"),
      ]);
      if (cancelled) return;
      setOverview(ovData);
      setBacktest(btData);
    }
    boot().catch((e) => setErrorMsg(e.message));
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (metadata) {
      runAnalysis();
      loadLiveWeather(locationId);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [metadata]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [chatMessages, chatLoading]);

  const selectTarget = useCallback(
    (loc, dis, dt, sc = "historical_observed", goToWindow = null) => {
      setLocationId(loc);
      if (dis) setDisasterType(dis);
      if (dt) setTargetDate(dt);
      setScenarioId(sc);
      if (goToWindow) setActiveWindow(goToWindow);
      loadLiveWeather(loc);
      runAnalysis({
        locationId: loc,
        disasterType: dis || disasterType,
        targetDate: dt || targetDate,
        scenarioId: sc,
      });
    },
    [disasterType, targetDate, loadLiveWeather, runAnalysis]
  );

  const sendChat = async (quickPrompt) => {
    const text = (quickPrompt ?? chatInput).trim();
    if (!text || chatLoading) return;

    const updated = [...chatMessages, { role: "user", text }];
    setChatMessages(updated);
    if (!quickPrompt) setChatInput("");
    setChatLoading(true);

    try {
      const historyPayload = updated
        .filter((m) => m.role === "user" || m.role === "assistant")
        .slice(-6)
        .map((m) => ({ role: m.role, content: m.text }));

      const res = await fetchJson("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: text,
          location_id: locationId,
          disaster_type: disasterType,
          target_date: targetDate,
          scenario_id: scenarioId,
          history: historyPayload,
          ollama_model: selectedOllamaModel || null,
        }),
      });
      setOllamaStatus((prev) => ({
        ...prev,
        available: res.ollama_active,
        models: res.available_models?.length ? res.available_models : prev.models,
      }));
      setChatMessages([
        ...updated,
        {
          role: "assistant",
          text: res.reply,
          meta: res.engine + (res.ollama_error ? ` (Ollama note: ${res.ollama_error})` : ""),
        },
      ]);
    } catch (err) {
      setChatMessages([
        ...updated,
        { role: "assistant", text: `Sorry, something went wrong: ${err.message}`, meta: "Error" },
      ]);
    } finally {
      setChatLoading(false);
    }
  };

  const locEvents = useMemo(() => {
    if (!backtest) return [];
    return backtest.event_results.filter((e) => e.location_id === locationId);
  }, [backtest, locationId]);

  const filteredBacktestEvents = useMemo(() => {
    if (!backtest) return [];
    if (btFilter === "ALL") return backtest.event_results;
    return backtest.event_results.filter((e) => e.event_type === btFilter);
  }, [backtest, btFilter]);

  if (!metadata) {
    return (
      <div className="container" style={{ paddingTop: 40 }}>
        <div className="card">
          <h2>Loading AegisPulse...</h2>
          {errorMsg && <p style={{ color: "#dc2626" }}>{errorMsg}</p>}
        </div>
      </div>
    );
  }

  return (
    <>
      <header className="topbar">
        <div className="brand-wrap">
          <div className="brand-icon" aria-hidden="true">
            <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M12 2L3 7v6c0 5.55 3.84 10.74 9 12 5.16-1.26 9-6.45 9-12V7l-9-5z" />
              <path d="M8 13l2.5-3 2.5 2 3-4" />
            </svg>
          </div>
          <div>
            <h1>AegisPulse</h1>
            <p className="meta-line">Disaster Risk &amp; Preparedness Helper</p>
          </div>
        </div>

        <nav className="tab-nav" aria-label="Application Windows">
          {[
            ["overview", "1. Overview & Map"],
            ["drivers", "2. Why & Charts"],
            ["actions", "3. Action Plan"],
            ["chat", "4. AI Chatbot"],
            ["validation", "5. Model Tests"],
          ].map(([key, label]) => (
            <button
              key={key}
              className={`tab-btn ${activeWindow === key ? "active" : ""}`}
              onClick={() => setActiveWindow(key)}
            >
              {label}
            </button>
          ))}
        </nav>
      </header>

      <div className="notice-bar">
        <strong>Planning Guide Only:</strong> Shows historical patterns &amp; scenarios —{" "}
        <strong>not</strong> an official live emergency warning. Always verify live alerts with local authorities.
      </div>

      <main className="container">
        {/* Shared Simple Selection Bar */}
        <section className="card">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              runAnalysis();
            }}
          >
            <div className="controls-grid">
              <label className="field">
                <span>1. Choose Location</span>
                <select
                  value={locationId}
                  onChange={(e) => selectTarget(e.target.value, disasterType, targetDate, scenarioId)}
                >
                  {metadata.locations.map((loc) => (
                    <option key={loc.location_id} value={loc.location_id}>
                      {loc.location_name} ({loc.region})
                    </option>
                  ))}
                </select>
              </label>

              <div className="field">
                <span>2. Choose Disaster</span>
                <div className="hazard-pills">
                  {metadata.disaster_types.map((dt) => (
                    <button
                      key={dt}
                      type="button"
                      className={`hazard-pill ${disasterType === dt ? "active" : ""}`}
                      onClick={() => {
                        setDisasterType(dt);
                        runAnalysis({ disasterType: dt });
                      }}
                    >
                      {dt}
                    </button>
                  ))}
                </div>
              </div>

              <label className="field">
                <span>3. Date</span>
                <input
                  type="date"
                  min={metadata.date_bounds.min_date}
                  max={metadata.date_bounds.max_date}
                  value={targetDate}
                  onChange={(e) => setTargetDate(e.target.value)}
                />
              </label>

              <label className="field">
                <span>4. Scenario</span>
                <select
                  value={scenarioId}
                  onChange={(e) => {
                    const nextSc = e.target.value;
                    setScenarioId(nextSc);
                    runAnalysis({ scenarioId: nextSc });
                  }}
                >
                  {metadata.scenarios.map((sc) => (
                    <option key={sc.id} value={sc.id}>
                      {sc.name}
                    </option>
                  ))}
                </select>
              </label>

              <button type="submit" className="btn-primary" disabled={loadingAnalysis}>
                {loadingAnalysis ? "Updating..." : "Update"}
              </button>
            </div>

            {locEvents.length > 0 && (
              <div className="sub-row">
                <div className="chip-row">
                  <span className="muted">Jump to a recent past disaster here:</span>
                  {locEvents.slice(0, 5).map((ev) => (
                    <button
                      key={ev.event_id}
                      type="button"
                      className="chip-btn"
                      onClick={() => selectTarget(ev.location_id, ev.event_type, ev.date)}
                    >
                      {ev.event_type} ({ev.date})
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() => setActiveWindow("chat")}
                >
                  Ask AI Chatbot &rarr;
                </button>
              </div>
            )}
          </form>
        </section>

        {errorMsg && (
          <div className="alert-box warn">
            <strong>Notice:</strong> {errorMsg}
          </div>
        )}

        {/* WINDOW 1: OVERVIEW & MAP */}
        {activeWindow === "overview" && (
          <div className="two-col">
            <div className="card">
              <div className="card-header">
                <h2>Interactive Location Map</h2>
                <span className="muted">Click any circle on the map to select it</span>
              </div>
              <LeafletExposureMap
                locations={metadata.locations}
                rankings={overview?.location_rankings}
                selectedLocationId={locationId}
                onSelectLocation={(loc, domType) => selectTarget(loc, domType)}
              />
              {currentLoc && (
                <div className="muted" style={{ marginTop: 10 }}>
                  <strong>{currentLoc.location_name}</strong> &middot; Terrain:{" "}
                  {currentLoc.terrain_type.replaceAll("_", " ")} &middot; Elevation: {currentLoc.elevation_m} m
                  &middot; Data coverage: {currentLoc.coverage.date_coverage_pct}%
                </div>
              )}
            </div>

            <div className="card">
              <div className="card-header">
                <h2>Risk Summary</h2>
                {analysis && (
                  <span className={`badge conf-${analysis.uncertainty.confidence_level}`}>
                    {analysis.uncertainty.confidence_level} Data Confidence
                  </span>
                )}
              </div>

              {analysis && (
                <>
                  <div className="score-banner">
                    <div>
                      <div className="muted">
                        {analysis.location.location_name} &middot; {analysis.disaster_type}
                      </div>
                      <div className="big-score">
                        {analysis.risk_assessment.composite_risk_score.toFixed(0)}{" "}
                        <span className="muted" style={{ fontSize: "1rem", fontWeight: 500 }}>
                          / 100
                        </span>
                      </div>
                    </div>
                    <span className={`badge tier-${analysis.risk_assessment.risk_tier}`} style={{ fontSize: "0.95rem", padding: "6px 14px" }}>
                      {analysis.risk_assessment.risk_tier} Risk
                    </span>
                  </div>

                  <p className="summary-text">{analysis.ai_briefing.narrative}</p>

                  {analysis.uncertainty.is_incomplete_or_uncertain &&
                    analysis.uncertainty.uncertainty_flags.length > 0 && (
                      <div
                        className={`alert-box ${analysis.uncertainty.confidence_level === "Low" ? "warn" : ""}`}
                        style={{ marginBottom: 12 }}
                      >
                        <strong>Missing Data / Uncertainty Note:</strong>
                        <ul>
                          {analysis.uncertainty.uncertainty_flags.map((f, i) => (
                            <li key={i}>{f}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                  <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 10 }}>
                    <button type="button" className="btn-secondary" onClick={() => setActiveWindow("drivers")}>
                      See Why &amp; Charts &rarr;
                    </button>
                    <button type="button" className="btn-secondary" onClick={() => setActiveWindow("actions")}>
                      View Action Plan &rarr;
                    </button>
                  </div>
                </>
              )}

              <div className="wx-box">
                <div className="card-header" style={{ marginBottom: 6 }}>
                  <h3>Real-Time Official Weather Now</h3>
                  <button type="button" className="btn-secondary" onClick={() => loadLiveWeather(locationId)}>
                    Refresh
                  </button>
                </div>

                {liveWeather?.available ? (
                  <div className="wx-grid">
                    <div className="wx-stat">
                      <span>Weather</span>
                      <strong>{liveWeather.current.condition}</strong>
                    </div>
                    <div className="wx-stat">
                      <span>Temperature</span>
                      <strong>{liveWeather.current.temperature_c} °C</strong>
                    </div>
                    <div className="wx-stat">
                      <span>Wind / Gusts</span>
                      <strong>
                        {liveWeather.current.wind_speed_kmh} / {liveWeather.current.wind_gusts_kmh} km/h
                      </strong>
                    </div>
                  </div>
                ) : (
                  <p className="muted" style={{ margin: "6px 0" }}>
                    Live weather feed is currently unreachable (offline/restricted network). Use the official
                    portals below:
                  </p>
                )}

                <div className="portal-links">
                  {(liveWeather?.official_portals || metadata.official_weather_portals || []).map((p) => (
                    <a key={p.url} href={p.url} target="_blank" rel="noreferrer">
                      {p.name} &nearr;
                    </a>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* WINDOW 2: WHY & CHARTS */}
        {activeWindow === "drivers" && analysis && (
          <>
            <div className="card">
              <div className="card-header">
                <h2>Compare All 4 Disasters at {analysis.location.location_name}</h2>
                <span className="muted">Click any card to switch hazard</span>
              </div>
              <div className="mh-grid">
                {Object.entries(analysis.multi_hazard_profile).map(([dt, info]) => (
                  <div
                    key={dt}
                    className={`mh-card ${dt === analysis.disaster_type ? "active" : ""}`}
                    onClick={() => {
                      setDisasterType(dt);
                      runAnalysis({ disasterType: dt });
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <strong>{dt}</strong>
                      <span className={`badge tier-${info.risk_tier}`}>{info.risk_tier}</span>
                    </div>
                    <div style={{ fontSize: "1.35rem", fontWeight: 700, marginTop: 6 }}>
                      {info.risk_score.toFixed(0)} / 100
                    </div>
                    <div className="muted">{info.historical_count} past events (2023–25)</div>
                  </div>
                ))}
              </div>
            </div>

            <div className="equal-col">
              <div className="card">
                <div className="card-header">
                  <h3>What Is Driving This Risk?</h3>
                  <span className="muted">Orange increases risk · Green lowers risk</span>
                </div>
                <AttributionBarChart attributions={analysis.factor_attributions} />
              </div>

              <div className="card">
                <div className="card-header">
                  <h3>14-Day Weather Leading Up to {analysis.target_date}</h3>
                  <span className="muted">Missing days appear as blank gaps</span>
                </div>
                <PrecursorTimelineChart series={analysis.timeseries_14d} />
              </div>
            </div>
          </>
        )}

        {/* WINDOW 3: ACTION PLAN & SEASONS */}
        {activeWindow === "actions" && analysis && (
          <div className="equal-col">
            <div className="card">
              <div className="card-header">
                <h2>Recommended Preparedness Steps</h2>
                <span className="muted">
                  For {analysis.location.location_name} ({analysis.risk_assessment.risk_tier} {analysis.disaster_type}{" "}
                  risk)
                </span>
              </div>
              {!analysis.preparedness_recommendations.length ? (
                <p className="muted">No urgent actions triggered. Continue regular seasonal monitoring.</p>
              ) : (
                analysis.preparedness_recommendations.map((rec) => (
                  <div key={rec.id} className={`prep-item prio-${rec.priority}`}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <strong>{rec.title}</strong>
                      <span
                        className={`badge tier-${
                          rec.priority === "Critical"
                            ? "High"
                            : rec.priority === "High"
                            ? "Elevated"
                            : "Moderate"
                        }`}
                      >
                        {rec.priority}
                      </span>
                    </div>
                    <div className="muted" style={{ marginTop: 4 }}>
                      Why: {rec.why_recommended}
                    </div>
                    <ul style={{ margin: "8px 0", paddingLeft: 18, fontSize: "0.86rem" }}>
                      {rec.action_steps.map((s, idx) => (
                        <li key={idx}>{s}</li>
                      ))}
                    </ul>
                    <div className="muted" style={{ fontSize: "0.75rem" }}>
                      Reference: {rec.source_reference}
                    </div>
                  </div>
                ))
              )}
            </div>

            <div className="card">
              <div className="card-header">
                <h2>High-Risk Months Across Locations (2023–25)</h2>
                <span className="muted">Click any cell to open in Overview</span>
              </div>
              {overview && (
                <div className="heatmap-scroll">
                  <table className="heatmap-table">
                    <thead>
                      <tr>
                        <th className="loc-col">Location</th>
                        {overview.months.map((m) => (
                          <th key={m}>{m.slice(2, 4)}/{m.slice(5)}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {overview.monthly_heatmap.map((r) => (
                        <tr key={r.location_id}>
                          <th className="loc-col">{r.location_name}</th>
                          {r.cells.map((c) => (
                            <td
                              key={c.month}
                              className="hm-cell"
                              style={{ background: tierBg(c.risk_tier) }}
                              title={`${r.location_name} | ${c.month} | ${c.peak_disaster_type}: ${c.peak_risk_score}`}
                              onClick={() =>
                                selectTarget(r.location_id, c.peak_disaster_type, c.peak_date, "historical_observed", "overview")
                              }
                            >
                              {Math.round(c.peak_risk_score)}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        )}

        {/* WINDOW 4: DEDICATED AI CHATBOT (OLLAMA) */}
        {activeWindow === "chat" && (
          <div className="card chat-window">
            <div className="card-header">
              <div>
                <h2>AI Preparedness Chatbot</h2>
                <div className="muted">
                  Currently focused on: <strong>{currentLoc?.location_name}</strong> &middot; {disasterType} &middot;{" "}
                  {targetDate}
                </div>
              </div>
              <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                <span className={`status-pill ${ollamaStatus.available ? "online" : ""}`}>
                  {ollamaStatus.available
                    ? `Ollama Connected (${selectedOllamaModel || ollamaStatus.model})`
                    : "Ollama Offline (Using Built-in Assistant)"}
                </span>
                {ollamaStatus.models?.length > 0 && (
                  <select
                    value={selectedOllamaModel}
                    onChange={(e) => setSelectedOllamaModel(e.target.value)}
                    style={{ padding: "5px 8px", borderRadius: 8, border: "1px solid #cbd5e1", fontSize: "0.8rem" }}
                  >
                    {ollamaStatus.models.map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                )}
                <button type="button" className="btn-secondary" onClick={refreshOllama}>
                  Check Ollama
                </button>
              </div>
            </div>

            {!ollamaStatus.available && (
              <div className="alert-box" style={{ marginBottom: 12 }}>
                <strong>Want local Ollama LLM answers?</strong> Start Ollama on your computer (e.g., open the Ollama
                app or run <code>ollama serve</code> and <code>ollama pull llama3.2</code>), then click{" "}
                <strong>Check Ollama</strong>. Even while offline, the built-in assistant answers using the ML model
                data.
              </div>
            )}

            <div className="chat-messages">
              {chatMessages.map((m, idx) => (
                <div key={idx} className={`chat-msg ${m.role}`}>
                  <div>{m.text}</div>
                  {m.meta && (
                    <div className="chat-meta" style={{ color: m.role === "user" ? "#e0f2fe" : undefined }}>
                      {m.meta}
                    </div>
                  )}
                </div>
              ))}
              {chatLoading && <div className="chat-msg assistant">Thinking...</div>}
              <div ref={chatEndRef} />
            </div>

            <div className="chip-row">
              {[
                "Why is the risk this level?",
                "What should we prepare first?",
                "Are there any missing data gaps?",
                "Compare all 4 disasters here",
                "What is the live weather right now?",
              ].map((q) => (
                <button key={q} type="button" className="chip-btn" onClick={() => sendChat(q)}>
                  {q}
                </button>
              ))}
            </div>

            <form
              className="chat-input-bar"
              onSubmit={(e) => {
                e.preventDefault();
                sendChat();
              }}
            >
              <input
                type="text"
                placeholder={`Type any question about ${currentLoc?.location_name}...`}
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
              />
              <button type="submit" className="btn-primary" disabled={chatLoading}>
                {chatLoading ? "Sending..." : "Send"}
              </button>
            </form>
          </div>
        )}

        {/* WINDOW 5: MODEL TESTS (ALL 51 HISTORICAL EVENTS) */}
        {activeWindow === "validation" && backtest && (
          <>
            <div className="kpi-row">
              <div className="kpi-card">
                <div className="kpi-label">Past Events Tested</div>
                <div className="kpi-num">
                  {backtest.total_historical_events} / {backtest.total_historical_events}
                </div>
                <div className="muted">100% of supplied historical events</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Elevated Risk Detected</div>
                <div className="kpi-num">{backtest.elevated_tier_detection_rate_pct}%</div>
                <div className="muted">{backtest.elevated_tier_detected_count} events flagged Elevated/High</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Model Accuracy (ROC-AUC)</div>
                <div className="kpi-num">{backtest.roc_auc}</div>
                <div className="muted">Out-of-sample validation</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Trained ML Model</div>
                <div className="kpi-num" style={{ fontSize: "1.1rem", paddingTop: 8 }}>
                  scikit-learn
                </div>
                <div className="muted">Saved in {metadata.trained_models?.artifact_path}</div>
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <h3>Detection Rate by Disaster Type</h3>
                <span className="muted">Out-of-sample testing (event hidden during training)</span>
              </div>
              <BacktestTypeChart byType={backtest.by_disaster_type} />
            </div>

            <div className="card">
              <div className="card-header">
                <h3>
                  All {backtest.total_historical_events} Tested Events (2013–2019) &middot;{" "}
                  <span className="muted">{backtest.total_archive_events} total mapped in India_Floods_Inventory.csv</span>
                </h3>
                <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                  <select value={btFilter} onChange={(e) => setBtFilter(e.target.value)}>
                    <option value="ALL">All Types</option>
                    <option value="Flood">Flood</option>
                    <option value="Cyclone">Cyclone</option>
                    <option value="Landslide">Landslide</option>
                  </select>
                  {filteredBacktestEvents.length > 60 && (
                    <button
                      type="button"
                      className="btn-secondary"
                      onClick={() => setShowAllValidationRows((v) => !v)}
                    >
                      {showAllValidationRows
                        ? "Show Top 60"
                        : `Show All (${filteredBacktestEvents.length})`}
                    </button>
                  )}
                </div>
              </div>
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Event</th>
                      <th>Date</th>
                      <th>Location</th>
                      <th>Type</th>
                      <th>Recorded</th>
                      <th>Model Score</th>
                      <th>Predicted</th>
                      <th>Main Driver</th>
                      <th>Open</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(showAllValidationRows ? filteredBacktestEvents : filteredBacktestEvents.slice(0, 60)).map((ev) => (
                      <tr key={ev.event_id}>
                        <td><strong>{ev.event_id}</strong></td>
                        <td>{ev.date}</td>
                        <td>{ev.location_name}</td>
                        <td>{ev.event_type}</td>
                        <td><span className={`badge tier-${ev.severity_level}`}>{ev.severity_level}</span></td>
                        <td><strong>{ev.composite_risk_score.toFixed(0)} / 100</strong></td>
                        <td><span className={`badge tier-${ev.predicted_tier}`}>{ev.predicted_tier}</span></td>
                        <td>{ev.top_driver}</td>
                        <td>
                          <button
                            type="button"
                            className="btn-secondary"
                            onClick={() =>
                              selectTarget(ev.location_id, ev.event_type, ev.date, "historical_observed", "overview")
                            }
                          >
                            View
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}
      </main>
    </>
  );
}
