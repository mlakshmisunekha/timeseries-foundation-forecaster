import { useState } from "react";
import {
  ComposedChart, Line, Area, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer, Scatter
} from "recharts";

const API = "http://localhost:8000";

export default function ForecastChart() {
  const [series, setSeries] = useState("");
  const [horizon, setHorizon] = useState(14);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleForecast = async () => {
    setError(null);
    const values = series.split(",").map(v => parseFloat(v.trim())).filter(v => !isNaN(v));
    if (values.length < 4) { setError("Enter at least 4 comma-separated values."); return; }

    setLoading(true);
    try {
      const resp = await fetch(`${API}/forecast`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ series: values, horizon, detect_anomalies_in_history: true }),
      });
      const data = await resp.json();

      // Build chart data: history + forecast stitched together
      const historyPoints = values.map((v, i) => ({ index: i, actual: v, type: "history" }));
      const forecastPoints = data.forecasts.map((f, i) => ({
        index: values.length + i,
        predicted: f.predicted,
        lower80: f.lower_80,
        upper80: f.upper_80,
        lower95: f.lower_95,
        upper95: f.upper_95,
        type: "forecast",
      }));

      const anomalySet = new Set((data.anomalies_in_history || []).map(a => a.index));
      historyPoints.forEach(p => { if (anomalySet.has(p.index)) p.anomaly = p.actual; });

      setResult({ chartData: [...historyPoints, ...forecastPoints], anomalies: data.anomalies_in_history });
    } catch (e) {
      setError("Forecast failed: " + e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ padding: 24, fontFamily: "sans-serif" }}>
      <h2>Timeseries Foundation Forecaster</h2>

      <div style={{ marginBottom: 16 }}>
        <textarea
          rows={3} style={{ width: "100%", fontFamily: "monospace", padding: 8 }}
          placeholder="Paste comma-separated values: 142300, 139800, 151200, ..."
          value={series} onChange={e => setSeries(e.target.value)}
        />
        <label style={{ marginRight: 16 }}>
          Horizon: <input type="number" value={horizon} min={1} max={60}
            onChange={e => setHorizon(+e.target.value)} style={{ width: 60, marginLeft: 4 }} />
        </label>
        <button onClick={handleForecast} disabled={loading}
          style={{ padding: "8px 20px", background: "#1a5276", color: "#fff", border: "none", borderRadius: 4, cursor: "pointer" }}>
          {loading ? "Forecasting..." : "Forecast"}
        </button>
      </div>

      {error && <div style={{ color: "#e74c3c", marginBottom: 12 }}>{error}</div>}

      {result && (
        <>
          <ResponsiveContainer width="100%" height={380}>
            <ComposedChart data={result.chartData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="index" label={{ value: "Time step", position: "insideBottom", offset: -4 }} />
              <YAxis />
              <Tooltip formatter={v => v?.toFixed(2)} />
              <Legend />
              <Area dataKey="upper95" fill="#d6eaf8" stroke="none" name="95% CI upper" legendType="none" />
              <Area dataKey="lower95" fill="#ffffff" stroke="none" name="95% CI lower" legendType="none" />
              <Area dataKey="upper80" fill="#aed6f1" stroke="none" name="80% CI upper" legendType="none" />
              <Area dataKey="lower80" fill="#ffffff" stroke="none" name="80% CI lower" legendType="none" />
              <Line dataKey="actual" stroke="#1a5276" dot={false} name="Actual" strokeWidth={2} />
              <Line dataKey="predicted" stroke="#e67e22" dot={false} name="Forecast" strokeWidth={2} strokeDasharray="5 3" />
              <Scatter dataKey="anomaly" fill="#e74c3c" name="Anomaly" />
            </ComposedChart>
          </ResponsiveContainer>

          {result.anomalies?.length > 0 && (
            <div style={{ marginTop: 16 }}>
              <h3 style={{ color: "#e74c3c" }}>⚠ {result.anomalies.length} Anomalies Detected</h3>
              <table style={{ borderCollapse: "collapse", width: "100%" }}>
                <thead>
                  <tr style={{ background: "#f2f3f4" }}>
                    {["Index", "Actual", "Predicted", "Z-Score"].map(h => (
                      <th key={h} style={{ padding: "8px 12px", textAlign: "left", border: "1px solid #ddd" }}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {result.anomalies.map((a, i) => (
                    <tr key={i}>
                      <td style={{ padding: "6px 12px", border: "1px solid #ddd" }}>{a.index}</td>
                      <td style={{ padding: "6px 12px", border: "1px solid #ddd" }}>{a.actual?.toFixed(2)}</td>
                      <td style={{ padding: "6px 12px", border: "1px solid #ddd" }}>{a.predicted?.toFixed(2)}</td>
                      <td style={{ padding: "6px 12px", border: "1px solid #ddd", color: Math.abs(a.z_score) > 3 ? "#e74c3c" : "#e67e22" }}>
                        {a.z_score?.toFixed(2)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </div>
  );
}
