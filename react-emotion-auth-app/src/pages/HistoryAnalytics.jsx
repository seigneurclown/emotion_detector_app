import React, { useState, useEffect, useCallback } from 'react';
import { Navbar } from '../components/Navbar';
import {
  Chart as ChartJS, ArcElement, Tooltip, Legend, CategoryScale,
  LinearScale, PointElement, LineElement, Title, Filler,
} from 'chart.js';
import { Doughnut, Line } from 'react-chartjs-2';

ChartJS.register(ArcElement, Tooltip, Legend, CategoryScale, LinearScale, PointElement, LineElement, Title, Filler);

const EMOTIONS = ['Happy', 'Neutral', 'Surprise', 'Sad', 'Angry', 'Fear', 'Disgust'];
const EMOTION_COLORS = {
  Happy: '#2ecc71', Neutral: '#95a5a6', Surprise: '#f1c40f',
  Sad: '#3498db', Angry: '#e74c3c', Fear: '#9b59b6', Disgust: '#e67e22',
};
const EMPTY_COMP = {
  cnn: { count: 0, avg_latency_ms: 0, fps: 0, avg_confidence: 0 },
  yolo11: { count: 0, avg_latency_ms: 0, fps: 0, avg_confidence: 0 },
};

export const HistoryAnalytics = () => {
  const [sessions, setSessions] = useState([]);
  const [selectedSession, setSelectedSession] = useState('all');
  const [analytics, setAnalytics] = useState({
    total_logs: 0, dominant_emotion: null, avg_confidence: 0, avg_latency_ms: 0,
    summary: { model_comparison: EMPTY_COMP }, distribution: {}, timeline: [],
  });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const fetchData = useCallback(async (sid) => {
    try {
      setLoading(true); setError('');
      const [sRes, aRes] = await Promise.all([fetch('/api/sessions'), fetch(`/api/analytics/${sid || 'all'}`)]);
      if (sRes.ok) setSessions((await sRes.json()).sessions || []);
      if (!aRes.ok) throw new Error(`HTTP ${aRes.status}`);
      setAnalytics(await aRes.json());
    } catch {
      setError('Không thể tải dữ liệu từ MongoDB. Hãy đảm bảo container emotion_mongodb đang chạy.');
    } finally { setLoading(false); }
  }, []);

  useEffect(() => { fetchData(selectedSession); }, [fetchData, selectedSession]);

  const fmtTime = (iso) => (iso ? new Date(iso).toLocaleTimeString('vi-VN') : '');
  const fmtDate = (iso) => (iso ? new Date(iso).toLocaleString('vi-VN') : '—');
  const comp = analytics.summary?.model_comparison || EMPTY_COMP;
  const cnn = comp.cnn || EMPTY_COMP.cnn;
  const yolo = comp.yolo11 || EMPTY_COMP.yolo11;
  const recentLogs = [...(analytics.timeline || [])].reverse().slice(0, 15);

  const distData = {
    labels: EMOTIONS,
    datasets: [{
      data: EMOTIONS.map((e) => analytics.distribution?.[e] || 0),
      backgroundColor: EMOTIONS.map((e) => EMOTION_COLORS[e]),
      borderColor: '#1e293b', borderWidth: 2,
    }],
  };

  const lineData = {
    labels: (analytics.timeline || []).map((t) => fmtTime(t.timestamp)),
    datasets: [{
      label: 'Độ tin cậy (%)',
      data: (analytics.timeline || []).map((t) => t.confidence),
      borderColor: '#38bdf8', backgroundColor: 'rgba(56,189,248,0.12)', fill: true, tension: 0.3,
      pointBackgroundColor: (analytics.timeline || []).map((t) => EMOTION_COLORS[t.emotion] || '#38bdf8'),
    }],
  };

  const lineOpts = {
    responsive: true, maintainAspectRatio: false,
    plugins: {
      legend: { display: false },
      tooltip: {
        callbacks: {
          label: (ctx) => {
            const item = analytics.timeline?.[ctx.dataIndex];
            return [`Cảm xúc: ${item?.emotion || 'N/A'}`, `Confidence: ${ctx.parsed.y}%`,
              `Mô hình: ${String(item?.model_used).includes('yolo') ? 'YOLOv11' : 'Custom CNN'}`,
              `Độ trễ: ${typeof item?.inference_ms === 'number' ? `${item.inference_ms} ms` : 'N/A'}`];
          },
        },
      },
    },
    scales: {
      x: { ticks: { color: '#94a3b8', maxTicksLimit: 8 }, grid: { color: 'rgba(51,65,85,0.4)' } },
      y: { min: 0, max: 100, ticks: { color: '#94a3b8', callback: (v) => `${v}%` }, grid: { color: 'rgba(51,65,85,0.4)' } },
    },
  };

  return (
    <div className="app-layout">
      <Navbar />
      <main className="main-content">
        <div className="analytics-page">
          <div className="analytics-toolbar">
            <div>
              <h2>History &amp; Emotion Analytics</h2>
              <p className="subtitle">Thống kê cảm xúc &amp; đối chuẩn hiệu năng thực tế (Custom CNN vs YOLOv11)</p>
            </div>
            <div className="toolbar-actions">
              <select value={selectedSession} onChange={(e) => setSelectedSession(e.target.value)} className="session-select">
                <option value="all">Tất cả phiên (All Sessions)</option>
                {sessions.map((s) => <option key={s.session_id} value={s.session_id}>{s.session_id} ({s.total_logs || 0} logs)</option>)}
              </select>
              <button onClick={() => fetchData(selectedSession)} className="btn-refresh" disabled={loading}>
                {loading ? 'Đang tải...' : 'Refresh'}
              </button>
            </div>
          </div>

          {error && <div className="alert-error">{error}</div>}

          <div className="summary-cards-grid summary-cards-4">
            <div className="summary-card">
              <span className="card-label">Tổng lượt nhận diện</span>
              <span className="card-value">{analytics.total_logs}</span>
              <span className="card-subtext">CNN: {cnn.count} | YOLOv11: {yolo.count}</span>
            </div>
            <div className="summary-card">
              <span className="card-label">Cảm xúc chủ đạo</span>
              <span className="card-value" style={{ color: EMOTION_COLORS[analytics.dominant_emotion] || '#94a3b8' }}>
                {analytics.dominant_emotion || 'Chưa có'}
              </span>
              <span className="card-subtext">tần suất cao nhất</span>
            </div>
            <div className="summary-card">
              <span className="card-label">Độ tin cậy trung bình</span>
              <span className="card-value" style={{ color: '#38bdf8' }}>{analytics.avg_confidence}%</span>
              <span className="card-subtext">Average Confidence</span>
            </div>
            <div className="summary-card">
              <span className="card-label">Độ trễ trung bình</span>
              <span className="card-value" style={{ color: '#a78bfa' }}>{analytics.avg_latency_ms ? `${analytics.avg_latency_ms} ms` : '—'}</span>
              <span className="card-subtext">CNN: {cnn.avg_latency_ms || '—'}ms | YOLO11: {yolo.avg_latency_ms || '—'}ms</span>
            </div>
          </div>

          <div className="charts-grid">
            <div className="chart-card">
              <div className="chart-card-header"><h3>Emotion Distribution</h3><span className="chart-badge">7 cảm xúc</span></div>
              <div className="chart-body doughnut-container">
                {analytics.total_logs > 0 ? <Doughnut data={distData} options={{ responsive: true, maintainAspectRatio: false, cutout: '65%', plugins: { legend: { position: 'right', labels: { color: '#f8fafc' } } } }} /> : <div className="chart-empty">Chưa có dữ liệu</div>}
              </div>
            </div>
            <div className="chart-card">
              <div className="chart-card-header"><h3>Confidence Timeline</h3><span className="chart-badge">50 bản ghi gần nhất</span></div>
              <div className="chart-body line-container">
                {analytics.timeline?.length > 0 ? <Line data={lineData} options={lineOpts} /> : <div className="chart-empty">Chưa có dữ liệu</div>}
              </div>
            </div>
          </div>

          <div className="table-card-analytics">
            <div className="table-header"><h3>Đối Chuẩn Hiệu Năng Thực Tế (MongoDB Aggregation)</h3></div>
            <table className="analytics-table">
              <thead><tr><th>Mô hình AI</th><th>Số lượt log</th><th>Độ trễ TB</th><th>FPS</th><th>Độ tin cậy TB</th></tr></thead>
              <tbody>
                <tr><td><span className="model-badge model-badge-cnn">Custom CNN</span></td><td>{cnn.count}</td><td>{cnn.avg_latency_ms ? `${cnn.avg_latency_ms} ms` : '—'}</td><td>{cnn.fps ? `${cnn.fps} FPS` : '—'}</td><td>{cnn.count ? `${cnn.avg_confidence}%` : '—'}</td></tr>
                <tr><td><span className="model-badge model-badge-yolo">YOLOv11</span></td><td>{yolo.count}</td><td>{yolo.avg_latency_ms ? `${yolo.avg_latency_ms} ms` : '—'}</td><td>{yolo.fps ? `${yolo.fps} FPS` : '—'}</td><td>{yolo.count ? `${yolo.avg_confidence}%` : '—'}</td></tr>
              </tbody>
            </table>
          </div>

          <div className="table-card-analytics">
            <div className="table-header"><h3>15 Bản Ghi Log Gần Nhất</h3></div>
            {recentLogs.length === 0 ? <div className="table-empty-box">Chưa có bản ghi nào.</div> : (
              <div className="table-scroll-container">
                <table className="analytics-table">
                  <thead><tr><th>Thời gian</th><th>Cảm xúc</th><th>Mô hình</th><th>Độ trễ</th><th>Confidence</th></tr></thead>
                  <tbody>
                    {recentLogs.map((log, i) => {
                      const c = EMOTION_COLORS[log.emotion] || '#94a3b8';
                      const isYolo = String(log.model_used || '').includes('yolo');
                      return (
                        <tr key={i}>
                          <td className="time-cell">{fmtDate(log.timestamp)}</td>
                          <td><span className="emotion-tag" style={{ backgroundColor: `${c}22`, borderColor: c, color: c }}>{log.emotion}</span></td>
                          <td><span className={`model-badge ${isYolo ? 'model-badge-yolo' : 'model-badge-cnn'}`}>{isYolo ? 'YOLOv11' : 'Custom CNN'}</span></td>
                          <td className="time-cell">{typeof log.inference_ms === 'number' ? `${log.inference_ms} ms` : '—'}</td>
                          <td><strong>{log.confidence}%</strong></td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </main>
    </div>
  );
};
