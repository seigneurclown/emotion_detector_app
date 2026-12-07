import React, { useRef, useState, useEffect, useCallback } from 'react';
import { Navbar } from '../components/Navbar';

const EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral'];
const EMOTION_COLORS = {
  Happy: '#2ecc71', Neutral: '#95a5a6', Surprise: '#f1c40f',
  Sad: '#3498db', Angry: '#e74c3c', Fear: '#9b59b6', Disgust: '#e67e22',
};
const MODEL_LABELS = { cnn: 'Custom CNN (FER-2013)', yolo11: 'YOLOv11 (AffectNet)' };

export const EmotionDetector = () => {
  const [activeLevel, setActiveLevel] = useState('level3');
  const [backendOnline, setBackendOnline] = useState(true);
  const [modelStatus, setModelStatus] = useState({ cnn: { ready: true }, yolo11: { ready: true } });

  // Cấp độ 1: Tập Test có nhãn (Ground Truth)
  const [testInfo, setTestInfo] = useState({ total: 0, counts_by_emotion: {}, samples: [] });
  const [level1Filter, setLevel1Filter] = useState('all');
  const [selectedSampleId, setSelectedSampleId] = useState('');
  const [level1Loading, setLevel1Loading] = useState(false);
  const [level1Error, setLevel1Error] = useState('');
  const [level1Result, setLevel1Result] = useState(null);
  const [level1Score, setLevel1Score] = useState({ total: 0, cnnOk: 0, yoloTotal: 0, yoloOk: 0 });

  // Cấp độ 2 & 3: Upload ảnh & Webcam Realtime
  const videoRef = useRef(null);
  const imageCanvasRef = useRef(null);
  const overlayRef = useRef(null);
  const sendCanvasRef = useRef(null);
  const fileInputRef = useRef(null);

  const [cameraActive, setCameraActive] = useState(false);
  const [uploadedImage, setUploadedImage] = useState(null);
  const [errorMsg, setErrorMsg] = useState('');
  const [logError, setLogError] = useState('');
  const [emotion, setEmotion] = useState(null);
  const [confidence, setConfidence] = useState(0);
  const [faceCount, setFaceCount] = useState(0);
  const [fps, setFps] = useState(0);
  const [selectedModel, setSelectedModel] = useState('cnn');
  const [inferenceMs, setInferenceMs] = useState(0);
  const [snapshots, setSnapshots] = useState([]);
  const [autoLog, setAutoLog] = useState(false);
  const [sessionId, setSessionId] = useState('');
  const [logsCount, setLogsCount] = useState(0);
  const [toast, setToast] = useState('');

  const sessionIdRef = useRef('');
  const loopRef = useRef(null);
  const isSendingRef = useRef(false);
  const lastLogTimeRef = useRef(0);
  const frameCountRef = useRef(0);
  const lastFpsTimeRef = useRef(Date.now());
  const facesRef = useRef([]);
  const lastLatencyRef = useRef(0);
  const lastModelRef = useRef('cnn');

  const showToast = (msg) => {
    setToast(msg);
    setTimeout(() => setToast(''), 2800);
  };

  const loadStatus = useCallback(async () => {
    try {
      const [mRes, tRes] = await Promise.all([fetch('/api/models'), fetch('/api/test-dataset')]);
      if (mRes.ok) {
        setBackendOnline(true);
        const mData = await mRes.json();
        const next = { cnn: { ready: true }, yolo11: { ready: false } };
        (mData.models || []).forEach((m) => { if (m.id in next) next[m.id] = m; });
        setModelStatus(next);
      } else {
        setBackendOnline(false);
      }
      if (tRes.ok) setTestInfo(await tRes.json());
    } catch {
      setBackendOnline(false);
    }
  }, []);

  useEffect(() => { loadStatus(); }, [loadStatus]);

  const runLevel1 = async (sampleId = null) => {
    try {
      setLevel1Loading(true);
      setLevel1Error('');
      const body = sampleId ? { sample_id: sampleId } : { random: true, emotion_filter: level1Filter };
      const res = await fetch('/api/test-dataset/evaluate', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
      });
      const data = await res.json();
      if (!res.ok) { setLevel1Error(data.error || 'Lỗi kiểm thử Cấp độ 1.'); return; }
      setLevel1Result(data);
      setSelectedSampleId(data.sample_id || '');
      setLevel1Score((p) => ({
        total: p.total + 1,
        cnnOk: p.cnnOk + (data.cnn?.is_correct ? 1 : 0),
        yoloTotal: p.yoloTotal + (data.yolo11?.ready ? 1 : 0),
        yoloOk: p.yoloOk + (data.yolo11?.ready && data.yolo11?.is_correct ? 1 : 0),
      }));
    } catch {
      setLevel1Error('Không thể kết nối Flask Backend (:5000).');
    } finally {
      setLevel1Loading(false);
    }
  };

  const drawBoxes = useCallback((faces = []) => {
    const ctx = overlayRef.current?.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, 640, 480);
    faces.forEach(({ box: { x, y, w, h }, emotion: em, confidence: conf }) => {
      const color = EMOTION_COLORS[em] || '#2ecc71';
      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.roundRect ? ctx.roundRect(x, y, w, h, 6) : ctx.rect(x, y, w, h);
      ctx.stroke();
      const text = `${em} (${conf}%)`;
      ctx.font = 'bold 15px Inter, Arial, sans-serif';
      const by = y > 28 ? y - 28 : y;
      ctx.fillStyle = color;
      ctx.fillRect(x, by, ctx.measureText(text).width + 14, 24);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(text, x + 7, by + 17);
    });
  }, []);

  const sendBatchLog = useCallback(async (sid, faces, modelUsed, latency) => {
    if (!faces?.length) return;
    try {
      const res = await fetch('/api/logs', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: sid || `sess_${Date.now()}`,
          model_used: modelUsed || lastModelRef.current,
          inference_ms: typeof latency === 'number' ? latency : lastLatencyRef.current,
          faces,
        }),
      });
      if (res.ok) {
        const d = await res.json();
        setLogError('');
        setLogsCount((p) => p + (d.inserted_count || faces.length));
        showToast(`Đã lưu ${d.inserted_count || faces.length} bản ghi vào MongoDB`);
      } else {
        const d = await res.json().catch(() => ({}));
        setLogError(d.error || `Ghi log thất bại (HTTP ${res.status})`);
      }
    } catch (err) {
      setLogError(`Lỗi kết nối ghi log: ${err.message}`);
    }
  }, []);

  const applyPrediction = useCallback((data, canAutoLog) => {
    const faces = data.faces || [];
    lastModelRef.current = data.model_used || selectedModel;
    if (typeof data.inference_ms === 'number') {
      setInferenceMs(data.inference_ms);
      lastLatencyRef.current = data.inference_ms;
    }
    facesRef.current = faces;
    setFaceCount(faces.length);
    drawBoxes(faces);
    if (faces.length > 0) {
      const best = faces.reduce((a, b) => (b.confidence > a.confidence ? b : a));
      setEmotion(best.emotion);
      setConfidence(best.confidence);
      if (canAutoLog && autoLog && Date.now() - lastLogTimeRef.current >= 2000) {
        if (!sessionIdRef.current) {
          const sid = `sess_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
          sessionIdRef.current = sid;
          setSessionId(sid);
        }
        lastLogTimeRef.current = Date.now();
        sendBatchLog(sessionIdRef.current, faces, data.model_used, data.inference_ms);
      }
    } else {
      setEmotion(null);
      setConfidence(0);
    }
  }, [autoLog, drawBoxes, sendBatchLog, selectedModel]);

  const stopCamera = useCallback(() => {
    if (loopRef.current) { clearInterval(loopRef.current); loopRef.current = null; }
    if (videoRef.current?.srcObject) {
      videoRef.current.srcObject.getTracks().forEach((t) => t.stop());
      videoRef.current.srcObject = null;
    }
    overlayRef.current?.getContext('2d').clearRect(0, 0, 640, 480);
    setCameraActive(false); setFps(0); setEmotion(null); setConfidence(0); setFaceCount(0);
  }, []);

  const startCamera = async () => {
    try {
      setErrorMsg(''); setUploadedImage(null); setActiveLevel('level3');
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.onloadedmetadata = () => { videoRef.current.play(); setCameraActive(true); };
      }
    } catch {
      setErrorMsg('Không thể mở camera. Bạn vẫn có thể dùng Cấp độ 1 hoặc Cấp độ 2.');
    }
  };

  const predictStaticImage = useCallback(async (modelType) => {
    if (!imageCanvasRef.current) return;
    try {
      setErrorMsg('');
      const res = await fetch('/predict', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: imageCanvasRef.current.toDataURL('image/jpeg', 0.85), model_type: modelType }),
      });
      const data = await res.json();
      setBackendOnline(true);
      if (!res.ok) { setErrorMsg(data.error || 'Lỗi suy luận AI.'); drawBoxes([]); return; }
      applyPrediction(data, false);
    } catch {
      setBackendOnline(false);
      setErrorMsg('Chưa kết nối được Flask AI Server (:5000).');
    }
  }, [applyPrediction, drawBoxes]);

  const handleUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (cameraActive) stopCamera();
    setActiveLevel('level2'); setErrorMsg('');
    const reader = new FileReader();
    reader.onload = (ev) => {
      const img = new Image();
      img.onload = () => {
        setUploadedImage({ name: file.name });
        const ctx = imageCanvasRef.current?.getContext('2d');
        if (ctx) {
          ctx.fillStyle = '#0f172a'; ctx.fillRect(0, 0, 640, 480);
          const s = Math.min(640 / img.width, 480 / img.height);
          ctx.drawImage(img, (640 - img.width * s) / 2, (480 - img.height * s) / 2, img.width * s, img.height * s);
          predictStaticImage(selectedModel);
          showToast(`Đã tải ảnh: ${file.name}`);
        }
      };
      img.src = ev.target.result;
    };
    reader.readAsDataURL(file);
    e.target.value = '';
  };

  useEffect(() => {
    if (activeLevel === 'level2' && uploadedImage && !cameraActive) predictStaticImage(selectedModel);
  }, [activeLevel, selectedModel, uploadedImage, cameraActive, predictStaticImage]);

  const handleCapture = () => {
    if (!cameraActive && !uploadedImage) return;
    const c = document.createElement('canvas'); c.width = 640; c.height = 480;
    const ctx = c.getContext('2d');
    ctx.drawImage(cameraActive ? videoRef.current : imageCanvasRef.current, 0, 0, 640, 480);
    if (overlayRef.current) ctx.drawImage(overlayRef.current, 0, 0, 640, 480);
    setSnapshots((p) => [{
      id: `snap_${Date.now()}`, url: c.toDataURL('image/png'),
      emotion: emotion || 'No Face', confidence: confidence || 0,
      model: MODEL_LABELS[selectedModel], time: new Date().toLocaleTimeString('vi-VN'),
    }, ...p.slice(0, 7)]);
    if (facesRef.current.length > 0) {
      const sid = sessionIdRef.current || `sess_${Date.now()}`;
      if (!sessionIdRef.current) { setSessionId(sid); sessionIdRef.current = sid; }
      sendBatchLog(sid, facesRef.current);
    } else { showToast('Đã chụp ảnh khung hình!'); }
  };

  useEffect(() => {
    if (!cameraActive || activeLevel !== 'level3') return;
    if (!sendCanvasRef.current) {
      const c = document.createElement('canvas'); c.width = 640; c.height = 480; sendCanvasRef.current = c;
    }
    const sCtx = sendCanvasRef.current.getContext('2d');
    loopRef.current = setInterval(async () => {
      if (isSendingRef.current || !videoRef.current || videoRef.current.readyState < 2) return;
      isSendingRef.current = true;
      try {
        sCtx.drawImage(videoRef.current, 0, 0, 640, 480);
        const res = await fetch('/predict', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ image: sendCanvasRef.current.toDataURL('image/jpeg', 0.6), model_type: selectedModel }),
        });
        const data = await res.json();
        setBackendOnline(true);
        if (!res.ok) { setErrorMsg(data.error || 'Lỗi suy luận AI.'); drawBoxes([]); return; }
        setErrorMsg('');
        frameCountRef.current++;
        if (Date.now() - lastFpsTimeRef.current >= 1000) {
          setFps(frameCountRef.current); frameCountRef.current = 0; lastFpsTimeRef.current = Date.now();
        }
        applyPrediction(data, true);
      } catch {
        setBackendOnline(false);
        setErrorMsg('Không kết nối được Flask AI Server (:5000).');
      } finally { isSendingRef.current = false; }
    }, 150);
    return () => clearInterval(loopRef.current);
  }, [cameraActive, activeLevel, selectedModel, applyPrediction, drawBoxes]);

  useEffect(() => () => stopCamera(), [stopCamera]);

  const isDisplayActive = (activeLevel === 'level3' && cameraActive) || (activeLevel === 'level2' && Boolean(uploadedImage));
  const filteredSamples = level1Filter === 'all' ? testInfo.samples : testInfo.samples.filter((s) => s.ground_truth === level1Filter);

  return (
    <div className="app-layout">
      <Navbar />
      <main className="main-content">
        {toast && <div className="toast">{toast}</div>}
        <input type="file" accept="image/*" ref={fileInputRef} onChange={handleUpload} hidden />

        <div className="detector-container">
          {!backendOnline && (
            <div className="alert-error">
              Chưa kết nối được Flask AI Server (:5000). Hãy chạy <code>npm run dev</code> rồi bấm{' '}
              <button onClick={loadStatus} className="btn-secondary">Kết nối lại</button>
            </div>
          )}

          <div className="level-tabs-bar">
            {[['level1', 'Cấp độ 1: Kiểm thử Tập Test (Ground Truth)'],
              ['level2', 'Cấp độ 2: Upload Ảnh Bất Kỳ'],
              ['level3', 'Cấp độ 3: Webcam Realtime & Auto-Log']].map(([id, label]) => (
              <button key={id} className={`level-tab-btn ${activeLevel === id ? 'active' : ''}`}
                onClick={() => { if (id !== 'level3' && cameraActive) stopCamera(); setErrorMsg(''); setActiveLevel(id); }}>
                {label}
              </button>
            ))}
          </div>

          {activeLevel === 'level1' ? (
            <div className="level1-panel">
              <div className="control-bar">
                <div>
                  <h2>Cấp độ 1 — Kiểm Thử Tập Test ({testInfo.total} ảnh)</h2>
                  <p className="subtitle">Đối chiếu nhãn thật (Ground Truth) giữa Custom CNN &amp; YOLOv11</p>
                </div>
                <div className="control-actions">
                  <select value={level1Filter} onChange={(e) => setLevel1Filter(e.target.value)} className="select-filter">
                    <option value="all">Tất cả ({testInfo.total})</option>
                    {EMOTIONS.map((em) => <option key={em} value={em}>{em} ({testInfo.counts_by_emotion?.[em] || 0})</option>)}
                  </select>
                  <select value={selectedSampleId} onChange={(e) => e.target.value && runLevel1(e.target.value)} className="select-filter">
                    <option value="">-- Chọn ảnh --</option>
                    {filteredSamples.map((s) => <option key={s.id} value={s.id}>[{s.ground_truth}] {s.filename}</option>)}
                  </select>
                  <button onClick={() => runLevel1(null)} className="btn-primary" disabled={level1Loading || !testInfo.total}>
                    {level1Loading ? 'Đang chạy...' : 'Random Ảnh Test'}
                  </button>
                </div>
              </div>
              {level1Error && <div className="alert-error">{level1Error}</div>}

              <div className="level1-grid">
                <div className="stat-card level1-image-card">
                  <span className="stat-label">Ảnh tập Test chưa huấn luyện</span>
                  {level1Result ? (
                    <>
                      <div className="level1-img-box"><img src={level1Result.image_data} alt={level1Result.sample_id} /></div>
                      <div className="level1-gt-banner">
                        Nhãn thật: <strong style={{ color: EMOTION_COLORS[level1Result.ground_truth] }}>{level1Result.ground_truth}</strong>
                      </div>
                    </>
                  ) : <div className="level1-empty-box">Bấm "Random Ảnh Test" hoặc chọn 1 ảnh để bắt đầu.</div>}
                </div>

                <div className="level1-compare-col">
                  {[['cnn', 'Model 1: Custom CNN (FER-2013)', 'model-badge-cnn'],
                    ['yolo11', 'Model 2: YOLOv11 (AffectNet)', 'model-badge-yolo']].map(([key, title, cls]) => {
                    const res = level1Result?.[key];
                    return (
                      <div key={key} className="stat-card">
                        <div className="stat-header">
                          <span className={`model-badge ${cls}`}>{title}</span>
                          {res?.ready && <span className={`verdict-badge ${res.is_correct ? 'verdict-pass' : 'verdict-fail'}`}>{res.is_correct ? 'ĐÚNG' : 'SAI'}</span>}
                        </div>
                        {res ? (res.ready ? (
                          <div className="level1-model-metrics">
                            <div>Dự đoán: <strong style={{ color: EMOTION_COLORS[res.predicted] }}>{res.predicted}</strong> ({res.confidence}%)</div>
                            <div>Độ trễ: <strong>{res.inference_ms} ms ({res.fps} FPS)</strong></div>
                          </div>
                        ) : <p className="subtitle">{res.note}</p>) : <p className="subtitle">Sẵn sàng</p>}
                      </div>
                    );
                  })}
                  <div className="stat-card">
                    <span className="stat-label">Tỷ lệ đúng cộng dồn</span>
                    <div className="level1-model-metrics">
                      <div>Custom CNN: <strong>{level1Score.cnnOk}/{level1Score.total}</strong> ({level1Score.total ? ((level1Score.cnnOk / level1Score.total) * 100).toFixed(1) : '0.0'}%)</div>
                      <div>YOLOv11: <strong>{level1Score.yoloOk}/{level1Score.yoloTotal}</strong> ({level1Score.yoloTotal ? ((level1Score.yoloOk / level1Score.yoloTotal) * 100).toFixed(1) : '0.0'}%)</div>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <>
              <div className="control-bar">
                <div>
                  <h2>{activeLevel === 'level2' ? 'Cấp độ 2 — Upload Ảnh Bất Kỳ' : 'Cấp độ 3 — Webcam Realtime & Auto-Log'}</h2>
                  <p className="subtitle">Chuyển đổi độc lập giữa Custom CNN (FER-2013) &amp; YOLOv11 (AffectNet)</p>
                </div>
                <div className="control-actions">
                  <select value={selectedModel} onChange={(e) => { setSelectedModel(e.target.value); showToast(`Đã chọn ${MODEL_LABELS[e.target.value]}`); }} className="select-filter">
                    <option value="cnn">Model 1: Custom CNN (FER-2013)</option>
                    <option value="yolo11">Model 2: YOLOv11 (AffectNet){!modelStatus.yolo11?.ready ? ' [Chưa sẵn sàng]' : ''}</option>
                  </select>
                  {activeLevel === 'level3' && (
                    <>
                      <label className="toggle-label">
                        <input type="checkbox" checked={autoLog} onChange={(e) => {
                          setAutoLog(e.target.checked);
                          if (e.target.checked) {
                            const sid = `sess_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
                            setLogError('');
                            setSessionId(sid); sessionIdRef.current = sid; setLogsCount(0); showToast(`Bắt đầu phiên: ${sid}`);
                          } else { setLogError(''); showToast('Đã dừng Auto-Log'); }
                        }} />
                        <span>Auto-Log DB</span>
                      </label>
                      <button onClick={cameraActive ? stopCamera : startCamera} className={cameraActive ? 'btn-danger' : 'btn-success'}>
                        {cameraActive ? 'Stop Camera' : 'Start Camera'}
                      </button>
                    </>
                  )}
                  {activeLevel === 'level2' && <button onClick={() => fileInputRef.current?.click()} className="btn-primary">Chọn Ảnh Upload</button>}
                  <button onClick={handleCapture} className="btn-accent" disabled={!isDisplayActive}>Chụp Ảnh &amp; Log</button>
                </div>
              </div>
              {errorMsg && <div className="alert-error">{errorMsg}</div>}
              {logError && <div className="alert-error">{logError}</div>}

              <div className="detector-grid">
                <div className="video-card">
                  <div className="video-wrapper">
                    <video ref={videoRef} width="640" height="480" playsInline muted style={{ display: activeLevel === 'level3' && cameraActive ? 'block' : 'none' }} />
                    <canvas ref={imageCanvasRef} width="640" height="480" style={{ display: activeLevel === 'level2' && uploadedImage ? 'block' : 'none' }} />
                    <canvas ref={overlayRef} width="640" height="480" className="canvas-overlay" style={{ display: isDisplayActive ? 'block' : 'none' }} />
                    {!isDisplayActive && (
                      <div className="camera-placeholder">
                        <h3>{activeLevel === 'level2' ? 'Chưa có ảnh tải lên' : 'Camera đang tắt'}</h3>
                        <button onClick={activeLevel === 'level2' ? () => fileInputRef.current?.click() : startCamera} className="btn-primary">
                          {activeLevel === 'level2' ? 'Chọn Ảnh Từ Máy' : 'Bật Webcam'}
                        </button>
                      </div>
                    )}
                  </div>
                  <div className="stream-footer">
                    <span className="status-indicator">
                      <span className={`dot ${isDisplayActive ? 'online' : 'offline'}`}></span>
                      {cameraActive ? `${MODEL_LABELS[selectedModel]} (${fps} FPS | ${inferenceMs} ms)` : uploadedImage ? `${uploadedImage.name} (${inferenceMs} ms)` : 'Chờ nguồn hình ảnh'}
                    </span>
                    <span className="faces-badge">Số khuôn mặt: <strong>{faceCount}</strong></span>
                  </div>
                </div>

                <div className="telemetry-panel">
                  <div className="stat-card emotion-focus-card">
                    <span className="stat-label">Cảm xúc phát hiện</span>
                    {emotion ? <div className="emotion-name" style={{ color: EMOTION_COLORS[emotion] }}>{emotion}</div>
                      : <div className="emotion-empty">{isDisplayActive ? 'Chưa phát hiện khuôn mặt' : 'Chờ dữ liệu'}</div>}
                  </div>
                  <div className="stat-card">
                    <div className="stat-header"><span className="stat-label">Độ tin cậy</span><span className="confidence-value">{confidence}%</span></div>
                    <div className="progress-bar-bg"><div className="progress-bar-fill" style={{ width: `${confidence}%`, backgroundColor: EMOTION_COLORS[emotion] || '#3b82f6' }}></div></div>
                  </div>
                  <div className="stat-card info-card">
                    <div className="mini-stat"><span className="mini-label">Model</span><span className="mini-value">{MODEL_LABELS[selectedModel]}</span></div>
                    <div className="mini-stat"><span className="mini-label">Độ trễ</span><span className="mini-value">{inferenceMs ? `${inferenceMs} ms` : '—'}</span></div>
                    <div className="mini-stat"><span className="mini-label">Logs (MongoDB)</span><span className="mini-value">{logsCount}</span></div>
                    <div className="mini-stat"><span className="mini-label">Auto-Log</span><span className={`status-tag ${autoLog ? 'tag-active' : 'tag-muted'}`}>{autoLog ? 'Active (2s)' : 'Off'}</span></div>
                  </div>
                </div>
              </div>

              {snapshots.length > 0 && (
                <div className="snapshots-card">
                  <div className="stat-header">
                    <h3>Ảnh Đã Chụp ({snapshots.length})</h3>
                    <button onClick={() => setSnapshots([])} className="btn-secondary">Xóa</button>
                  </div>
                  <div className="snapshots-grid">
                    {snapshots.map((s) => (
                      <div key={s.id} className="snapshot-item">
                        <img src={s.url} alt={s.emotion} />
                        <div className="snapshot-meta">
                          <strong style={{ color: EMOTION_COLORS[s.emotion] || '#38bdf8' }}>{s.emotion} ({s.confidence}%)</strong>
                          <span>{s.model} • {s.time}</span>
                          <a href={s.url} download={`emotion_${s.emotion}_${Date.now()}.png`} className="btn-primary">Tải Ảnh PNG</a>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </main>
    </div>
  );
};
