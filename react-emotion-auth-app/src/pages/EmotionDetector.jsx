import React, { useRef, useState, useEffect, useCallback } from 'react';
import { Navbar } from '../components/Navbar';
import { useAuth } from '../context/AuthContext';

const EMOTION_COLORS = {
  Happy: '#2ecc71',
  Neutral: '#95a5a6',
  Surprise: '#f1c40f',
  Sad: '#3498db',
  Angry: '#e74c3c',
  Fear: '#9b59b6',
  Disgust: '#e67e22',
};

const MODEL_LABELS = {
  cnn: 'Custom CNN (FER-2013)',
  yolo11: 'YOLOv11 + Cảm xúc (AffectNet)',
  yolo11_all: 'YOLOv11 Đa vật thể & Cảm xúc (Webcam)',
};

export const EmotionDetector = () => {
  const { user } = useAuth();

  const videoRef = useRef(null);
  const imageCanvasRef = useRef(null);
  const overlayRef = useRef(null);
  const sendCanvasRef = useRef(null);
  const fileInputRef = useRef(null);

  const [cameraActive, setCameraActive] = useState(false);
  const [uploadedImage, setUploadedImage] = useState(null); // { name, dataUrl }
  const [cameraError, setCameraError] = useState('');
  const [currentEmotion, setCurrentEmotion] = useState(null);
  const [currentConfidence, setCurrentConfidence] = useState(0);
  const [faceCount, setFaceCount] = useState(0);
  const [objectCount, setObjectCount] = useState(0);
  const [detectedObjectsList, setDetectedObjectsList] = useState([]);
  const [fps, setFps] = useState(0);
  const [selectedModel, setSelectedModel] = useState('cnn');
  const [inferenceMs, setInferenceMs] = useState(0);

  // Thư viện ảnh chụp (Snapshots Gallery)
  const [snapshots, setSnapshots] = useState([]);

  // Auto-Log state & session
  const [autoLog, setAutoLog] = useState(false);
  const [sessionId, setSessionId] = useState('');
  const [sessionLogsCount, setSessionLogsCount] = useState(0);
  const [toastMessage, setToastMessage] = useState('');

  const sessionIdRef = useRef('');
  const loopRef = useRef(null);
  const isSendingRef = useRef(false);
  const lastAutoLogTimeRef = useRef(0);
  const frameCountRef = useRef(0);
  const lastFpsTimeRef = useRef(Date.now());
  const currentFacesRef = useRef([]);
  const currentObjectsRef = useRef([]);
  const lastInferenceMsRef = useRef(0);
  const lastModelUsedRef = useRef('cnn');

  // Toast notification
  const showToast = (msg) => {
    setToastMessage(msg);
    setTimeout(() => {
      setToastMessage('');
    }, 2800);
  };

  // Toggle Auto-Log handler
  const handleToggleAutoLog = (e) => {
    const isChecked = e.target.checked;
    setAutoLog(isChecked);

    if (isChecked) {
      const newSessionId = `sess_${Date.now()}_${Math.random().toString(36).substring(2, 6)}`;
      setSessionId(newSessionId);
      sessionIdRef.current = newSessionId;
      setSessionLogsCount(0);
      showToast(`Bắt đầu phiên Auto-Log: ${newSessionId}`);
    } else {
      showToast('Đã dừng Auto-Log');
    }
  };

  // Vẽ bounding box cảm xúc và vật thể YOLOv11 lên canvas overlay
  const drawBoxes = useCallback((faces = [], objects = []) => {
    if (!overlayRef.current) return;
    const ctx = overlayRef.current.getContext('2d');
    ctx.clearRect(0, 0, 640, 480);

    // 1. Vẽ bounding box đa vật thể YOLOv11 (nếu ở chế độ yolo11_all)
    objects.forEach((obj) => {
      const { x, y, w, h } = obj.box;
      const color = '#06b6d4'; // Cyan cho vật thể YOLO

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(x, y, w, h);
      ctx.restore();

      const text = `YOLO: ${obj.label} (${obj.confidence}%)`;
      ctx.font = 'bold 13px Inter, Arial, sans-serif';
      const textWidth = ctx.measureText(text).width;
      const badgeY = y + h > 455 ? y + h - 24 : y + h;

      ctx.fillStyle = 'rgba(6, 182, 212, 0.88)';
      ctx.fillRect(x, badgeY, textWidth + 12, 22);
      ctx.fillStyle = '#ffffff';
      ctx.fillText(text, x + 6, badgeY + 15);
    });

    // 2. Vẽ bounding box khuôn mặt & cảm xúc
    faces.forEach((item) => {
      const { x, y, w, h } = item.box;
      const emotion = item.emotion;
      const color = EMOTION_COLORS[emotion] || '#2ecc71';

      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.beginPath();
      if (ctx.roundRect) {
        ctx.roundRect(x, y, w, h, 6);
      } else {
        ctx.rect(x, y, w, h);
      }
      ctx.stroke();

      const text = `${emotion} (${item.confidence}%)`;
      ctx.font = 'bold 15px Inter, Arial, sans-serif';
      const textWidth = ctx.measureText(text).width;

      const badgeY = y > 28 ? y - 28 : y;
      ctx.fillStyle = color;
      ctx.fillRect(x, badgeY, textWidth + 14, 24);

      ctx.fillStyle = '#ffffff';
      ctx.fillText(text, x + 7, badgeY + 17);
    });
  }, []);

  // Gửi batch log đến MongoDB qua Flask POST /api/logs (kèm model_used & inference_ms)
  const sendBatchLog = useCallback(
    async (currentSessionId, facesToLog, modelUsedOverride, latencyOverride) => {
      if (!facesToLog || facesToLog.length === 0) return;

      const resolvedModel = modelUsedOverride || lastModelUsedRef.current || selectedModel;
      const resolvedLatency =
        typeof latencyOverride === 'number' ? latencyOverride : lastInferenceMsRef.current;

      try {
        const payload = {
          session_id: currentSessionId || `sess_${Date.now()}`,
          user_email: user?.email || 'anonymous@user.com',
          model_used: resolvedModel,
          inference_ms: resolvedLatency,
          faces: facesToLog.map((f) => ({
            ...f,
            model_used: f.model_used || f.model || resolvedModel,
            inference_ms:
              typeof f.inference_ms === 'number' ? f.inference_ms : resolvedLatency,
          })),
        };

        const res = await fetch('/api/logs', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });

        if (res.ok) {
          const data = await res.json();
          const count = data.inserted_count || facesToLog.length;
          setSessionLogsCount((prev) => prev + count);
          showToast(`Đã lưu ${count} bản ghi vào MongoDB`);
        }
      } catch (err) {
        console.error('Lỗi khi gửi log đến MongoDB:', err);
      }
    },
    [user, selectedModel]
  );

  // Cập nhật state từ kết quả trả về của /predict
  const applyPredictionResponse = useCallback(
    (data, shouldAutoLog = false) => {
      const faces = data.faces || [];
      const objects = data.objects || [];
      const usedModel = data.model_used || selectedModel;
      lastModelUsedRef.current = usedModel;

      if (typeof data.inference_ms === 'number') {
        setInferenceMs(data.inference_ms);
        lastInferenceMsRef.current = data.inference_ms;
      }
      currentFacesRef.current = faces;
      currentObjectsRef.current = objects;
      setFaceCount(faces.length);
      setObjectCount(objects.length);
      setDetectedObjectsList(objects.map((o) => `${o.label} (${o.confidence}%)`));
      drawBoxes(faces, objects);

      if (faces.length > 0) {
        const bestFace = faces.reduce((prev, curr) =>
          curr.confidence > prev.confidence ? curr : prev
        );
        setCurrentEmotion(bestFace.emotion);
        setCurrentConfidence(bestFace.confidence);

        if (shouldAutoLog && autoLog && sessionIdRef.current) {
          const now = Date.now();
          if (now - lastAutoLogTimeRef.current >= 2000) {
            lastAutoLogTimeRef.current = now;
            sendBatchLog(sessionIdRef.current, faces, usedModel, data.inference_ms);
          }
        }
      } else {
        setCurrentEmotion(null);
        setCurrentConfidence(0);
      }
    },
    [autoLog, drawBoxes, sendBatchLog, selectedModel]
  );

  // Stop Camera
  const stopCamera = useCallback(() => {
    if (loopRef.current) {
      clearInterval(loopRef.current);
      loopRef.current = null;
    }

    if (videoRef.current && videoRef.current.srcObject) {
      const stream = videoRef.current.srcObject;
      const tracks = stream.getTracks();
      tracks.forEach((track) => track.stop());
      videoRef.current.srcObject = null;
    }

    if (overlayRef.current) {
      const ctx = overlayRef.current.getContext('2d');
      ctx.clearRect(0, 0, 640, 480);
    }

    setCameraActive(false);
    setFps(0);
    setCurrentEmotion(null);
    setCurrentConfidence(0);
    setFaceCount(0);
    setObjectCount(0);
    setDetectedObjectsList([]);
  }, []);

  // Start Camera
  const startCamera = async () => {
    try {
      setCameraError('');
      setUploadedImage(null);
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 },
        audio: false,
      });

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.onloadedmetadata = () => {
          videoRef.current.play();
          setCameraActive(true);
        };
      }
    } catch (err) {
      console.error('Camera access error:', err);
      setCameraError('Không thể truy cập camera. Bạn vẫn có thể dùng nút "Input Ảnh" để nhận diện trên ảnh tĩnh.');
    }
  };

  // Nhận diện trên 1 ảnh tĩnh (Input Ảnh)
  const predictUploadedCanvas = useCallback(
    async (modelToUse) => {
      if (!imageCanvasRef.current) return;
      try {
        const base64Data = imageCanvasRef.current.toDataURL('image/jpeg', 0.85);
        const response = await fetch('/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ image: base64Data, model_type: modelToUse }),
        });
        if (response.ok) {
          const data = await response.json();
          applyPredictionResponse(data, false);
        }
      } catch (err) {
        console.error('Lỗi nhận diện ảnh tải lên:', err);
        showToast('Lỗi kết nối AI Server khi phân tích ảnh');
      }
    },
    [applyPredictionResponse]
  );

  // Xử lý khi người dùng chọn file từ nút "Input Ảnh"
  const handleImageUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (cameraActive) {
      stopCamera();
    }
    setCameraError('');

    const reader = new FileReader();
    reader.onload = (event) => {
      const dataUrl = event.target.result;
      const img = new Image();
      img.onload = () => {
        setUploadedImage({ name: file.name, dataUrl });
        if (imageCanvasRef.current) {
          const ctx = imageCanvasRef.current.getContext('2d');
          ctx.fillStyle = '#0f172a';
          ctx.fillRect(0, 0, 640, 480);

          // Vẽ ảnh giữ đúng tỷ lệ (aspect ratio) vào khung 640x480
          const scale = Math.min(640 / img.width, 480 / img.height);
          const drawW = img.width * scale;
          const drawH = img.height * scale;
          const offsetX = (640 - drawW) / 2;
          const offsetY = (480 - drawH) / 2;
          ctx.drawImage(img, offsetX, offsetY, drawW, drawH);

          predictUploadedCanvas(selectedModel);
          showToast(`Đã tải ảnh: ${file.name}`);
        }
      };
      img.src = dataUrl;
    };
    reader.readAsDataURL(file);
    e.target.value = '';
  };

  // Khi đang mở Ảnh Input mà người dùng đổi Model (CNN <-> YOLOv11), tự động phân tích lại ảnh đó
  useEffect(() => {
    if (uploadedImage && !cameraActive) {
      predictUploadedCanvas(selectedModel);
    }
  }, [selectedModel, uploadedImage, cameraActive, predictUploadedCanvas]);

  // Chức năng Chụp Ảnh (Snapshot) & Lưu Log vào MongoDB
  const handleCaptureAndLog = () => {
    if (!cameraActive && !uploadedImage) {
      showToast('Hãy bật Camera hoặc Input Ảnh trước khi chụp');
      return;
    }

    // Ghép khung hình gốc (Video hoặc Ảnh Input) + Lớp Bounding Box Overlay thành 1 ảnh hoàn chỉnh
    const compositeCanvas = document.createElement('canvas');
    compositeCanvas.width = 640;
    compositeCanvas.height = 480;
    const ctx = compositeCanvas.getContext('2d');

    if (cameraActive && videoRef.current) {
      ctx.drawImage(videoRef.current, 0, 0, 640, 480);
    } else if (uploadedImage && imageCanvasRef.current) {
      ctx.drawImage(imageCanvasRef.current, 0, 0, 640, 480);
    }

    if (overlayRef.current) {
      ctx.drawImage(overlayRef.current, 0, 0, 640, 480);
    }

    const snapshotDataUrl = compositeCanvas.toDataURL('image/png');
    const newSnap = {
      id: `snap_${Date.now()}`,
      url: snapshotDataUrl,
      emotion: currentEmotion || 'No Face',
      confidence: currentConfidence || 0,
      model: MODEL_LABELS[selectedModel] || selectedModel,
      source: cameraActive ? 'Webcam' : `Ảnh: ${uploadedImage?.name || 'Upload'}`,
      objectsCount: objectCount,
      time: new Date().toLocaleTimeString('vi-VN'),
    };

    setSnapshots((prev) => [newSnap, ...prev.slice(0, 7)]);

    // Nếu có khuôn mặt thì lưu luôn vào MongoDB
    if (currentFacesRef.current.length > 0) {
      const activeSession = sessionIdRef.current || `sess_${Date.now()}`;
      if (!sessionIdRef.current) {
        setSessionId(activeSession);
        sessionIdRef.current = activeSession;
      }
      sendBatchLog(activeSession, currentFacesRef.current);
    } else {
      showToast('Đã chụp ảnh khung hình hiện tại!');
    }
  };

  // Tải ảnh đã chụp về máy
  const handleDownloadSnapshot = (snap) => {
    const link = document.createElement('a');
    link.href = snap.url;
    link.download = `emotion_${snap.emotion}_${Date.now()}.png`;
    link.click();
  };

  // Detection Loop cho Live Webcam
  useEffect(() => {
    if (!cameraActive) return;

    if (!sendCanvasRef.current) {
      const canvas = document.createElement('canvas');
      canvas.width = 640;
      canvas.height = 480;
      sendCanvasRef.current = canvas;
    }

    const sendCanvas = sendCanvasRef.current;
    const sendCtx = sendCanvas.getContext('2d');

    loopRef.current = setInterval(async () => {
      if (isSendingRef.current || !videoRef.current || videoRef.current.readyState < 2) {
        return;
      }

      isSendingRef.current = true;

      try {
        sendCtx.drawImage(videoRef.current, 0, 0, 640, 480);
        const base64Data = sendCanvas.toDataURL('image/jpeg', 0.6);

        const response = await fetch('/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ image: base64Data, model_type: selectedModel }),
        });

        if (response.ok) {
          const data = await response.json();

          // Tính FPS
          frameCountRef.current++;
          const now = Date.now();
          if (now - lastFpsTimeRef.current >= 1000) {
            setFps(frameCountRef.current);
            frameCountRef.current = 0;
            lastFpsTimeRef.current = now;
          }

          applyPredictionResponse(data, true);
        }
      } catch (err) {
        console.error('Frame prediction error:', err);
      } finally {
        isSendingRef.current = false;
      }
    }, 160);

    return () => {
      if (loopRef.current) {
        clearInterval(loopRef.current);
      }
    };
  }, [cameraActive, selectedModel, applyPredictionResponse]);

  // Dọn dẹp webcam khi unmount
  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, [stopCamera]);

  const isDisplayActive = cameraActive || Boolean(uploadedImage);

  return (
    <div className="app-layout">
      <Navbar />

      <main className="main-content">
        {toastMessage && <div className="toast">{toastMessage}</div>}

        {/* Input file ẩn phục vụ chức năng Input Ảnh */}
        <input
          type="file"
          accept="image/*"
          ref={fileInputRef}
          onChange={handleImageUpload}
          style={{ display: 'none' }}
        />

        <div className="detector-container">
          {/* Top Control Bar */}
          <div className="control-bar">
            <div className="control-left">
              <h2>Real-Time Facial Emotion &amp; YOLOv11 Vision</h2>
              <p className="subtitle">
                Tích hợp Custom CNN (FER-2013) &amp; YOLOv11 (AffectNet / Webcam Object Detection)
              </p>
            </div>

            <div className="control-actions">
              <select
                value={selectedModel}
                onChange={(e) => {
                  const val = e.target.value;
                  setSelectedModel(val);
                  showToast(`Đã chuyển sang: ${MODEL_LABELS[val]}`);
                }}
                className="select-filter"
                title="Chọn kiến trúc mô hình AI nhận diện"
              >
                <option value="cnn">Model 1: Custom CNN (FER-2013)</option>
                <option value="yolo11">Model 2: YOLOv11 + Cảm xúc (AffectNet)</option>
                <option value="yolo11_all">Model 3: YOLOv11 Đa vật thể &amp; Cảm xúc (Webcam)</option>
              </select>

              <label className="toggle-label" title="Tự động ghi log vào MongoDB mỗi 2 giây">
                <input
                  type="checkbox"
                  checked={autoLog}
                  onChange={handleToggleAutoLog}
                />
                <span className="toggle-text">Auto-Log DB</span>
              </label>

              {cameraActive ? (
                <button onClick={stopCamera} className="btn-danger">
                  Stop Camera
                </button>
              ) : (
                <button onClick={startCamera} className="btn-success">
                  Start Camera
                </button>
              )}

              <button
                onClick={() => fileInputRef.current?.click()}
                className="btn-secondary"
                title="Tải ảnh từ máy tính lên để nhận diện cảm xúc & vật thể"
              >
                📁 Input Ảnh
              </button>

              <button
                onClick={handleCaptureAndLog}
                className="btn-accent"
                disabled={!isDisplayActive}
                title="Chụp ảnh khung hình kèm Bounding Box và lưu Log vào MongoDB"
              >
                📸 Chụp Ảnh &amp; Log
              </button>
            </div>
          </div>

          {cameraError && <div className="alert-error">{cameraError}</div>}

          {/* Main Grid: Video/Image Stream + Telemetry */}
          <div className="detector-grid">
            <div className="video-card">
              <div className="video-wrapper">
                <video
                  ref={videoRef}
                  width="640"
                  height="480"
                  playsInline
                  muted
                  style={{ display: cameraActive ? 'block' : 'none' }}
                />
                <canvas
                  ref={imageCanvasRef}
                  width="640"
                  height="480"
                  style={{ display: uploadedImage && !cameraActive ? 'block' : 'none' }}
                />
                <canvas
                  ref={overlayRef}
                  width="640"
                  height="480"
                  className="canvas-overlay"
                  style={{ display: isDisplayActive ? 'block' : 'none' }}
                />

                {!isDisplayActive && (
                  <div className="camera-placeholder">
                    <div className="placeholder-icon">📷</div>
                    <h3>Chưa có nguồn hình ảnh</h3>
                    <p>Bật Webcam thời gian thực hoặc tải ảnh từ máy tính lên để phân tích AI</p>
                    <div style={{ display: 'flex', gap: '0.75rem', marginTop: '1rem' }}>
                      <button onClick={startCamera} className="btn-primary">
                        Bật Webcam
                      </button>
                      <button
                        onClick={() => fileInputRef.current?.click()}
                        className="btn-secondary"
                      >
                        📁 Chọn Ảnh Từ Máy
                      </button>
                    </div>
                  </div>
                )}
              </div>

              <div className="stream-footer">
                <span className="status-indicator">
                  <span className={`dot ${isDisplayActive ? 'online' : 'offline'}`}></span>
                  {cameraActive
                    ? `${MODEL_LABELS[selectedModel]} (${fps} FPS | ${inferenceMs} ms)`
                    : uploadedImage
                    ? `Chế độ Ảnh Tĩnh: ${uploadedImage.name} (${inferenceMs} ms)`
                    : 'Camera Inactive'}
                </span>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                  {uploadedImage && !cameraActive && (
                    <button
                      onClick={() => {
                        setUploadedImage(null);
                        setCurrentEmotion(null);
                        setCurrentConfidence(0);
                        setFaceCount(0);
                        setObjectCount(0);
                      }}
                      className="btn-secondary"
                      style={{ padding: '0.2rem 0.6rem', fontSize: '0.78rem' }}
                    >
                      ✕ Đóng ảnh
                    </button>
                  )}
                  <span className="faces-badge">
                    Khuôn mặt: <strong>{faceCount}</strong>
                    {selectedModel === 'yolo11_all' && (
                      <> | Vật thể YOLO: <strong>{objectCount}</strong></>
                    )}
                  </span>
                </div>
              </div>
            </div>

            {/* Telemetry & Stats Panel */}
            <div className="telemetry-panel">
              <div className="stat-card emotion-focus-card">
                <span className="stat-label">Cảm xúc phát hiện</span>
                {currentEmotion ? (
                  <div className="emotion-display">
                    <span
                      className="emotion-name"
                      style={{ color: EMOTION_COLORS[currentEmotion] || '#fff' }}
                    >
                      {currentEmotion}
                    </span>
                  </div>
                ) : (
                  <div className="emotion-empty">
                    <span>
                      {isDisplayActive
                        ? 'Chưa phát hiện khuôn mặt trong khung hình'
                        : 'Bật Webcam hoặc Input Ảnh để bắt đầu'}
                    </span>
                  </div>
                )}
              </div>

              <div className="stat-card">
                <div className="stat-header">
                  <span className="stat-label">Độ tin cậy (Confidence)</span>
                  <span className="confidence-value">{currentConfidence}%</span>
                </div>
                <div className="progress-bar-bg">
                  <div
                    className="progress-bar-fill"
                    style={{
                      width: `${currentConfidence}%`,
                      backgroundColor: currentEmotion
                        ? EMOTION_COLORS[currentEmotion]
                        : '#3b82f6',
                    }}
                  ></div>
                </div>
              </div>

              <div className="stat-card info-card">
                <div className="mini-stat">
                  <span className="mini-label">Active Model</span>
                  <span className="mini-value" style={{ color: '#a78bfa' }}>
                    {MODEL_LABELS[selectedModel]}
                  </span>
                </div>
                <div className="mini-stat">
                  <span className="mini-label">Inference Latency</span>
                  <span className="mini-value" style={{ color: '#38bdf8' }}>
                    {inferenceMs > 0 ? `${inferenceMs} ms` : '—'}
                  </span>
                </div>
                <div className="mini-stat">
                  <span className="mini-label">Nguồn dữ liệu</span>
                  <span className="mini-value">
                    {cameraActive ? 'Live Webcam' : uploadedImage ? 'Ảnh Upload' : 'Chờ dữ liệu'}
                  </span>
                </div>
                <div className="mini-stat">
                  <span className="mini-label">Session Logs (MongoDB)</span>
                  <span className="mini-value">{sessionLogsCount}</span>
                </div>
              </div>

              {selectedModel === 'yolo11_all' && detectedObjectsList.length > 0 && (
                <div className="stat-card" style={{ padding: '0.85rem 1rem' }}>
                  <span className="stat-label">Vật thể YOLOv11 phát hiện</span>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem', marginTop: '0.5rem' }}>
                    {detectedObjectsList.map((item, idx) => (
                      <span
                        key={idx}
                        style={{
                          fontSize: '0.78rem',
                          padding: '0.2rem 0.55rem',
                          borderRadius: '6px',
                          background: 'rgba(6, 182, 212, 0.15)',
                          border: '1px solid rgba(6, 182, 212, 0.4)',
                          color: '#22d3ee',
                        }}
                      >
                        {item}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              <div className="quick-guide-card">
                <h4>Tính năng hợp nhất (2 Projects)</h4>
                <ul>
                  <li><strong>Live Webcam &amp; Input Ảnh:</strong> Nhận diện trực tiếp hoặc tải ảnh từ máy tính</li>
                  <li><strong>Chụp Ảnh (Snapshot):</strong> Lưu ảnh kèm khung nhận diện &amp; tải file PNG</li>
                  <li><strong>3 Chế độ AI:</strong> Custom CNN, YOLOv11 Cảm xúc &amp; YOLOv11 Đa vật thể</li>
                </ul>
              </div>
            </div>
          </div>

          {/* Thư viện ảnh đã chụp (Captured Snapshots Gallery) */}
          {snapshots.length > 0 && (
            <div className="table-card" style={{ marginTop: '1.5rem', padding: '1.25rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
                <div>
                  <h3 style={{ margin: 0, fontSize: '1.1rem' }}>
                    Ảnh Đã Chụp &amp; Phân Tích ({snapshots.length})
                  </h3>
                  <p className="subtitle" style={{ margin: '0.2rem 0 0 0', fontSize: '0.82rem' }}>
                    Ảnh chụp từ Webcam hoặc Input Ảnh đã được đóng dấu Bounding Box AI
                  </p>
                </div>
                <button
                  onClick={() => setSnapshots([])}
                  className="btn-secondary"
                  style={{ fontSize: '0.8rem', padding: '0.35rem 0.75rem' }}
                >
                  Xóa danh sách ảnh
                </button>
              </div>

              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fill, minmax(220px, 1fr))',
                  gap: '1rem',
                }}
              >
                {snapshots.map((snap) => (
                  <div
                    key={snap.id}
                    style={{
                      background: 'rgba(15, 23, 42, 0.75)',
                      border: '1px solid #334155',
                      borderRadius: '10px',
                      overflow: 'hidden',
                    }}
                  >
                    <img
                      src={snap.url}
                      alt={snap.emotion}
                      style={{ width: '100%', height: '145px', objectFit: 'cover', display: 'block' }}
                    />
                    <div style={{ padding: '0.65rem 0.75rem', fontSize: '0.8rem' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontWeight: 700, marginBottom: '0.25rem' }}>
                        <span style={{ color: EMOTION_COLORS[snap.emotion] || '#38bdf8' }}>
                          {snap.emotion} ({snap.confidence}%)
                        </span>
                        <span style={{ color: '#94a3b8', fontWeight: 400 }}>{snap.time}</span>
                      </div>
                      <div style={{ color: '#94a3b8', fontSize: '0.75rem', marginBottom: '0.5rem' }}>
                        {snap.model} • {snap.source}
                      </div>
                      <button
                        onClick={() => handleDownloadSnapshot(snap)}
                        className="btn-primary"
                        style={{ width: '100%', padding: '0.35rem', fontSize: '0.78rem' }}
                      >
                        ⬇ Tải Ảnh PNG
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
};
