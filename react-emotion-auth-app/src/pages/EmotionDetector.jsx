import React, { useRef, useState, useEffect, useCallback } from 'react';
import { Navbar } from '../components/Navbar';
import { useAuth } from '../context/AuthContext';

const EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral'];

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
  yolo11: 'YOLOv11 (AffectNet)',
};

export const EmotionDetector = () => {
  const { user } = useAuth();

  // Chế độ 3 cấp độ đồ án: 'level1' | 'level2' | 'level3'
  const [activeLevel, setActiveLevel] = useState('level3');

  // Trạng thái kết nối tới Flask AI Server (:5000) & sẵn sàng của 2 mô hình từ /api/models
  const [backendOnline, setBackendOnline] = useState(true);
  const [modelStatus, setModelStatus] = useState({
    cnn: { ready: true },
    yolo11: { ready: true, note: '' },
  });

  // ======================================================
  // STATE CẤP ĐỘ 1: Kiểm thử tập Test (Ground Truth Đúng/Sai)
  // ======================================================
  const [testDatasetInfo, setTestDatasetInfo] = useState({
    total: 0,
    counts_by_emotion: {},
    samples: [],
  });
  const [level1Filter, setLevel1Filter] = useState('all');
  const [selectedSampleId, setSelectedSampleId] = useState('');
  const [level1Loading, setLevel1Loading] = useState(false);
  const [level1Error, setLevel1Error] = useState('');
  const [level1Result, setLevel1Result] = useState(null);
  const [level1Score, setLevel1Score] = useState({
    totalTested: 0,
    cnnCorrect: 0,
    yoloTested: 0,
    yoloCorrect: 0,
  });

  // ======================================================
  // STATE CẤP ĐỘ 2 & 3: Upload Ảnh & Webcam Realtime
  // ======================================================
  const videoRef = useRef(null);
  const imageCanvasRef = useRef(null);
  const overlayRef = useRef(null);
  const sendCanvasRef = useRef(null);
  const fileInputRef = useRef(null);

  const [cameraActive, setCameraActive] = useState(false);
  const [uploadedImage, setUploadedImage] = useState(null);
  const [cameraError, setCameraError] = useState('');
  const [currentEmotion, setCurrentEmotion] = useState(null);
  const [currentConfidence, setCurrentConfidence] = useState(0);
  const [faceCount, setFaceCount] = useState(0);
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
  const lastInferenceMsRef = useRef(0);
  const lastModelUsedRef = useRef('cnn');

  const showToast = (msg) => {
    setToastMessage(msg);
    setTimeout(() => {
      setToastMessage('');
    }, 3000);
  };

  // Kiểm tra trạng thái sẵn sàng của 2 mô hình và tập Test khi tải trang
  const loadSystemStatus = useCallback(async () => {
    try {
      const [modelsRes, testRes] = await Promise.all([
        fetch('/api/models'),
        fetch('/api/test-dataset'),
      ]);
      if (modelsRes.ok) {
        setBackendOnline(true);
        const mData = await modelsRes.json();
        const nextStatus = { cnn: { ready: true }, yolo11: { ready: false, note: '' } };
        (mData.models || []).forEach((m) => {
          if (m.id === 'cnn' || m.id === 'yolo11') {
            nextStatus[m.id] = m;
          }
        });
        setModelStatus(nextStatus);
      } else {
        setBackendOnline(false);
      }
      if (testRes.ok) {
        const tData = await testRes.json();
        setTestDatasetInfo({
          total: tData.total || 0,
          counts_by_emotion: tData.counts_by_emotion || {},
          samples: tData.samples || [],
        });
      }
    } catch (err) {
      console.error('Lỗi kiểm tra trạng thái hệ thống:', err);
      setBackendOnline(false);
    }
  }, []);

  useEffect(() => {
    loadSystemStatus();
  }, [loadSystemStatus]);

  // ======================================================
  // LOGIC CẤP ĐỘ 1: Chọn / Random ảnh tập Test & Đối chiếu Đúng/Sai
  // ======================================================
  const runLevel1Evaluation = async (sampleIdOverride = null) => {
    try {
      setLevel1Loading(true);
      setLevel1Error('');
      const payload = sampleIdOverride
        ? { sample_id: sampleIdOverride }
        : { random: true, emotion_filter: level1Filter };

      const res = await fetch('/api/test-dataset/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      const data = await res.json();
      if (!res.ok) {
        setLevel1Error(data.error || 'Không thể chạy kiểm thử Cấp độ 1.');
        setLevel1Result(null);
        return;
      }

      setLevel1Result(data);
      setSelectedSampleId(data.sample_id || '');
      setLevel1Score((prev) => ({
        totalTested: prev.totalTested + 1,
        cnnCorrect: prev.cnnCorrect + (data.cnn?.is_correct ? 1 : 0),
        yoloTested: prev.yoloTested + (data.yolo11?.ready ? 1 : 0),
        yoloCorrect: prev.yoloCorrect + (data.yolo11?.ready && data.yolo11?.is_correct ? 1 : 0),
      }));
    } catch (err) {
      console.error('Level 1 evaluation error:', err);
      setLevel1Error('Lỗi kết nối tới Flask Backend (:5000).');
    } finally {
      setLevel1Loading(false);
    }
  };

  // ======================================================
  // LOGIC CẤP ĐỘ 2 & 3
  // ======================================================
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

  const drawBoxes = useCallback((faces = []) => {
    if (!overlayRef.current) return;
    const ctx = overlayRef.current.getContext('2d');
    ctx.clearRect(0, 0, 640, 480);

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

  const applyPredictionResponse = useCallback(
    (data, shouldAutoLog = false) => {
      const faces = data.faces || [];
      const usedModel = data.model_used || selectedModel;
      lastModelUsedRef.current = usedModel;

      if (typeof data.inference_ms === 'number') {
        setInferenceMs(data.inference_ms);
        lastInferenceMsRef.current = data.inference_ms;
      }
      currentFacesRef.current = faces;
      setFaceCount(faces.length);
      drawBoxes(faces);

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

  const stopCamera = useCallback(() => {
    if (loopRef.current) {
      clearInterval(loopRef.current);
      loopRef.current = null;
    }

    if (videoRef.current && videoRef.current.srcObject) {
      const stream = videoRef.current.srcObject;
      stream.getTracks().forEach((track) => track.stop());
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
  }, []);

  const startCamera = async () => {
    try {
      setCameraError('');
      setUploadedImage(null);
      setActiveLevel('level3');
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
      setCameraError(
        'Không thể truy cập camera. Bạn vẫn có thể sử dụng Cấp độ 1 (Test Dataset) hoặc Cấp độ 2 (Upload Ảnh).'
      );
    }
  };

  const predictUploadedCanvas = useCallback(
    async (modelToUse) => {
      if (!imageCanvasRef.current) return;
      try {
        setCameraError('');
        const base64Data = imageCanvasRef.current.toDataURL('image/jpeg', 0.85);
        const response = await fetch('/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ image: base64Data, model_type: modelToUse }),
        });
        const rawText = await response.text();
        let data = {};
        try {
          data = rawText ? JSON.parse(rawText) : {};
        } catch {
          setBackendOnline(false);
          setCameraError(
            'Chưa kết nối được Flask AI Server (:5000). Hãy khởi động lại Flask (python app.py) hoặc chạy lại npm run dev.'
          );
          return;
        }
        setBackendOnline(true);
        if (!response.ok) {
          setCameraError(data.error || 'Lỗi suy luận AI.');
          drawBoxes([]);
          setCurrentEmotion(null);
          setCurrentConfidence(0);
          setFaceCount(0);
          return;
        }
        applyPredictionResponse(data, false);
      } catch (err) {
        console.error('Lỗi nhận diện ảnh tải lên:', err);
        setCameraError('Lỗi kết nối AI Server khi phân tích ảnh.');
      }
    },
    [applyPredictionResponse, drawBoxes]
  );

  const handleImageUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (cameraActive) {
      stopCamera();
    }
    setActiveLevel('level2');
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

  useEffect(() => {
    if (activeLevel === 'level2' && uploadedImage && !cameraActive) {
      predictUploadedCanvas(selectedModel);
    }
  }, [activeLevel, selectedModel, uploadedImage, cameraActive, predictUploadedCanvas]);

  const handleCaptureAndLog = () => {
    if (!cameraActive && !uploadedImage) {
      showToast('Hãy bật Camera hoặc tải ảnh lên trước khi chụp');
      return;
    }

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
      source: cameraActive ? 'Cấp độ 3: Webcam' : `Cấp độ 2: ${uploadedImage?.name || 'Upload'}`,
      time: new Date().toLocaleTimeString('vi-VN'),
    };

    setSnapshots((prev) => [newSnap, ...prev.slice(0, 7)]);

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

  const handleDownloadSnapshot = (snap) => {
    const link = document.createElement('a');
    link.href = snap.url;
    link.download = `emotion_${snap.emotion}_${Date.now()}.png`;
    link.click();
  };

  // Detection Loop cho Cấp độ 3 (Webcam Realtime)
  useEffect(() => {
    if (!cameraActive || activeLevel !== 'level3') return;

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

        const rawText = await response.text();
        let data = {};
        try {
          data = rawText ? JSON.parse(rawText) : {};
        } catch {
          setBackendOnline(false);
          setCameraError(
            'Không kết nối được Flask AI Server (:5000). Vui lòng tắt và chạy lại "npm run dev" (hoặc chạy ".\\.venv\\Scripts\\python.exe app.py").'
          );
          drawBoxes([]);
          return;
        }

        setBackendOnline(true);
        if (!response.ok) {
          setCameraError(data.error || 'Lỗi suy luận AI.');
          drawBoxes([]);
          return;
        }

        setCameraError('');
        frameCountRef.current++;
        const now = Date.now();
        if (now - lastFpsTimeRef.current >= 1000) {
          setFps(frameCountRef.current);
          frameCountRef.current = 0;
          lastFpsTimeRef.current = now;
        }

        applyPredictionResponse(data, true);
      } catch (err) {
        console.error('Frame prediction error:', err);
      } finally {
        isSendingRef.current = false;
      }
    }, 150);

    return () => {
      if (loopRef.current) {
        clearInterval(loopRef.current);
      }
    };
  }, [cameraActive, activeLevel, selectedModel, applyPredictionResponse, drawBoxes]);

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, [stopCamera]);

  const handleSwitchLevel = (lvl) => {
    if (lvl !== 'level3' && cameraActive) {
      stopCamera();
    }
    setCameraError('');
    setActiveLevel(lvl);
  };

  const filteredLevel1Samples =
    level1Filter === 'all'
      ? testDatasetInfo.samples
      : testDatasetInfo.samples.filter((s) => s.ground_truth === level1Filter);

  const isDisplayActive = (activeLevel === 'level3' && cameraActive) || (activeLevel === 'level2' && Boolean(uploadedImage));

  return (
    <div className="app-layout">
      <Navbar />

      <main className="main-content">
        {toastMessage && <div className="toast">{toastMessage}</div>}

        <input
          type="file"
          accept="image/*"
          ref={fileInputRef}
          onChange={handleImageUpload}
          style={{ display: 'none' }}
        />

        <div className="detector-container">
          {!backendOnline && (
            <div className="alert-error" style={{ marginBottom: '1rem' }}>
              <strong>Chưa kết nối được Flask AI Server (Port 5000):</strong> Nếu bạn vừa chạy xong Notebook hoặc chỉ mới bật Frontend, hãy tắt Terminal cũ và chạy lại <code>npm run dev</code> (hoặc chạy <code>.\.venv\Scripts\python.exe app.py</code>) rồi bấm{' '}
              <button
                onClick={loadSystemStatus}
                className="btn-secondary"
                style={{ marginLeft: '0.5rem', padding: '0.2rem 0.65rem', fontSize: '0.8rem' }}
              >
                Kết nối lại
              </button>
            </div>
          )}

          {/* Thanh chuyển đổi rõ ràng 3 CẤP ĐỘ ĐỒ ÁN */}
          <div className="level-tabs-bar">
            <button
              className={`level-tab-btn ${activeLevel === 'level1' ? 'active' : ''}`}
              onClick={() => handleSwitchLevel('level1')}
            >
              Cấp độ 1: Kiểm thử Tập Test (Ground Truth)
            </button>
            <button
              className={`level-tab-btn ${activeLevel === 'level2' ? 'active' : ''}`}
              onClick={() => handleSwitchLevel('level2')}
            >
              Cấp độ 2: Upload Ảnh Bất Kỳ
            </button>
            <button
              className={`level-tab-btn ${activeLevel === 'level3' ? 'active' : ''}`}
              onClick={() => handleSwitchLevel('level3')}
            >
              Cấp độ 3: Webcam Realtime &amp; Auto-Log
            </button>
          </div>

          {/* ================================================================ */}
          {/* CẤP ĐỘ 1: CHỌN / RANDOM ẢNH TẬP TEST CHƯA HUẤN LUYỆN (ĐÚNG/SAI)  */}
          {/* ================================================================ */}
          {activeLevel === 'level1' && (
            <div className="level1-panel">
              <div className="control-bar">
                <div className="control-left">
                  <h2>Cấp độ 1 — Kiểm Thử Tập Test Chưa Huấn Luyện (Ground Truth)</h2>
                  <p className="subtitle">
                    Chọn hoặc Random ảnh thật từ <code>test_dataset/</code> ({testDatasetInfo.total} ảnh) để đối chiếu Đúng/Sai giữa 2 mô hình độc lập
                  </p>
                </div>

                <div className="control-actions">
                  <select
                    value={level1Filter}
                    onChange={(e) => setLevel1Filter(e.target.value)}
                    className="select-filter"
                  >
                    <option value="all">Tất cả 7 cảm xúc ({testDatasetInfo.total})</option>
                    {EMOTIONS.map((em) => (
                      <option key={em} value={em}>
                        {em} ({testDatasetInfo.counts_by_emotion?.[em] || 0})
                      </option>
                    ))}
                  </select>

                  <select
                    value={selectedSampleId}
                    onChange={(e) => {
                      const id = e.target.value;
                      setSelectedSampleId(id);
                      if (id) runLevel1Evaluation(id);
                    }}
                    className="select-filter"
                    style={{ maxWidth: '220px' }}
                  >
                    <option value="">-- Chọn ảnh cụ thể --</option>
                    {filteredLevel1Samples.map((s) => (
                      <option key={s.id} value={s.id}>
                        [{s.ground_truth}] {s.filename}
                      </option>
                    ))}
                  </select>

                  <button
                    onClick={() => runLevel1Evaluation(null)}
                    className="btn-primary"
                    disabled={level1Loading || testDatasetInfo.total === 0}
                  >
                    {level1Loading ? 'Đang chạy...' : 'Random Ảnh Test'}
                  </button>

                  <button
                    onClick={loadSystemStatus}
                    className="btn-secondary"
                    title="Quét lại thư mục test_dataset/ và models/"
                  >
                    Quét lại
                  </button>
                </div>
              </div>

              {level1Error && <div className="alert-error">{level1Error}</div>}

              {testDatasetInfo.total === 0 ? (
                <div className="stat-card" style={{ padding: '2rem', textAlign: 'center' }}>
                  <h3 style={{ marginBottom: '0.6rem' }}>Chưa có ảnh kiểm thử thật trong <code>test_dataset/</code></h3>
                  <p className="subtitle" style={{ maxWidth: '680px', margin: '0 auto 1rem' }}>
                    Để chạy Cấp độ 1 đối chiếu nhãn thật (Ground Truth Đúng/Sai), hãy chép ảnh chưa huấn luyện vào 7 thư mục con trong <code>test_dataset/</code> (<code>Angry</code>, <code>Disgust</code>, <code>Fear</code>, <code>Happy</code>, <code>Sad</code>, <code>Surprise</code>, <code>Neutral</code>) hoặc chạy notebook <code>notebooks/Train_YOLOv11_AffectNet_Colab.ipynb</code> rồi giải nén vào thư mục gốc dự án.
                  </p>
                  <button onClick={loadSystemStatus} className="btn-primary">
                    Quét lại thư mục test_dataset/
                  </button>
                </div>
              ) : (
                <div className="level1-grid">
                  {/* Khung hiển thị ảnh tập Test & Ground Truth */}
                  <div className="stat-card level1-image-card">
                    <span className="stat-label">Ảnh kiểm thử từ tập Test chưa huấn luyện</span>
                    {level1Result ? (
                      <>
                        <div className="level1-img-box">
                          <img src={level1Result.image_data} alt={level1Result.sample_id} />
                        </div>
                        <div className="level1-gt-banner">
                          <span>Nhãn thật (Ground Truth):</span>
                          <strong
                            style={{
                              color: EMOTION_COLORS[level1Result.ground_truth] || '#fff',
                              fontSize: '1.25rem',
                            }}
                          >
                            {level1Result.ground_truth}
                          </strong>
                        </div>
                        <div className="card-subtext" style={{ fontFamily: 'monospace' }}>
                          File: test_dataset/{level1Result.sample_id}
                        </div>
                      </>
                    ) : (
                      <div className="level1-empty-box">
                        <p>Bấm <strong>"Random Ảnh Test"</strong> hoặc chọn 1 ảnh cụ thể ở thanh trên để bắt đầu đối chiếu 2 mô hình.</p>
                      </div>
                    )}
                  </div>

                  {/* Khung đối chiếu trực tiếp kết quả 2 mô hình độc lập */}
                  <div className="level1-compare-col">
                    {/* Model 1: Custom CNN */}
                    <div className="stat-card">
                      <div className="stat-header">
                        <span className="model-badge model-badge-cnn">Model 1: Custom CNN (FER-2013)</span>
                        {level1Result && (
                          <span
                            className={`verdict-badge ${
                              level1Result.cnn?.is_correct ? 'verdict-pass' : 'verdict-fail'
                            }`}
                          >
                            {level1Result.cnn?.is_correct ? 'ĐÚNG' : 'SAI'}
                          </span>
                        )}
                      </div>
                      {level1Result ? (
                        <div className="level1-model-metrics">
                          <div>
                            <span className="mini-label">Dự đoán:</span>{' '}
                            <strong style={{ color: EMOTION_COLORS[level1Result.cnn?.predicted] || '#fff' }}>
                              {level1Result.cnn?.predicted}
                            </strong>
                          </div>
                          <div>
                            <span className="mini-label">Độ tin cậy:</span>{' '}
                            <strong>{level1Result.cnn?.confidence}%</strong>
                          </div>
                          <div>
                            <span className="mini-label">Độ trễ / FPS:</span>{' '}
                            <strong>
                              {level1Result.cnn?.inference_ms} ms ({level1Result.cnn?.fps} FPS)
                            </strong>
                          </div>
                        </div>
                      ) : (
                        <p className="subtitle">Sẵn sàng (models/fer2013_model.pth)</p>
                      )}
                    </div>

                    {/* Model 2: YOLOv11 */}
                    <div className="stat-card">
                      <div className="stat-header">
                        <span className="model-badge model-badge-yolo">Model 2: YOLOv11 (AffectNet)</span>
                        {level1Result && level1Result.yolo11?.ready && (
                          <span
                            className={`verdict-badge ${
                              level1Result.yolo11?.is_correct ? 'verdict-pass' : 'verdict-fail'
                            }`}
                          >
                            {level1Result.yolo11?.is_correct ? 'ĐÚNG' : 'SAI'}
                          </span>
                        )}
                      </div>
                      {level1Result ? (
                        level1Result.yolo11?.ready ? (
                          <div className="level1-model-metrics">
                            <div>
                              <span className="mini-label">Dự đoán:</span>{' '}
                              <strong
                                style={{ color: EMOTION_COLORS[level1Result.yolo11?.predicted] || '#fff' }}
                              >
                                {level1Result.yolo11?.predicted || 'Không phát hiện'}
                              </strong>
                            </div>
                            <div>
                              <span className="mini-label">Độ tin cậy:</span>{' '}
                              <strong>{level1Result.yolo11?.confidence}%</strong>
                            </div>
                            <div>
                              <span className="mini-label">Độ trễ / FPS:</span>{' '}
                              <strong>
                                {level1Result.yolo11?.inference_ms} ms ({level1Result.yolo11?.fps} FPS)
                              </strong>
                            </div>
                          </div>
                        ) : (
                          <p className="subtitle" style={{ color: '#fbbf24' }}>
                            {level1Result.yolo11?.note ||
                              'Chưa có models/yolo11_best.pt. Chạy Colab notebook để huấn luyện mô hình YOLOv11 cảm xúc thật.'}
                          </p>
                        )
                      ) : (
                        <p className="subtitle">
                          {modelStatus.yolo11?.ready
                            ? 'Sẵn sàng (models/yolo11_best.pt)'
                            : 'Chưa có models/yolo11_best.pt (độc lập — không chạy giả bằng CNN)'}
                        </p>
                      )}
                    </div>

                    {/* Thống kê tích lũy phiên kiểm thử Cấp độ 1 */}
                    <div className="stat-card">
                      <div className="stat-header">
                        <span className="stat-label">Thống kê cộng dồn phiên Cấp độ 1</span>
                        {level1Score.totalTested > 0 && (
                          <button
                            onClick={() =>
                              setLevel1Score({
                                totalTested: 0,
                                cnnCorrect: 0,
                                yoloTested: 0,
                                yoloCorrect: 0,
                              })
                            }
                            className="btn-secondary"
                            style={{ padding: '0.2rem 0.6rem', fontSize: '0.75rem' }}
                          >
                            Reset
                          </button>
                        )}
                      </div>
                      <div className="level1-model-metrics">
                        <div>
                          <span className="mini-label">Tổng ảnh đã chấm:</span>{' '}
                          <strong>{level1Score.totalTested}</strong>
                        </div>
                        <div>
                          <span className="mini-label">Custom CNN:</span>{' '}
                          <strong style={{ color: '#c4b5fd' }}>
                            {level1Score.cnnCorrect}/{level1Score.totalTested} Đúng (
                            {level1Score.totalTested > 0
                              ? ((level1Score.cnnCorrect / level1Score.totalTested) * 100).toFixed(1)
                              : '0.0'}
                            %)
                          </strong>
                        </div>
                        <div>
                          <span className="mini-label">YOLOv11:</span>{' '}
                          <strong style={{ color: '#fcd34d' }}>
                            {level1Score.yoloTested > 0
                              ? `${level1Score.yoloCorrect}/${level1Score.yoloTested} Đúng (${(
                                  (level1Score.yoloCorrect / level1Score.yoloTested) *
                                  100
                                ).toFixed(1)}%)`
                              : 'Chưa có yolo11_best.pt'}
                          </strong>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* ================================================================ */}
          {/* CẤP ĐỘ 2 (UPLOAD ẢNH) & CẤP ĐỘ 3 (WEBCAM REALTIME + AUTO-LOG)   */}
          {/* ================================================================ */}
          {activeLevel !== 'level1' && (
            <>
              <div className="control-bar">
                <div className="control-left">
                  <h2>
                    {activeLevel === 'level2'
                      ? 'Cấp độ 2 — Upload Ảnh Bất Kỳ & So Sánh 2 Mô Hình'
                      : 'Cấp độ 3 — Webcam Realtime & Auto-Log MongoDB'}
                  </h2>
                  <p className="subtitle">
                    2 nhánh mô hình cảm xúc tách rời độc lập: Custom CNN (FER-2013) &amp; YOLOv11 (AffectNet)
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
                    title="Chọn mô hình AI cảm xúc độc lập"
                  >
                    <option value="cnn">Model 1: Custom CNN (FER-2013)</option>
                    <option value="yolo11">
                      Model 2: YOLOv11 (AffectNet)
                      {!modelStatus.yolo11?.ready ? ' [Chưa có yolo11_best.pt]' : ''}
                    </option>
                  </select>

                  {activeLevel === 'level3' && (
                    <>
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
                    </>
                  )}

                  {activeLevel === 'level2' && (
                    <button
                      onClick={() => fileInputRef.current?.click()}
                      className="btn-primary"
                      title="Tải ảnh bất kỳ từ máy tính lên để nhận diện cảm xúc"
                    >
                      Chọn Ảnh Upload
                    </button>
                  )}

                  <button
                    onClick={handleCaptureAndLog}
                    className="btn-accent"
                    disabled={!isDisplayActive}
                    title="Chụp ảnh khung hình kèm Bounding Box và lưu Log vào MongoDB"
                  >
                    Chụp Ảnh &amp; Log
                  </button>
                </div>
              </div>

              {cameraError && <div className="alert-error">{cameraError}</div>}

              <div className="detector-grid">
                <div className="video-card">
                  <div className="video-wrapper">
                    <video
                      ref={videoRef}
                      width="640"
                      height="480"
                      playsInline
                      muted
                      style={{ display: activeLevel === 'level3' && cameraActive ? 'block' : 'none' }}
                    />
                    <canvas
                      ref={imageCanvasRef}
                      width="640"
                      height="480"
                      style={{
                        display: activeLevel === 'level2' && uploadedImage ? 'block' : 'none',
                      }}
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
                        <h3>
                          {activeLevel === 'level2'
                            ? 'Chưa chọn ảnh tải lên (Cấp độ 2)'
                            : 'Camera đang tắt (Cấp độ 3)'}
                        </h3>
                        <p>
                          {activeLevel === 'level2'
                            ? 'Tải lên bất kỳ ảnh chân dung hoặc ảnh nhóm nào từ máy tính để nhận diện cảm xúc.'
                            : 'Bấm "Start Camera" để mở Webcam realtime và tự động ghi log vào MongoDB.'}
                        </p>
                        <div style={{ display: 'flex', gap: '0.75rem', marginTop: '1rem' }}>
                          {activeLevel === 'level2' ? (
                            <button
                              onClick={() => fileInputRef.current?.click()}
                              className="btn-primary"
                            >
                              Chọn Ảnh Từ Máy
                            </button>
                          ) : (
                            <button onClick={startCamera} className="btn-primary">
                              Bật Webcam
                            </button>
                          )}
                        </div>
                      </div>
                    )}
                  </div>

                  <div className="stream-footer">
                    <span className="status-indicator">
                      <span className={`dot ${isDisplayActive ? 'online' : 'offline'}`}></span>
                      {activeLevel === 'level3' && cameraActive
                        ? `${MODEL_LABELS[selectedModel]} (${fps} FPS | ${inferenceMs} ms)`
                        : activeLevel === 'level2' && uploadedImage
                        ? `Ảnh Upload: ${uploadedImage.name} (${inferenceMs} ms)`
                        : 'Chờ nguồn hình ảnh'}
                    </span>
                    <span className="faces-badge">
                      Số khuôn mặt: <strong>{faceCount}</strong>
                    </span>
                  </div>
                </div>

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
                            ? 'Chưa phát hiện khuôn mặt'
                            : 'Bật Webcam hoặc tải ảnh để bắt đầu'}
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
                      <span className="mini-label">Session Logs (MongoDB)</span>
                      <span className="mini-value">{sessionLogsCount}</span>
                    </div>
                    <div className="mini-stat">
                      <span className="mini-label">Auto-Log Status</span>
                      <span className={`status-tag ${autoLog ? 'tag-active' : 'tag-muted'}`}>
                        {autoLog ? 'Active (mỗi 2s)' : 'Disabled'}
                      </span>
                    </div>
                  </div>
                </div>
              </div>

              {snapshots.length > 0 && (
                <div className="table-card" style={{ marginTop: '1.5rem', padding: '1.25rem' }}>
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      marginBottom: '1rem',
                    }}
                  >
                    <h3 style={{ margin: 0, fontSize: '1.1rem' }}>
                      Ảnh Đã Chụp &amp; Phân Tích ({snapshots.length})
                    </h3>
                    <button
                      onClick={() => setSnapshots([])}
                      className="btn-secondary"
                      style={{ fontSize: '0.8rem', padding: '0.35rem 0.75rem' }}
                    >
                      Xóa danh sách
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
                          <div
                            style={{
                              display: 'flex',
                              justifyContent: 'space-between',
                              fontWeight: 700,
                              marginBottom: '0.25rem',
                            }}
                          >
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
                            Tải Ảnh PNG
                          </button>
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
