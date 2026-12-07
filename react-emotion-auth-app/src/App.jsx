import React from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { EmotionDetector } from './pages/EmotionDetector';
import { HistoryAnalytics } from './pages/HistoryAnalytics';
import './App.css';

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<EmotionDetector />} />
        <Route path="/history" element={<HistoryAnalytics />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}
