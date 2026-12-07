import React from 'react';
import { Link, useLocation } from 'react-router-dom';

export const Navbar = () => {
  const { pathname } = useLocation();
  return (
    <header className="navbar">
      <div className="navbar-container">
        <div className="navbar-brand">
          <span className="brand-title">EmotionAI Vision</span>
        </div>
        <nav className="navbar-links">
          <Link to="/" className={`nav-item ${pathname === '/' ? 'active' : ''}`}>
            Live Detector
          </Link>
          <Link to="/history" className={`nav-item ${pathname === '/history' ? 'active' : ''}`}>
            History &amp; Analytics
          </Link>
        </nav>
        <div className="navbar-meta">Nhóm 10 • CNN vs YOLOv11</div>
      </div>
    </header>
  );
};
