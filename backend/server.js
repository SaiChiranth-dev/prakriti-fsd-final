const path = require('path');
const express = require('express');
const cors = require('cors');
const mongoose = require('mongoose');
require('dotenv').config({ path: path.join(__dirname, '.env') });

const connectDB = require('./config/db');
const authRoutes = require('./routes/auth');
const chatRoutes = require('./routes/chat');

const app = express();
const PORT = process.env.PORT || 5000;
const FRONTEND_DIR = path.join(__dirname, '..', 'Frontend');

const ALLOWED_ORIGINS = (
  process.env.CORS_ORIGINS || `http://localhost:${PORT},http://127.0.0.1:${PORT}`
)
  .split(',')
  .map((s) => s.trim())
  .filter(Boolean);

app.set('trust proxy', 1);

// Basic HTTP security headers
app.use((req, res, next) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'no-referrer');
  res.setHeader('X-Frame-Options', 'SAMEORIGIN');

  if (
    process.env.NODE_ENV === 'production' &&
    process.env.ENFORCE_HTTPS === 'true' &&
    req.protocol !== 'https'
  ) {
    return res.status(403).json({ message: 'HTTPS is required in production.' });
  }
  return next();
});

app.use(
  cors((req, callback) => {
    const origin = req.header('Origin');
    const requestOrigin = req.get('host') ? `${req.protocol}://${req.get('host')}` : null;
    // Allow same-origin / non-browser requests, or explicitly allowed origins
    if (!origin || origin === requestOrigin || ALLOWED_ORIGINS.includes(origin)) {
      return callback(null, {
        origin: true,
        methods: ['GET', 'POST', 'DELETE', 'OPTIONS'],
        allowedHeaders: ['Content-Type', 'Authorization', 'X-Gemini-Api-Key'],
      });
    }
    return callback(new Error('Origin not allowed by CORS'));
  })
);

app.use(express.json({ limit: '100kb' }));

// Reject API calls cleanly if MongoDB is disconnected
app.use('/api', (req, res, next) => {
  if (req.path === '/health') {
    return next();
  }
  if (mongoose.connection.readyState !== 1) {
    return res.status(503).json({
      message: 'Database is not connected. Ensure MongoDB is running and MONGODB_URI is valid.',
    });
  }
  return next();
});

app.get('/api/health', (req, res) => {
  res.json({
    status: 'ok',
    dbConnected: mongoose.connection.readyState === 1,
  });
});

app.use('/api/auth', authRoutes);
app.use('/api/chats', chatRoutes);

// Serve Frontend static pages
app.use(express.static(FRONTEND_DIR));
app.get('/', (req, res) => {
  res.sendFile(path.join(FRONTEND_DIR, 'index.html'));
});

function startServer() {
  app.listen(PORT, () => {
    console.log(`PRAKRITI backend running at http://localhost:${PORT}`);
  });

  connectDB().catch((err) => {
    console.error('MongoDB connection failed:', err.message);
    console.error('Start MongoDB or update MONGODB_URI in backend/.env');
  });
}

startServer();
