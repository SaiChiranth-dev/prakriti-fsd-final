const fs = require('fs');
const http = require('http');
const https = require('https');
const path = require('path');
const { spawn, spawnSync } = require('child_process');

const ROOT_DIR = __dirname;
const RAG_DIR = path.join(ROOT_DIR, 'rag-pipline');
const BACKEND_DIR = path.join(ROOT_DIR, 'backend');
const BACKEND_ENV_PATH = path.join(BACKEND_DIR, '.env');

function readEnvFile(envPath) {
  const vars = {};
  if (!fs.existsSync(envPath)) {
    return vars;
  }
  const lines = fs.readFileSync(envPath, 'utf8').split(/\r?\n/);
  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) {
      continue;
    }
    const eqIdx = line.indexOf('=');
    if (eqIdx === -1) {
      continue;
    }
    const key = line.slice(0, eqIdx).trim();
    let val = line.slice(eqIdx + 1).trim();
    if (
      (val.startsWith('"') && val.endsWith('"')) ||
      (val.startsWith("'") && val.endsWith("'"))
    ) {
      val = val.slice(1, -1);
    }
    vars[key] = val;
  }
  return vars;
}

function getPythonCandidates() {
  const candidates = [];
  const isWin = process.platform === 'win32';

  if (process.env.PYTHON_BIN) {
    candidates.push({ cmd: process.env.PYTHON_BIN, prefixArgs: [] });
  }

  const venvRelPaths = isWin
    ? [
        path.join(RAG_DIR, '.venv', 'Scripts', 'python.exe'),
        path.join(RAG_DIR, 'venv', 'Scripts', 'python.exe'),
        path.join(ROOT_DIR, '.venv', 'Scripts', 'python.exe'),
        path.join(ROOT_DIR, 'venv', 'Scripts', 'python.exe'),
      ]
    : [
        path.join(RAG_DIR, '.venv', 'bin', 'python'),
        path.join(RAG_DIR, 'venv', 'bin', 'python'),
        path.join(ROOT_DIR, '.venv', 'bin', 'python'),
        path.join(ROOT_DIR, 'venv', 'bin', 'python'),
      ];

  for (const p of venvRelPaths) {
    if (fs.existsSync(p)) {
      candidates.push({ cmd: p, prefixArgs: [] });
    }
  }

  if (isWin) {
    if (process.env.LOCALAPPDATA) {
      const directBin = path.join(process.env.LOCALAPPDATA, 'Python', 'bin', 'python.exe');
      if (fs.existsSync(directBin)) {
        candidates.push({ cmd: directBin, prefixArgs: [] });
      }
      const programsPy = path.join(process.env.LOCALAPPDATA, 'Programs', 'Python');
      if (fs.existsSync(programsPy)) {
        for (const entry of fs.readdirSync(programsPy)) {
          const exe = path.join(programsPy, entry, 'python.exe');
          if (fs.existsSync(exe)) {
            candidates.push({ cmd: exe, prefixArgs: [] });
          }
        }
      }
    }
    candidates.push({ cmd: 'py', prefixArgs: ['-3'] });
    candidates.push({ cmd: 'python', prefixArgs: [] });
    candidates.push({ cmd: 'python3', prefixArgs: [] });
  } else {
    candidates.push({ cmd: 'python3', prefixArgs: [] });
    candidates.push({ cmd: 'python', prefixArgs: [] });
  }

  return candidates;
}

function resolvePythonRuntime() {
  const candidates = getPythonCandidates();
  let fallbackValidPython = null;

  for (const candidate of candidates) {
    const depCheck = spawnSync(
      candidate.cmd,
      [...candidate.prefixArgs, '-c', 'import uvicorn, starlette, chromadb; print("ok")'],
      { encoding: 'utf8', windowsHide: true, timeout: 10000 }
    );
    if (depCheck.status === 0 && (depCheck.stdout || '').trim() === 'ok') {
      return candidate;
    }

    if (!fallbackValidPython) {
      const verCheck = spawnSync(
        candidate.cmd,
        [...candidate.prefixArgs, '--version'],
        { encoding: 'utf8', windowsHide: true, timeout: 5000 }
      );
      if (verCheck.status === 0) {
        fallbackValidPython = candidate;
      }
    }
  }

  if (fallbackValidPython) {
    throw new Error(
      `Python was found (${fallbackValidPython.cmd}), but required packages are missing. Run: "${fallbackValidPython.cmd}" -m pip install -r rag-pipline/requirements.txt`
    );
  }
  throw new Error(
    'Could not find a working Python interpreter. Set PYTHON_BIN or install Python 3 with rag-pipline/requirements.txt.'
  );
}

function prefixStream(stream, label, target) {
  let buffer = '';
  stream.on('data', (chunk) => {
    buffer += chunk.toString();
    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop() || '';
    for (const line of lines) {
      if (line.length > 0) {
        target.write(`[${label}] ${line}\n`);
      }
    }
  });
  stream.on('end', () => {
    if (buffer.length > 0) {
      target.write(`[${label}] ${buffer}\n`);
    }
  });
}

function checkHttpReady(urlStr) {
  return new Promise((resolve) => {
    let parsed;
    try {
      parsed = new URL(urlStr);
    } catch {
      resolve(false);
      return;
    }
    const client = parsed.protocol === 'https:' ? https : http;
    const req = client.get(parsed, { timeout: 1500 }, (res) => {
      res.resume();
      resolve(res.statusCode >= 200 && res.statusCode < 600);
    });
    req.on('error', () => resolve(false));
    req.on('timeout', () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function waitForRagServer(healthUrl, isAliveFn, timeoutMs = 30000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (!isAliveFn()) {
      return false;
    }
    if (await checkHttpReady(healthUrl)) {
      return true;
    }
    await new Promise((r) => setTimeout(r, 500));
  }
  return false;
}

function terminateChild(child) {
  if (!child || child.exitCode !== null || child.killed) {
    return;
  }
  if (process.platform === 'win32') {
    spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], {
      stdio: 'ignore',
      windowsHide: true,
    });
  } else {
    child.kill('SIGTERM');
  }
}

async function main() {
  if (!fs.existsSync(path.join(RAG_DIR, 'main.py'))) {
    throw new Error(`Missing rag-pipline/main.py in ${RAG_DIR}`);
  }
  if (!fs.existsSync(path.join(BACKEND_DIR, 'server.js'))) {
    throw new Error(`Missing backend/server.js in ${BACKEND_DIR}`);
  }

  const envVars = readEnvFile(BACKEND_ENV_PATH);
  const ragUrl = (process.env.RAG_API_URL || envVars.RAG_API_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');
  const backendPort = process.env.PORT || envVars.PORT || '5000';
  const python = resolvePythonRuntime();

  console.log('[LAUNCHER] Starting PRAKRITI services...');
  console.log(`[LAUNCHER] Python runtime: ${[python.cmd, ...python.prefixArgs].join(' ')}`);

  let shuttingDown = false;
  let ragAlive = true;
  let backendProcess = null;

  const ragProcess = spawn(python.cmd, [...python.prefixArgs, '-u', 'main.py'], {
    cwd: RAG_DIR,
    env: { ...process.env, PYTHONUNBUFFERED: '1' },
    stdio: ['ignore', 'pipe', 'pipe'],
    windowsHide: true,
  });

  prefixStream(ragProcess.stdout, 'RAG', process.stdout);
  prefixStream(ragProcess.stderr, 'RAG', process.stderr);

  const shutdown = (exitCode = 0) => {
    if (shuttingDown) {
      return;
    }
    shuttingDown = true;
    console.log('\n[LAUNCHER] Shutting down PRAKRITI services...');
    terminateChild(backendProcess);
    terminateChild(ragProcess);
    process.exit(exitCode);
  };

  process.on('SIGINT', () => shutdown(0));
  process.on('SIGTERM', () => shutdown(0));

  ragProcess.on('exit', (code, signal) => {
    ragAlive = false;
    if (!shuttingDown) {
      console.error(`[LAUNCHER] RAG server exited unexpectedly (code=${code}, signal=${signal}).`);
      shutdown(code || 1);
    }
  });

  console.log(`[LAUNCHER] Waiting for RAG pipeline (${ragUrl}/health)...`);
  const ragReady = await waitForRagServer(`${ragUrl}/health`, () => ragAlive, 30000);
  if (shuttingDown) {
    return;
  }
  if (ragReady) {
    console.log('[LAUNCHER] RAG pipeline is ready.');
  } else {
    console.warn('[LAUNCHER] RAG pipeline is still initializing; starting backend server...');
  }

  backendProcess = spawn(process.execPath, ['server.js'], {
    cwd: BACKEND_DIR,
    env: { ...process.env },
    stdio: ['ignore', 'pipe', 'pipe'],
    windowsHide: true,
  });

  prefixStream(backendProcess.stdout, 'BACKEND', process.stdout);
  prefixStream(backendProcess.stderr, 'BACKEND', process.stderr);

  backendProcess.on('exit', (code, signal) => {
    if (!shuttingDown) {
      console.error(`[LAUNCHER] Backend server exited unexpectedly (code=${code}, signal=${signal}).`);
      shutdown(code || 1);
    }
  });

  console.log(`[LAUNCHER] PRAKRITI website entrypoint: http://localhost:${backendPort}`);
}

main().catch((err) => {
  console.error(`[LAUNCHER] Startup failed: ${err.message}`);
  process.exit(1);
});
