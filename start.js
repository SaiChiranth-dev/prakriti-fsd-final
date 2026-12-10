const fs = require('fs');
const http = require('http');
const https = require('https');
const path = require('path');
const { spawn, spawnSync } = require('child_process');

const ROOT_DIR = __dirname;
const RAG_DIR = path.join(ROOT_DIR, 'rag-pipline');
const BACKEND_DIR = path.join(ROOT_DIR, 'backend');
const BACKEND_ENV_PATH = path.join(BACKEND_DIR, '.env');
const RAG_REQUIREMENTS_PATH = path.join(RAG_DIR, 'requirements.txt');
const RAG_VENV_DIR = path.join(RAG_DIR, '.venv');
const SETUP_ONLY = process.argv.includes('--setup-only');

const REQUIRED_NODE_PACKAGES = [
  'bcryptjs',
  'cors',
  'dotenv',
  'express',
  'jsonwebtoken',
  'mongoose',
];

const PYTHON_IMPORT_CHECK =
  'import uvicorn, starlette, chromadb, google.genai, pypdf, docx, langchain_text_splitters, multipart; print("ok")';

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

function ensureBackendDependencies() {
  const missing = REQUIRED_NODE_PACKAGES.filter((pkg) => {
    try {
      require.resolve(pkg, { paths: [BACKEND_DIR] });
      return false;
    } catch {
      return true;
    }
  });

  if (missing.length === 0) {
    return;
  }

  console.log(
    `[LAUNCHER] Installing backend Node dependencies (${missing.join(', ')})...`
  );
  const isWin = process.platform === 'win32';
  const result = isWin
    ? spawnSync('cmd.exe', ['/d', '/s', '/c', 'npm install --no-audit --no-fund'], {
        cwd: BACKEND_DIR,
        stdio: 'inherit',
        windowsHide: true,
      })
    : spawnSync('npm', ['install', '--no-audit', '--no-fund'], {
        cwd: BACKEND_DIR,
        stdio: 'inherit',
      });

  if (result.status !== 0) {
    throw new Error(
      `Failed to install backend dependencies in ${BACKEND_DIR} (exit code ${result.status}).`
    );
  }
  console.log('[LAUNCHER] Backend Node dependencies installed.');
}

function getVenvPythonPath(venvDir) {
  return process.platform === 'win32'
    ? path.join(venvDir, 'Scripts', 'python.exe')
    : path.join(venvDir, 'bin', 'python');
}

function getPythonCandidates() {
  const candidates = [];
  const seen = new Set();
  const isWin = process.platform === 'win32';

  const add = (cmd, prefixArgs = []) => {
    if (!cmd) return;
    const key = `${cmd}::${prefixArgs.join(' ')}`;
    if (!seen.has(key)) {
      seen.add(key);
      candidates.push({ cmd, prefixArgs });
    }
  };

  if (process.env.PYTHON_BIN) {
    add(process.env.PYTHON_BIN);
  }

  if (process.env.VIRTUAL_ENV) {
    const activeVenvExe = getVenvPythonPath(process.env.VIRTUAL_ENV);
    if (fs.existsSync(activeVenvExe)) {
      add(activeVenvExe);
    }
  }

  const venvDirs = [
    path.join(RAG_DIR, '.venv'),
    path.join(RAG_DIR, 'venv'),
    path.join(ROOT_DIR, '.venv'),
    path.join(ROOT_DIR, 'venv'),
  ];
  for (const dir of venvDirs) {
    const exe = getVenvPythonPath(dir);
    if (fs.existsSync(exe)) {
      add(exe);
    }
  }

  if (isWin) {
    if (process.env.LOCALAPPDATA) {
      const directBin = path.join(process.env.LOCALAPPDATA, 'Python', 'bin', 'python.exe');
      if (fs.existsSync(directBin)) {
        add(directBin);
      }
      const programsPy = path.join(process.env.LOCALAPPDATA, 'Programs', 'Python');
      if (fs.existsSync(programsPy)) {
        const entries = fs.readdirSync(programsPy).sort().reverse();
        for (const entry of entries) {
          const exe = path.join(programsPy, entry, 'python.exe');
          if (fs.existsSync(exe)) {
            add(exe);
          }
        }
      }
    }
    add('py', ['-3']);
    add('python');
    add('python3');
  } else {
    add('python3');
    add('python');
  }

  return candidates;
}

function testPythonPackages(candidate) {
  const res = spawnSync(
    candidate.cmd,
    [...candidate.prefixArgs, '-c', PYTHON_IMPORT_CHECK],
    { encoding: 'utf8', windowsHide: true, timeout: 60000 }
  );
  return res.status === 0 && (res.stdout || '').trim() === 'ok';
}

function testPythonExecutable(candidate) {
  const res = spawnSync(
    candidate.cmd,
    [...candidate.prefixArgs, '-c', 'import sys; print(sys.executable)'],
    { encoding: 'utf8', windowsHide: true, timeout: 5000 }
  );
  if (res.status === 0) {
    return (res.stdout || '').trim();
  }
  return null;
}

function installPythonDependencies(basePython) {
  if (!fs.existsSync(RAG_REQUIREMENTS_PATH)) {
    throw new Error(`Missing ${RAG_REQUIREMENTS_PATH}`);
  }

  console.log('[LAUNCHER] Installing RAG Python dependencies...');
  const venvPython = getVenvPythonPath(RAG_VENV_DIR);

  if (!fs.existsSync(venvPython)) {
    console.log(`[LAUNCHER] Creating virtual environment at ${RAG_VENV_DIR}...`);
    const venvRes = spawnSync(
      basePython.cmd,
      [...basePython.prefixArgs, '-m', 'venv', RAG_VENV_DIR],
      { stdio: 'inherit', windowsHide: true }
    );
    if (venvRes.status === 0 && fs.existsSync(venvPython)) {
      const pipRes = spawnSync(
        venvPython,
        ['-m', 'pip', 'install', '--no-cache-dir', '-r', RAG_REQUIREMENTS_PATH],
        { cwd: RAG_DIR, stdio: 'inherit', windowsHide: true }
      );
      if (pipRes.status === 0) {
        const venvCandidate = { cmd: venvPython, prefixArgs: [] };
        if (testPythonPackages(venvCandidate)) {
          return venvCandidate;
        }
      }
    }
  } else {
    const pipRes = spawnSync(
      venvPython,
      ['-m', 'pip', 'install', '--no-cache-dir', '-r', RAG_REQUIREMENTS_PATH],
      { cwd: RAG_DIR, stdio: 'inherit', windowsHide: true }
    );
    if (pipRes.status === 0) {
      const venvCandidate = { cmd: venvPython, prefixArgs: [] };
      if (testPythonPackages(venvCandidate)) {
        return venvCandidate;
      }
    }
  }

  // Fallback: install directly into the discovered Python environment
  const directPip = spawnSync(
    basePython.cmd,
    [...basePython.prefixArgs, '-m', 'pip', 'install', '--no-cache-dir', '-r', RAG_REQUIREMENTS_PATH],
    { cwd: RAG_DIR, stdio: 'inherit', windowsHide: true }
  );
  if (directPip.status === 0 && testPythonPackages(basePython)) {
    return basePython;
  }

  throw new Error(
    `Failed to install Python dependencies from ${RAG_REQUIREMENTS_PATH}.`
  );
}

function resolvePythonRuntime() {
  const candidates = getPythonCandidates();
  let fallbackValidPython = null;

  for (const candidate of candidates) {
    if (testPythonPackages(candidate)) {
      return candidate;
    }
    if (!fallbackValidPython && testPythonExecutable(candidate)) {
      fallbackValidPython = candidate;
    }
  }

  if (fallbackValidPython) {
    return installPythonDependencies(fallbackValidPython);
  }

  throw new Error(
    'Could not find a working Python 3 interpreter. Install Python 3.10+ (or set PYTHON_BIN) and retry.'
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

  ensureBackendDependencies();
  const python = resolvePythonRuntime();

  if (SETUP_ONLY) {
    console.log('[LAUNCHER] Setup complete. All Node and Python dependencies are ready.');
    return;
  }

  const envVars = readEnvFile(BACKEND_ENV_PATH);
  if (!fs.existsSync(BACKEND_ENV_PATH) && !process.env.MONGODB_URI) {
    console.log(
      '[LAUNCHER] Note: backend/.env not found; using environment variables / local defaults.'
    );
  }

  const ragUrl = (process.env.RAG_API_URL || envVars.RAG_API_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');
  const backendPort = process.env.PORT || envVars.PORT || '5000';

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
