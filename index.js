/** Local GigaAM-v4 provider for DSH voice input. */
import { spawn } from 'node:child_process'
import { createHash, randomUUID } from 'node:crypto'
import { createReadStream, existsSync, readFileSync } from 'node:fs'
import { mkdir, open, rename, rm, stat, writeFile } from 'node:fs/promises'
import { delimiter, dirname, isAbsolute, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const PLUGIN_ROOT = dirname(fileURLToPath(import.meta.url))
const WORKER_SCRIPT = join(PLUGIN_ROOT, 'runtime', 'gigaam_worker.py')
const PROTOCOL_PREFIX = '@@GIGAAM@@ '

// The checkpoint is pinned to the rnnt revision of ai-sage/GigaAM-v4.
const MODEL_ID = 'ai-sage/GigaAM-v4'
const MODEL_REVISION = '9fe3ebf50c9e0cce5eed60d546938632238b6a96'
const DEFAULT_MODEL_ORIGIN = 'https://huggingface.co'
const MODEL_FILES = Object.freeze([
  { name: 'config.json', bytes: 2826, sha256: '05bc09964ee47e29c1e926ef01d70978e3d686d102f1ca0324067bead88682ca' },
  { name: 'modeling_gigaam.py', bytes: 177771, sha256: 'dc0b2b56e98c55dddcce2ec6400ea8df3958883a700c153a869577bcf4f52db8' },
  { name: 'raw_tokenizer.model', bytes: 15374, sha256: 'dcbe2598d1b374065091832970593a06065d498a43fbb1787de73e180d0556bc' },
  { name: 'e2e_tokenizer.model', bytes: 14686, sha256: 'f547bcb38e071694ef1ddb25d9d40c86b4ab88cd0b16ab9fd52f27dd52c48e39' },
  { name: 'vad_config.json', bytes: 767, sha256: 'a2668614c2e0f8385115b6676c10c4cc02eb105bec4b4982582c56838c4b1141' },
  { name: 'model.safetensors', bytes: 486276070, sha256: '2c38690c38edbd9dfc2190f1a2dacdcfbea2a692078457fc145a6034c031840a' },
  { name: 'vad.safetensors', bytes: 5378188, sha256: 'fd8dfeba717992416d7f76689977c4ae9e9cc99737c1853ed625355b9f2bf692' },
])
const MODEL_BYTES = MODEL_FILES.reduce((total, file) => total + file.bytes, 0)
const RUNTIME_SPEC = 'gigaam-v4-transformers-4.57.1-torch-2.16.0-runtime-v2'
const REQUIREMENTS = Object.freeze([
  'torch==2.16.0', 'torchaudio==2.11.1', 'transformers==4.57.1', 'sentencepiece==0.2.3',
  'omegaconf==2.3.1', 'soundfile==0.14.0', 'numpy==2.5.5', 'tqdm==4.70.2', 'safetensors==0.8.0',
])

const LOCAL_STEP_ORDER = ['check', 'model', 'load']

function deferred() {
  let resolve
  let reject
  const promise = new Promise((yes, no) => { resolve = yes; reject = no })
  return { promise, resolve, reject }
}

function makeSteps(status = {}) {
  return LOCAL_STEP_ORDER.map(kind => ({
    kind,
    status: status[kind] ?? 'pending',
  }))
}

function positiveInteger(value, fallback, name) {
  const result = value ?? fallback
  if (!Number.isSafeInteger(result) || result < 1) throw new Error(`${name} must be a positive integer`)
  return result
}

function normalizeConfig(raw) {
  const input = raw && typeof raw === 'object' ? raw : {}
  if (typeof input.dataRoot !== 'string' || input.dataRoot.length === 0) throw new Error('GigaAM-v4 requires dataRoot')
  if (!isAbsolute(input.dataRoot)) throw new Error(`GigaAM-v4 dataRoot must be absolute: ${input.dataRoot}`)
  for (const key of ['venvDirectory', 'modelDirectory', 'pythonPath', 'ffmpegPath']) {
    if (input[key] !== undefined && (typeof input[key] !== 'string' || input[key].length === 0)) {
      throw new Error(`GigaAM-v4 ${key} must be a non-empty string when set`)
    }
  }
  for (const key of ['venvDirectory', 'modelDirectory']) {
    if (input[key] !== undefined && !isAbsolute(input[key])) throw new Error(`GigaAM-v4 ${key} must be absolute: ${input[key]}`)
  }
  const origin = (input.modelOrigin ?? DEFAULT_MODEL_ORIGIN).replace(/\/+$/, '')
  const parsedOrigin = new URL(origin)
  if (!['http:', 'https:'].includes(parsedOrigin.protocol)) throw new Error('GigaAM-v4 modelOrigin must use http or https')
  return {
    providerId: input.providerId ?? 'gigaam-local',
    dataRoot: input.dataRoot,
    venvDirectory: input.venvDirectory ?? join(input.dataRoot, 'venv'),
    modelDirectory: input.modelDirectory ?? join(input.dataRoot, 'model'),
    modelOrigin: origin,
    manualModelDirectory: input.modelDirectory,
    pythonPath: input.pythonPath ?? process.env.DSH_GIGAAM_PYTHON,
    ffmpegPath: input.ffmpegPath,
    threads: positiveInteger(input.threads, Math.min(8, Math.max(2, Math.floor((globalThis.navigator?.hardwareConcurrency ?? 4) / 2))), 'threads'),
    idleTimeoutMs: input.idleTimeoutMs === 0 ? 0 : positiveInteger(input.idleTimeoutMs, 300_000, 'idleTimeoutMs'),
    prepareTimeoutMs: positiveInteger(input.prepareTimeoutMs, 3_600_000, 'prepareTimeoutMs'),
    inferenceTimeoutMs: positiveInteger(input.inferenceTimeoutMs, 180_000, 'inferenceTimeoutMs'),
    maxPending: positiveInteger(input.maxPending, 4, 'maxPending'),
    graceMs: positiveInteger(input.graceMs, 1_000, 'graceMs'),
    maxLogBytes: positiveInteger(input.maxLogBytes, 65_536, 'maxLogBytes'),
    selectOnInstall: input.selectOnInstall !== false,
  }
}

async function fileMatches(path, expected) {
  try {
    const info = await stat(path)
    if (info.size !== expected.bytes) return false
    const hash = createHash('sha256')
    for await (const chunk of createReadStream(path)) hash.update(chunk)
    return hash.digest('hex') === expected.sha256
  } catch {
    return false
  }
}

async function writeAll(handle, buffer) {
  let offset = 0
  while (offset < buffer.length) {
    const { bytesWritten } = await handle.write(buffer, offset, buffer.length - offset)
    if (bytesWritten <= 0) throw new Error('Could not write the downloaded model file')
    offset += bytesWritten
  }
}

function downloadError(resource, source, reason, message, details = {}) {
  const error = new Error(message)
  error.download = { resource, source, reason, ...details }
  return error
}

function classifyDownloadError(error, resource, source) {
  if (error && error.download) return error
  if (error instanceof DOMException && error.name === 'AbortError') return error
  if (error instanceof DOMException && error.name === 'TimeoutError') return error
  if (error?.code === 'ENOSPC' || error?.code === 'EACCES' || error?.code === 'EROFS' || error?.code === 'EDQUOT') {
    return downloadError(resource, source, 'storage', `Could not save ${resource}: ${error.message}`, { code: error.code })
  }
  if (error?.code === 'ENOTFOUND' || error?.code === 'EAI_AGAIN') {
    return downloadError(resource, source, 'dns', `Could not resolve the model download host: ${error.code}`, { code: error.code })
  }
  if (['ETIMEDOUT', 'ESOCKETTIMEDOUT', 'UND_ERR_CONNECT_TIMEOUT', 'UND_ERR_HEADERS_TIMEOUT', 'UND_ERR_BODY_TIMEOUT'].includes(error?.code)) {
    return downloadError(resource, source, 'timeout', `The download of ${resource} timed out`, { code: error.code })
  }
  if (String(error?.code ?? '').includes('CERT') || String(error?.code ?? '').includes('TLS')) {
    return downloadError(resource, source, 'certificate', `The TLS connection to the model download host failed: ${error.code}`, { code: error.code })
  }
  return downloadError(resource, source, 'network', `Could not download ${resource}: ${error?.message ?? String(error)}`, error?.code ? { code: error.code } : {})
}

function collapseLog(text) {
  const lines = text.trim().split(/\r?\n/).filter(Boolean)
  return lines.slice(-8).join('\n')
}

function isAbort(error) {
  return error instanceof DOMException && error.name === 'AbortError'
}

class LogTail {
  constructor(limit) {
    this.limit = limit
    this.value = ''
  }

  push(chunk) {
    this.value += chunk.toString()
    if (this.value.length > this.limit) this.value = this.value.slice(-this.limit)
  }

  text() {
    return this.value
  }
}

class GigaamWorker {
  constructor(ctx, config) {
    this.ctx = ctx
    this.config = config
    this.listeners = new Set()
    this.logs = new LogTail(config.maxLogBytes)
    this.pending = new Map()
    this.nextRequestId = 1
    this.activeTranscriptions = 0
    this.worker = null
    this.workerLoaded = false
    this.workerStart = null
    this.workerDeferred = null
    this.idleTimer = null
    this.task = null
    this.prepController = null
    this.disposed = false
    this.python = process.platform === 'win32'
      ? join(config.venvDirectory, 'Scripts', 'python.exe')
      : join(config.venvDirectory, 'bin', 'python')
    this.marker = join(config.dataRoot, 'runtime.json')
    this.tmpDirectory = join(config.dataRoot, 'tmp')
    this.env = this._makeEnvironment()
    const prepared = this._preparedSync()
    this.state = prepared
      ? { phase: 'standby', steps: makeSteps({ check: 'complete', model: 'complete' }) }
      : { phase: 'unprepared', steps: makeSteps() }
  }

  _makeEnvironment() {
    const env = { ...process.env }
    const directories = new Set()
    if (this.config.ffmpegPath) directories.add(dirname(this.config.ffmpegPath))
    for (const directory of (env.PATH ?? '').split(delimiter)) if (directory) directories.add(directory)
    for (const directory of ['/opt/homebrew/bin', '/usr/local/bin', '/opt/local/bin', '/usr/bin', '/bin']) directories.add(directory)
    env.PATH = [...directories].join(delimiter)
    env.PYTHONUNBUFFERED = '1'
    env.PYTHONNOUSERSITE = '1'
    env.TOKENIZERS_PARALLELISM = 'false'
    env.HF_HUB_DISABLE_PROGRESS_BARS = '1'
    env.HF_HUB_DISABLE_TELEMETRY = '1'
    env.HF_HUB_DISABLE_IMPLICIT_TOKEN = '1'
    env.HF_HOME = join(this.config.dataRoot, 'huggingface')
    env.HF_MODULES_CACHE = join(this.config.dataRoot, 'modules')
    return env
  }

  _findSystemPython() {
    if (this.config.pythonPath) return this.config.pythonPath
    for (const candidate of ['/opt/homebrew/bin/python3', '/usr/local/bin/python3', '/usr/bin/python3']) {
      if (existsSync(candidate)) return candidate
    }
    return 'python3'
  }

  _findFfmpeg() {
    if (this.config.ffmpegPath) {
      if (!existsSync(this.config.ffmpegPath)) throw new Error(`ffmpeg is missing at ${this.config.ffmpegPath}`)
      return this.config.ffmpegPath
    }
    const executable = process.platform === 'win32' ? 'ffmpeg.exe' : 'ffmpeg'
    for (const directory of (this.env.PATH ?? '').split(delimiter)) {
      const candidate = join(directory, executable)
      if (existsSync(candidate)) return candidate
    }
    throw new Error('ffmpeg is required to decode GigaAM-v4 audio but was not found in PATH')
  }

  _runtimeReadySync() {
    if (!existsSync(this.python) || !existsSync(this.marker)) return false
    try {
      const marker = JSON.parse(readFileSync(this.marker, 'utf8'))
      return marker.spec === RUNTIME_SPEC
    } catch {
      return false
    }
  }

  _modelReadySync() {
    return MODEL_FILES.every(file => existsSync(join(this.config.modelDirectory, file.name)))
  }

  _preparedSync() {
    return this._runtimeReadySync() && this._modelReadySync()
  }

  inspect() {
    if (this.disposed || this.workerLoaded || this.task) return
    const prepared = this._preparedSync()
    this._replaceState(prepared
      ? { phase: 'standby', steps: makeSteps({ check: 'complete', model: 'complete' }) }
      : { phase: 'unprepared', steps: makeSteps() })
  }

  snapshot() {
    return JSON.parse(JSON.stringify(this.state))
  }

  subscribe(listener) {
    this.listeners.add(listener)
    return () => this.listeners.delete(listener)
  }

  _notify() {
    for (const listener of [...this.listeners]) {
      try { listener() } catch { /* a disconnected UI must not break preparation */ }
    }
  }

  _replaceState(next) {
    this.state = next
    this._notify()
  }

  _setState(patch) {
    this.state = { ...this.state, ...patch }
    this._notify()
  }

  _setStep(kind, status, extra = {}) {
    const startedAt = status === 'running' ? Date.now() : undefined
    const steps = (this.state.steps ?? makeSteps()).map(step => step.kind === kind
      ? { ...step, status, ...(startedAt === undefined ? {} : { startedAt }) }
      : step)
    this._setState({ ...extra, steps })
  }

  _standby() {
    if (this.disposed) return
    if (!this._preparedSync()) {
      this._replaceState({ phase: 'unprepared', steps: makeSteps() })
      return
    }
    this._replaceState({ phase: 'standby', steps: makeSteps({ check: 'complete', model: 'complete' }) })
  }

  _ready() {
    if (this.disposed) return
    this._replaceState({ phase: 'ready', steps: makeSteps({ check: 'complete', model: 'complete', load: 'complete' }) })
  }

  _diagnostic(error) {
    const tail = collapseLog(this.logs.text())
    return tail ? `${error.message}\n${tail}` : error.message
  }

  prepare() {
    if (this.disposed || this.task) return
    const controller = new AbortController()
    const timeout = AbortSignal.timeout(this.config.prepareTimeoutMs)
    const signal = AbortSignal.any([controller.signal, timeout])
    const onAbort = () => {
      if (this.workerDeferred) this._stopWorker('GigaAM-v4 preparation cancelled')
    }
    signal.addEventListener('abort', onAbort, { once: true })
    this.prepController = controller
    this._replaceState({ phase: 'checking', step: 'check', startedAt: Date.now(), steps: makeSteps({ check: 'running' }) })
    this.task = this._prepare(signal, controller.signal).catch(error => {
      if (this.disposed) return
      if (controller.signal.aborted) {
        this._markCurrentStep('cancelled')
        this._setState({ phase: 'cancelled', step: undefined })
        return
      }
      if (this.workerDeferred) this._stopWorker('GigaAM-v4 preparation failed')
      const timedOut = timeout.aborted || signal.reason?.name === 'TimeoutError'
      this._markCurrentStep('failed')
      this._setState({
        phase: 'failed',
        message: timedOut ? 'GigaAM-v4 preparation timed out' : this._diagnostic(error),
        ...(error?.download ? { download: error.download } : {}),
      })
    }).finally(() => {
      signal.removeEventListener('abort', onAbort)
      this.prepController = null
      this.task = null
    })
  }

  async cancel() {
    if (!this.task) return
    const task = this.task
    this.prepController?.abort()
    if (this.workerDeferred) this._stopWorker('GigaAM-v4 preparation cancelled')
    await task
  }

  _markCurrentStep(status) {
    const current = this.state.steps?.find(step => step.status === 'running')
    if (current) this._setStep(current.kind, status)
  }

  async _prepare(signal) {
    signal.throwIfAborted()
    await mkdir(this.config.dataRoot, { recursive: true })
    await mkdir(this.config.modelDirectory, { recursive: true })
    this._findFfmpeg()
    const systemPython = this._findSystemPython()
    const hadVenv = existsSync(this.python)
    if (!hadVenv) {
      await this._run(systemPython, ['-m', 'venv', '--clear', this.config.venvDirectory], signal, 'Python environment creation')
    }
    await this._run(this.python, ['-c', 'import sys; assert sys.version_info >= (3, 10), sys.version'], signal, 'Python version check')
    signal.throwIfAborted()
    this._setStep('check', 'complete')
    this._setStep('model', 'running', { phase: 'loading', step: 'model', startedAt: Date.now() })

    await this._ensureRuntime(signal)
    signal.throwIfAborted()
    if (this.config.manualModelDirectory) {
      this._verifyManualModel()
    } else {
      await this._ensureModel(signal)
    }
    signal.throwIfAborted()
    this._setStep('model', 'complete')
    this._setStep('load', 'running', { phase: 'loading', step: 'load', startedAt: Date.now() })
    await this._ensureWorker()
    signal.throwIfAborted()
    this._setStep('load', 'complete')
    this._ready()
    this._armIdle()
  }

  _verifyManualModel() {
    const missing = MODEL_FILES.filter(file => !existsSync(join(this.config.modelDirectory, file.name))).map(file => file.name)
    if (missing.length > 0) throw new Error(`The custom GigaAM-v4 model directory is missing: ${missing.join(', ')}`)
  }

  async _ensureRuntime(signal) {
    if (this._runtimeReadySync()) return
    this._setState({ phase: 'loading', step: 'model', resource: 'Python-зависимости GigaAM-v4' })
    await this._run(this.python, [
      '-m', 'pip', 'install', '--disable-pip-version-check', '--no-input', '--progress-bar', 'off', ...REQUIREMENTS,
    ], signal, 'Python dependency installation')
    signal.throwIfAborted()
    await this._run(this.python, [
      '-c', 'import torch, torchaudio, transformers, soundfile, sentencepiece, omegaconf, numpy, tqdm, safetensors',
    ], signal, 'Python dependency check')
    signal.throwIfAborted()
    await writeFile(this.marker, JSON.stringify({
      spec: RUNTIME_SPEC,
      requirements: REQUIREMENTS,
      installedAt: new Date().toISOString(),
    }, null, 2))
  }

  _setDownloadProgress(resource, completedBytes, totalBytes) {
    this._setState({ phase: 'downloading', step: 'model', resource, completedBytes, totalBytes })
  }

  async _ensureModel(signal) {
    let completed = 0
    let lastReport = 0
    const report = (resource, bytes, force = false) => {
      const now = Date.now()
      if (!force && now - lastReport < 100) return
      lastReport = now
      this._setDownloadProgress(resource, Math.min(MODEL_BYTES, completed + bytes), MODEL_BYTES)
    }
    this._setDownloadProgress('GigaAM-v4', 0, MODEL_BYTES)
    for (const file of MODEL_FILES) {
      signal.throwIfAborted()
      const target = join(this.config.modelDirectory, file.name)
      const resource = `GigaAM-v4 · ${file.name}`
      if (await fileMatches(target, file)) {
        completed += file.bytes
        report(resource, 0, true)
        continue
      }
      await rm(target, { force: true })
      this._setDownloadProgress(resource, completed, MODEL_BYTES)
      await this._download(file, target, signal, bytes => report(resource, bytes))
      completed += file.bytes
      report(resource, 0, true)
    }
  }

  async _download(file, target, signal, onProgress) {
    const resource = file.name
    const source = this.config.modelOrigin
    const url = `${source}/${MODEL_ID}/resolve/${MODEL_REVISION}/${encodeURIComponent(file.name)}`
    const part = `${target}.part`
    let response
    try {
      response = await fetch(url, {
        signal,
        redirect: 'follow',
        headers: { accept: 'application/octet-stream', 'user-agent': 'dsh-gigaam-v4-local/1.0' },
      })
    } catch (error) {
      throw classifyDownloadError(error, resource, source)
    }
    if (!response.ok || response.body === null) {
      const status = response.status
      await response.body?.cancel().catch(() => {})
      throw downloadError(resource, source, 'http', `Could not download ${resource}: HTTP ${status}`, {
        status,
        code: `http-${status}`,
      })
    }
    let handle
    try {
      await rm(part, { force: true })
      handle = await open(part, 'w')
      const hash = createHash('sha256')
      let bytes = 0
      for await (const chunk of response.body) {
        signal.throwIfAborted()
        const buffer = Buffer.from(chunk.buffer, chunk.byteOffset, chunk.byteLength)
        await writeAll(handle, buffer)
        hash.update(buffer)
        bytes += buffer.length
        onProgress(bytes)
      }
      await handle.close()
      handle = undefined
      if (bytes !== file.bytes || hash.digest('hex') !== file.sha256) {
        throw downloadError(resource, source, 'integrity', `${resource} failed its size or SHA-256 check`, { code: 'integrity' })
      }
      await rename(part, target)
    } catch (error) {
      await handle?.close().catch(() => {})
      await rm(part, { force: true }).catch(() => {})
      if (isAbort(error) || error?.name === 'AbortError' || error?.name === 'TimeoutError') throw error
      throw classifyDownloadError(error, resource, source)
    }
  }

  _run(command, args, signal, label) {
    return new Promise((resolve, reject) => {
      if (signal.aborted) {
        reject(signal.reason ?? new Error(`${label} cancelled`))
        return
      }
      const child = spawn(command, args, { cwd: PLUGIN_ROOT, env: this.env, stdio: ['ignore', 'pipe', 'pipe'] })
      let settled = false
      let termination
      const finish = (error, value) => {
        if (settled) return
        settled = true
        clearTimeout(termination)
        signal.removeEventListener('abort', onAbort)
        if (error) reject(error)
        else resolve(value)
      }
      const onAbort = () => {
        try { child.kill('SIGTERM') } catch { /* already gone */ }
        termination = setTimeout(() => {
          try { child.kill('SIGKILL') } catch { /* already gone */ }
        }, this.config.graceMs)
        termination.unref?.()
      }
      signal.addEventListener('abort', onAbort, { once: true })
      child.stdout.on('data', chunk => this.logs.push(chunk))
      child.stderr.on('data', chunk => this.logs.push(chunk))
      child.on('error', error => finish(new Error(`${label} could not start: ${error.message}`)))
      child.on('close', (code, childSignal) => {
        clearTimeout(termination)
        if (signal.aborted) {
          finish(signal.reason ?? new Error(`${label} cancelled`))
        } else if (code === 0) {
          finish(null, undefined)
        } else {
          const detail = collapseLog(this.logs.text())
          finish(new Error(`${label} failed (${code ?? childSignal})${detail ? `\n${detail}` : ''}`))
        }
      })
    })
  }

  async _ensureWorker() {
    if (this.workerLoaded) return
    if (this.workerStart) return this.workerStart
    if (this.disposed) throw new Error('GigaAM-v4 provider is disposed')
    if (!this._preparedSync()) throw new Error('GigaAM-v4 is not prepared. Open Plugins, select GigaAM-v4, then prepare the local model.')
    const child = spawn(this.python, [
      '-u', WORKER_SCRIPT,
      '--model-dir', this.config.modelDirectory,
      '--threads', String(this.config.threads),
    ], {
      cwd: PLUGIN_ROOT,
      env: { ...this.env, TRANSFORMERS_OFFLINE: '1', HF_HUB_OFFLINE: '1' },
      stdio: ['pipe', 'pipe', 'pipe'],
    })
    const start = deferred()
    this.worker = child
    this.workerLoaded = false
    this.workerDeferred = start
    this.workerStart = start.promise
    child.stdin.on('error', error => this.logs.push(`worker stdin: ${error.message}\n`))
    child.stderr.on('data', chunk => this.logs.push(chunk))
    let buffer = ''
    child.stdout.on('data', chunk => {
      buffer += chunk.toString()
      let newline
      while ((newline = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, newline)
        buffer = buffer.slice(newline + 1)
        if (!line.startsWith(PROTOCOL_PREFIX)) {
          this.logs.push(`${line}\n`)
          continue
        }
        let message
        try {
          message = JSON.parse(line.slice(PROTOCOL_PREFIX.length))
        } catch {
          this.logs.push(`${line}\n`)
          continue
        }
        this._handleWorkerMessage(child, message)
      }
    })
    child.on('error', error => this._workerGone(child, new Error(`GigaAM-v4 worker could not start: ${error.message}`)))
    child.on('exit', (code, signal) => {
      const detail = collapseLog(this.logs.text())
      const suffix = detail ? `\n${detail}` : ''
      this._workerGone(child, new Error(`GigaAM-v4 worker stopped (${code ?? signal ?? 'unknown'})${suffix}`))
    })
    return start.promise
  }

  _handleWorkerMessage(child, message) {
    if (this.worker !== child) return
    if (message.type === 'booting') return
    if (message.type === 'loaded') {
      this.workerLoaded = true
      const start = this.workerDeferred
      this.workerDeferred = null
      this.workerStart = null
      start?.resolve()
      return
    }
    if (message.type === 'error') {
      const error = new Error(`${message.stage ?? 'worker'} failed: ${message.error ?? 'unknown error'}\n${collapseLog(this.logs.text())}`)
      this._stopWorker(error.message)
      return
    }
    if (message.id !== undefined && message.id !== null) {
      const key = String(message.id)
      if (message.ok) {
        this._settlePending(key, true, {
          text: typeof message.text === 'string' ? message.text : '',
          audioSeconds: Number(message.audioSeconds),
          inferenceSeconds: Number(message.inferenceSeconds),
        })
      } else {
        const error = new Error(`GigaAM-v4 inference failed: ${message.error ?? 'unknown error'}`)
        this._settlePending(key, false, error)
        this._stopWorker('GigaAM-v4 inference failed')
        this._standby()
      }
    }
  }

  _workerDeferredReject(error) {
    const start = this.workerDeferred
    this.workerDeferred = null
    this.workerStart = null
    start?.reject(error)
  }

  _workerGone(child, error) {
    if (this.worker !== child) return
    this.worker = null
    this.workerLoaded = false
    this._clearIdle()
    this._workerDeferredReject(error)
    this._rejectPending(error)
    if (!this.disposed) {
      if (this.state.phase === 'ready' || this.state.phase === 'waking') {
        this._replaceState({
          phase: 'failed',
          step: 'load',
          message: this._diagnostic(error),
          steps: makeSteps({ check: 'complete', model: 'complete', load: 'failed' }),
        })
      }
    }
  }

  _stopWorker(reason) {
    const child = this.worker
    if (!child) return
    this.worker = null
    this.workerLoaded = false
    this._clearIdle()
    const error = new Error(reason)
    const start = this.workerDeferred
    this.workerDeferred = null
    this.workerStart = null
    start?.reject(error)
    this._rejectPending(error)
    try { child.kill('SIGTERM') } catch { /* already gone */ }
    const termination = setTimeout(() => {
      try { child.kill('SIGKILL') } catch { /* already gone */ }
    }, this.config.graceMs)
    termination.unref?.()
    child.once('exit', () => clearTimeout(termination))
  }

  _clearIdle() {
    if (this.idleTimer) clearTimeout(this.idleTimer)
    this.idleTimer = null
  }

  _armIdle() {
    this._clearIdle()
    if (this.disposed || this.config.idleTimeoutMs === 0 || !this.workerLoaded || this.activeTranscriptions > 0) return
    this.idleTimer = setTimeout(() => {
      this.idleTimer = null
      if (this.activeTranscriptions > 0 || !this.workerLoaded) return
      this._stopWorker('GigaAM-v4 idle timeout')
      if (this.state.phase === 'ready') this._standby()
    }, this.config.idleTimeoutMs)
    this.idleTimer.unref?.()
  }

  _settlePending(key, ok, value) {
    const pending = this.pending.get(key)
    if (!pending) return
    this.pending.delete(key)
    pending.cleanup()
    if (ok) pending.resolve(value)
    else pending.reject(value instanceof Error ? value : new Error(String(value)))
  }

  _rejectPending(error) {
    for (const key of [...this.pending.keys()]) this._settlePending(key, false, error)
  }

  async transcribe(input, signal) {
    signal.throwIfAborted()
    if (this.disposed) throw new Error('GigaAM-v4 provider is disposed')
    if (this.activeTranscriptions >= this.config.maxPending) throw new Error('GigaAM-v4 is already transcribing the maximum number of recordings')
    if (!['ready', 'standby', 'waking'].includes(this.state.phase) || this.task) {
      throw new Error('GigaAM-v4 is not prepared. Open Plugins, select GigaAM-v4, then prepare the local model.')
    }
    this.activeTranscriptions += 1
    let recordingPath
    try {
      if (!this.workerLoaded) {
        this._replaceState({ phase: 'waking', step: 'load', steps: makeSteps({ check: 'complete', model: 'complete', load: 'running' }) })
        try {
          await this._ensureWorker()
        } catch (error) {
          if (!this.disposed) {
            this._replaceState({
              phase: 'failed',
              step: 'load',
              message: this._diagnostic(error),
              steps: makeSteps({ check: 'complete', model: 'complete', load: 'failed' }),
            })
          }
          throw error
        }
        this._ready()
      }
      signal.throwIfAborted()
      await mkdir(this.tmpDirectory, { recursive: true })
      recordingPath = join(this.tmpDirectory, `${randomUUID()}.wav`)
      await writeFile(recordingPath, input.audio)
      const requestId = `${process.pid}-${this.nextRequestId++}`
      const result = await new Promise((resolve, reject) => {
        let timer
        const onAbort = () => {
          this._stopWorker('GigaAM-v4 transcription cancelled')
          this._standby()
          this._settlePending(requestId, false, new Error('GigaAM-v4 transcription cancelled'))
        }
        const cleanup = () => {
          clearTimeout(timer)
          signal.removeEventListener('abort', onAbort)
        }
        timer = setTimeout(() => {
          this._stopWorker('GigaAM-v4 inference timed out')
          this._standby()
          this._settlePending(requestId, false, new Error('GigaAM-v4 inference timed out'))
        }, this.config.inferenceTimeoutMs)
        timer.unref?.()
        signal.addEventListener('abort', onAbort, { once: true })
        this.pending.set(requestId, { resolve, reject, cleanup })
        const child = this.worker
        if (!child || !this.workerLoaded) {
          cleanup()
          this.pending.delete(requestId)
          reject(new Error('GigaAM-v4 worker is unavailable'))
          return
        }
        child.stdin.write(`${JSON.stringify({ type: 'transcribe', id: requestId, path: recordingPath, language: input.language })}\n`, error => {
          if (!error) return
          this._stopWorker('GigaAM-v4 request failed')
          this._standby()
          this._settlePending(requestId, false, error)
        })
      })
      if (!Number.isFinite(result.audioSeconds) || !Number.isFinite(result.inferenceSeconds)) {
        throw new Error('GigaAM-v4 returned an incomplete transcript')
      }
      return result
    } finally {
      if (recordingPath) await rm(recordingPath, { force: true }).catch(() => {})
      this.activeTranscriptions -= 1
      if (this.activeTranscriptions === 0) this._armIdle()
    }
  }

  async dispose() {
    if (this.disposed) return
    this.disposed = true
    this.prepController?.abort()
    const task = this.task
    this._stopWorker('GigaAM-v4 provider disposed')
    if (task) await task.catch(() => {})
    this.listeners.clear()
  }
}

export const name = 'gigaam-v4-local'
export const inject = ['speechToText', 'settings']

export function apply(ctx, rawConfig) {
  const config = normalizeConfig(rawConfig)
  const worker = new GigaamWorker(ctx, config)
  const info = {
    id: config.providerId,
    name: 'GigaAM-v4',
    location: 'host-local',
    languages: ['auto', 'ru', 'en'],
    ...(config.manualModelDirectory ? {} : { downloadSources: [config.modelOrigin] }),
  }
  ctx.effect(() => {
    const unregister = ctx.speechToText.register({
      info,
      preparation: worker,
      transcribe: (input, signal) => worker.transcribe(input, signal),
    })
    worker.inspect()
    return async () => {
      const removing = unregister()
      await worker.dispose()
      await removing
    }
  })
  if (config.selectOnInstall) {
    ctx.effect(() => {
      let disposed = false
      let running = false
      const marker = join(config.dataRoot, '.selected')
      const errorMarker = join(config.dataRoot, '.selection-error')
      const select = async () => {
        if (disposed || running || existsSync(marker)) return
        running = true
        try {
          const current = ctx.speechToText.snapshot().selection
          if (current.providerId !== config.providerId || current.language !== 'ru') {
            await ctx.speechToText.configure({ providerId: config.providerId, language: 'ru' })
          }
          if (disposed) return
          await mkdir(config.dataRoot, { recursive: true })
          await writeFile(marker, JSON.stringify({
            providerId: config.providerId,
            language: 'ru',
            selectedAt: new Date().toISOString(),
          }))
          await rm(errorMarker, { force: true }).catch(() => {})
        } catch (error) {
          // A plugin applied by a manager operation runs inside its HMR
          // transaction. Selection is retried when that operation completes.
          if (/HMR transactions cannot be nested/.test(error?.message ?? '')) return
          console.error('GigaAM-v4 could not save its initial voice-input selection', error)
          try {
            await mkdir(config.dataRoot, { recursive: true })
            await writeFile(errorMarker, `${error?.stack ?? String(error)}\n`)
          } catch { /* the console entry above is the fallback diagnostic */ }
        } finally {
          running = false
        }
      }
      const request = () => { void select() }
      const offChange = ctx.on('plugin-manager/changed', request)
      const offReload = ctx.on('app-boot/config-reload', request)
      request()
      return () => {
        disposed = true
        offChange()
        offReload()
      }
    })
  }
}
