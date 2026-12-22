(() => {
  const $ = (selector) => document.querySelector(selector);
  const elements = {
    dropzone: $('#dropzone'), input: $('#file-input'), dropTitle: $('#drop-title'),
    audioCard: $('#audio-card'), filename: $('#audio-filename'), audio: $('#audio-player'),
    play: $('#play-button'), playhead: $('#playhead'), duration: $('#duration-label'),
    meta: $('#audio-meta'), waveform: $('#waveform'), remove: $('#remove-file'),
    threads: $('#threads'), threadRow: $('#thread-row'), run: $('#run-button'),
    runLabel: $('.run-button-label'), deviceButtons: [...document.querySelectorAll('.device-option')],
    formatButtons: [...document.querySelectorAll('.format-option')],
    viewTabs: [...document.querySelectorAll('.view-tab')],
    status: $('#server-status'), statusCopy: $('#status-copy'),
    description: $('#process-description'), indicator: $('#process-indicator'),
    processTitle: $('#process-title'), engineTag: $('#engine-tag'), runtimeTag: $('#runtime-tag'),
    pill: $('#result-pill'), empty: $('#empty-state'), emptyTitle: $('#empty-title'),
    emptyCopy: $('#empty-copy'), roll: $('#piano-roll'), rollWrap: $('#roll-wrap'),
    noteCount: $('#note-count'), resultDuration: $('#result-duration'),
    resultRate: $('#result-rate'), rollDuration: $('#roll-duration'),
    download: $('#download-button'), noteHint: $('#note-hint'),
    formatBadge: $('#format-badge'), dropLimit: $('#drop-limit'),
    sheetPane: $('#sheet-pane'), sheetEmpty: $('#sheet-empty'), vpSheet: $('#vp-sheet'),
    sheetNote: $('#sheet-note'), copySheet: $('#copy-sheet'), downloadSheet: $('#download-sheet'),
    legendLabel: $('#legend-label'),
  };

  const state = {
    file: null, audioUrl: null, midiUrl: null, vpUrl: null, notes: [], vpSheet: '',
    filename: 'transkun.mid', vpFilename: 'transkun-vp.txt', vpOutOfRange: 0, duration: 0,
    resizeObserver: null, copyTimer: null, resultReady: false, format: 'midi', view: 'roll',
    device: 'cpu', deviceChosen: false, cpuReady: false, gpuReady: false,
    gpuName: '', gpuEngine: 'c-cuda', serverReady: false,
    audioFormats: ['wav', 'wave', 'mp3', 'flac', 'm4a', 'aac', 'ogg', 'oga', 'opus', 'aif', 'aiff', 'aifc', 'wma', 'webm'],
  };
  const ctx = elements.roll.getContext('2d');
  const DOWNLOAD_ICON = '<svg viewBox="0 0 18 18" fill="none" aria-hidden="true"><path d="M9 2.5v8m0 0 3-3m-3 3-3-3M3.5 11v3.5h11V11" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>';

  function formatTime(seconds) {
    const safe = Math.max(0, Math.floor(seconds || 0));
    return `${Math.floor(safe / 60)}:${String(safe % 60).padStart(2, '0')}`;
  }

  function setStatus(text, kind = '') {
    elements.statusCopy.textContent = text;
    elements.status.classList.remove('ready', 'error');
    if (kind) elements.status.classList.add(kind);
  }

  function deviceAvailable(device) {
    return device === 'gpu' ? state.gpuReady : state.cpuReady;
  }

  function updateRunLabel(usable) {
    if (elements.run.classList.contains('loading')) return;
    elements.runLabel.textContent = !state.file
      ? 'Chọn âm thanh để bắt đầu'
      : usable
        ? (state.format === 'vp' ? 'Chuyển âm thanh thành sheet VP' : 'Chuyển âm thanh thành MIDI')
        : 'Thiết bị chưa sẵn sàng';
  }

  function setReady(ready) {
    const usable = ready && deviceAvailable(state.device);
    elements.run.disabled = !usable || !state.file;
    updateRunLabel(usable);
  }

  function updateHint() {
    if (state.resultReady) {
      elements.noteHint.textContent = state.view === 'sheet'
        ? 'SHEET VP · VIRTUAL PIANO'
        : 'NỐT MIDI · PIANO ROLL';
    } else {
      elements.noteHint.textContent = state.format === 'vp'
        ? 'SHEET VP · VIRTUAL PIANO'
        : 'MIDI · STANDARD MIDI FILE';
    }
  }

  function updateDownloadButton() {
    if (!state.resultReady) {
      elements.download.classList.add('hidden');
      return;
    }
    if (state.view === 'sheet') {
      if (!state.vpSheet || !state.vpUrl) {
        elements.download.classList.add('hidden');
        return;
      }
      elements.download.href = state.vpUrl;
      elements.download.download = state.vpFilename;
      elements.download.innerHTML = `${DOWNLOAD_ICON} Tải sheet VP`;
    } else {
      if (!state.midiUrl) {
        elements.download.classList.add('hidden');
        return;
      }
      elements.download.href = state.midiUrl;
      elements.download.download = state.filename || 'transkun.mid';
      elements.download.innerHTML = `${DOWNLOAD_ICON} Tải MIDI`;
    }
    elements.download.classList.remove('hidden');
  }

  function applyView(view) {
    state.view = view === 'sheet' ? 'sheet' : 'roll';
    for (const tab of elements.viewTabs) {
      const active = tab.dataset.view === state.view;
      tab.classList.toggle('active', active);
      tab.setAttribute('aria-selected', String(active));
    }
    elements.sheetPane.classList.toggle('hidden', state.view !== 'sheet');
    elements.empty.classList.toggle('hidden', state.view === 'sheet');
    if (state.view === 'roll') {
      drawRoll();
      if (!state.notes.length) elements.empty.classList.remove('hidden');
    }
    updateDownloadButton();
    updateHint();
  }

  function applyFormatUi() {
    for (const button of elements.formatButtons) {
      const active = button.dataset.format === state.format;
      button.classList.toggle('active', active);
      button.setAttribute('aria-pressed', String(active));
    }
    updateHint();
  }

  function setFormat(format) {
    state.format = format === 'vp' ? 'vp' : 'midi';
    applyFormatUi();
    updateRunLabel(state.serverReady && deviceAvailable(state.device));
    if (state.resultReady) applyView(state.format === 'vp' ? 'sheet' : 'roll');
  }

  function applyDeviceUi() {
    for (const button of elements.deviceButtons) {
      const active = button.dataset.device === state.device;
      button.classList.toggle('active', active);
      button.setAttribute('aria-pressed', String(active));
    }
    const gpu = state.device === 'gpu';
    const native = state.gpuEngine === 'c-cuda';
    elements.threads.disabled = gpu && !native;
    elements.threadRow.classList.toggle('disabled', gpu && !native);
    elements.processTitle.textContent = gpu ? 'GPU inference' : 'CPU inference';
    elements.engineTag.innerHTML = gpu
      ? (native ? '<span></span> TKC · CUDA FP32' : '<span></span> PYTORCH · CUDA')
      : '<span></span> TKC · EXACT FP32';
    elements.runtimeTag.textContent = gpu ? 'GPU · CUDA' : 'CPU · OFFLINE';
    elements.description.textContent = gpu
      ? `Chạy trên ${state.gpuName || 'GPU CUDA'}.`
      : 'Model của bạn chạy trực tiếp trên máy.';
  }

  function setDevice(device, chosen = false) {
    if (!deviceAvailable(device)) return false;
    state.device = device;
    if (chosen) state.deviceChosen = true;
    applyDeviceUi();
    if (state.serverReady) {
      setStatus(state.device === 'gpu'
        ? `GPU sẵn sàng · ${state.gpuName}`
        : 'Engine C sẵn sàng · model đã tải cục bộ', 'ready');
    }
    setReady(state.serverReady);
    return true;
  }

  async function checkServer() {
    try {
      const response = await fetch('/api/status', { cache: 'no-store' });
      const status = await response.json();
      if (Array.isArray(status.audio_formats) && status.audio_formats.length) {
        state.audioFormats = status.audio_formats;
        elements.input.accept = state.audioFormats.map((format) => `.${format}`).join(',');
        const expanded = state.audioFormats.includes('mp3');
        elements.formatBadge.textContent = expanded ? 'WAV · MP3 · FLAC · +' : 'WAV · PCM';
        elements.formatBadge.title = state.audioFormats.join(', ').toUpperCase();
        elements.dropLimit.textContent = expanded
          ? 'WAV, MP3, FLAC, M4A… · tối đa 6 phút · 256 MB'
          : 'WAV PCM/float · tối đa 6 phút · 256 MB';
      }
      const devices = status.devices || [];
      const cpu = devices.find((item) => item.id === 'cpu');
      const gpu = devices.find((item) => item.id === 'gpu');
      state.cpuReady = Boolean(cpu ? cpu.available : status.ready);
      state.gpuReady = Boolean(gpu && gpu.available);
      state.gpuName = state.gpuReady ? gpu.detail : '';
      state.gpuEngine = gpu?.engine || 'pytorch-cuda';
      state.serverReady = Boolean(status.ready);

      for (const button of elements.deviceButtons) {
        const info = devices.find((item) => item.id === button.dataset.device);
        button.disabled = info ? !info.available : true;
        button.title = info && info.detail ? info.detail : '';
      }
      if (!deviceAvailable(state.device)) {
        const fallback = state.gpuReady ? 'gpu' : state.cpuReady ? 'cpu' : null;
        if (fallback) setDevice(fallback);
      }
      if (!state.deviceChosen && status.default_device) {
        setDevice(status.default_device === 'gpu' ? 'gpu' : 'cpu', true);
      } else {
        applyDeviceUi();
      }

      if (status.ready) {
        setStatus(state.device === 'gpu'
          ? `GPU sẵn sàng · ${state.gpuName}`
          : 'Engine C sẵn sàng · model đã tải cục bộ', 'ready');
      } else {
        const detail = gpu && !gpu.available ? gpu.detail : status.error;
        setStatus(status.error || detail || 'Chưa cài model .tkw.', 'error');
      }
      setReady(status.ready);
    } catch {
      setStatus('Không kết nối được với máy chủ playground.', 'error');
      elements.description.textContent = 'Kiểm tra lại máy chủ playground.';
      setReady(false);
    }
  }

  function drawWaveform(audioBuffer) {
    const canvas = elements.waveform;
    const box = canvas.getBoundingClientRect();
    if (!box.width) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(box.width * dpr);
    canvas.height = Math.round(box.height * dpr);
    const context = canvas.getContext('2d');
    context.scale(dpr, dpr);
    const width = box.width, height = box.height;
    const channels = Array.from({ length: audioBuffer.numberOfChannels }, (_, i) => audioBuffer.getChannelData(i));
    const samplesPerPixel = Math.max(1, Math.floor(audioBuffer.length / width));
    context.strokeStyle = '#8a74e2';
    context.globalAlpha = 0.8;
    context.lineWidth = 1.2;
    context.beginPath();
    for (let x = 0; x < width; x++) {
      const from = x * samplesPerPixel;
      const to = Math.min(from + samplesPerPixel, audioBuffer.length);
      let peak = 0;
      for (let sample = from; sample < to; sample += Math.max(1, Math.floor(samplesPerPixel / 36))) {
        for (const channel of channels) peak = Math.max(peak, Math.abs(channel[sample] || 0));
      }
      const amp = Math.max(2, peak * height * 0.41);
      context.moveTo(x + 0.5, height / 2 - amp);
      context.lineTo(x + 0.5, height / 2 + amp);
    }
    context.stroke();
    context.globalAlpha = 1;
  }

  async function drawWaveformFromFile(file) {
    const AudioContext = window.AudioContext || window.webkitAudioContext;
    if (!AudioContext) return;
    let audioContext;
    try {
      audioContext = new AudioContext();
      const buffer = await audioContext.decodeAudioData(await file.arrayBuffer());
      if (state.file === file) drawWaveform(buffer);
    } catch {
      // Browser preview codecs vary; the server can still decode the upload.
    } finally {
      audioContext?.close();
    }
  }

  function clearResult() {
    state.notes = [];
    state.duration = 0;
    state.vpSheet = '';
    state.vpFilename = 'transkun-vp.txt';
    state.vpOutOfRange = 0;
    state.filename = 'transkun.mid';
    state.resultReady = false;
    state.view = 'roll';
    clearTimeout(state.copyTimer);
    if (state.midiUrl) URL.revokeObjectURL(state.midiUrl);
    if (state.vpUrl) URL.revokeObjectURL(state.vpUrl);
    state.midiUrl = null;
    state.vpUrl = null;
    elements.download.classList.add('hidden');
    elements.download.setAttribute('href', '#');
    elements.rollDuration.textContent = '—';
    elements.noteCount.textContent = '—';
    elements.resultDuration.textContent = '—';
    elements.resultRate.textContent = '—';
    for (const tab of elements.viewTabs) {
      tab.disabled = true;
      const active = tab.dataset.view === 'roll';
      tab.classList.toggle('active', active);
      tab.setAttribute('aria-selected', String(active));
    }
    elements.sheetPane.classList.add('hidden');
    elements.vpSheet.textContent = '';
    elements.vpSheet.classList.remove('hidden');
    elements.sheetEmpty.classList.add('hidden');
    elements.sheetNote.classList.add('hidden');
    elements.sheetNote.textContent = '';
    elements.copySheet.disabled = true;
    elements.copySheet.textContent = 'Sao chép';
    elements.downloadSheet.setAttribute('href', '#');
    elements.downloadSheet.removeAttribute('download');
    elements.downloadSheet.classList.add('disabled');
    elements.downloadSheet.setAttribute('aria-disabled', 'true');
    updateHint();
    elements.pill.className = 'result-pill';
    elements.pill.innerHTML = '<span></span> CHỜ AUDIO';
    elements.empty.classList.remove('hidden');
    elements.emptyTitle.textContent = 'Các nốt nhạc sẽ xuất hiện ở đây';
    elements.emptyCopy.textContent = 'Tải lên tệp âm thanh để bắt đầu phiên nhận dạng.';
    drawRoll();
  }

  async function selectFile(file) {
    if (!file) return;
    const extension = file.name.split('.').pop().toLowerCase();
    if (!state.audioFormats.includes(extension)) {
      setStatus(`Hãy chọn tệp âm thanh: ${state.audioFormats.join(', ').toUpperCase()}.`, 'error');
      return;
    }
    if (file.size > 256 * 1024 * 1024) {
      setStatus('Tệp vượt quá giới hạn tải lên 256 MB.', 'error');
      return;
    }
    state.file = file;
    clearResult();
    if (state.audioUrl) URL.revokeObjectURL(state.audioUrl);
    state.audioUrl = URL.createObjectURL(file);
    elements.audio.src = state.audioUrl;
    elements.filename.textContent = file.name;
    elements.dropTitle.textContent = file.name;
    elements.dropzone.classList.add('has-file');
    elements.dropzone.classList.add('hidden');
    elements.audioCard.classList.remove('hidden');
    elements.audio.pause();
    elements.play.disabled = false;
    elements.play.title = '';
    elements.playhead.textContent = '0:00';
    elements.waveform.getContext('2d').clearRect(0, 0, elements.waveform.width, elements.waveform.height);
    elements.play.innerHTML = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="m5 3 8 5-8 5V3Z" fill="currentColor"/></svg>';
    elements.duration.textContent = '—';
    elements.meta.textContent = `${(file.size / 1024 / 1024).toFixed(1)} MB`;
    setReady(false);
    await checkServer();
    drawWaveformFromFile(file);
  }

  function colorForPitch(pitch) {
    const hue = 254 - Math.max(0, Math.min(1, (pitch - 36) / 60)) * 48;
    return `hsl(${hue} 63% 67%)`;
  }

  function drawRoll() {
    const bounds = elements.rollWrap.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    elements.roll.width = Math.round(bounds.width * dpr);
    elements.roll.height = Math.round(bounds.height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const width = bounds.width, height = bounds.height;
    ctx.clearRect(0, 0, width, height);
    if (!state.notes.length || !state.duration) return;

    elements.empty.classList.add('hidden');
    let pitchMin = 127, pitchMax = 0;
    for (const note of state.notes) {
      pitchMin = Math.min(pitchMin, note.pitch);
      pitchMax = Math.max(pitchMax, note.pitch);
    }
    const minPitch = Math.max(0, pitchMin - 2);
    const maxPitch = Math.min(127, pitchMax + 2);
    const range = Math.max(10, maxPitch - minPitch + 1);
    const rowHeight = Math.max(7, Math.min(17, height / range));
    const visibleRange = height / rowHeight;
    const low = Math.max(0, Math.min(minPitch, maxPitch - visibleRange + 1));
    const high = low + visibleRange;
    const plotDuration = state.duration;

    for (let pitch = Math.ceil(low / 12) * 12; pitch <= high; pitch += 12) {
      const y = height - (pitch - low) * rowHeight;
      ctx.strokeStyle = 'rgba(104,100,116,.10)';
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }

    const step = plotDuration <= 10 ? 1 : plotDuration <= 30 ? 5 : 10;
    for (let time = step; time < plotDuration; time += step) {
      const x = time / plotDuration * width;
      ctx.strokeStyle = 'rgba(104,100,116,.10)';
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
      ctx.stroke();
    }

    for (const note of state.notes) {
      const x = (note.start / plotDuration) * width;
      const w = Math.max(2, ((note.end - note.start) / plotDuration) * width);
      const y = height - (note.pitch + 1 - low) * rowHeight + 1;
      if (y < -rowHeight || y > height) continue;
      ctx.beginPath();
      ctx.roundRect(x, y, Math.max(1, Math.min(w, width - x)), Math.max(3, rowHeight - 2), 2);
      ctx.fillStyle = colorForPitch(note.pitch);
      ctx.globalAlpha = 0.73 + (Math.min(127, note.velocity) / 127) * 0.27;
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  async function transcribe() {
    if (!state.file || elements.run.disabled) return;
    clearResult();
    elements.run.disabled = true;
    elements.run.classList.add('loading');
    elements.runLabel.textContent = 'Đang nhận dạng…';
    elements.description.textContent = state.device === 'gpu'
      ? `Đang chạy mô hình trên ${state.gpuName || 'GPU CUDA'}.`
      : 'Đang chạy mô hình chính xác trên CPU.';
    elements.indicator.textContent = 'RUNNING';
    elements.indicator.className = 'process-indicator busy';
    elements.pill.className = 'result-pill';
    elements.pill.innerHTML = '<span></span> ĐANG XỬ LÝ';
    elements.empty.classList.remove('hidden');
    elements.emptyTitle.textContent = 'Đang lắng nghe bản thu…';
    elements.emptyCopy.textContent = 'Các đoạn âm thanh đang được chuyển thành nốt nhạc.';
    const abort = new AbortController();
    const timeout = setTimeout(() => abort.abort(), 1_800_000);
    try {
      const response = await fetch('/api/transcribe', {
        method: 'POST',
        headers: {
          'Content-Type': state.file.type || 'application/octet-stream',
          'X-Filename': encodeURIComponent(state.file.name),
          'X-TKC-Threads': elements.threads.value,
          'X-TKC-Device': state.device,
        },
        body: state.file,
        signal: abort.signal,
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || 'Không thể xử lý tệp âm thanh.');
      const binary = Uint8Array.from(atob(result.midi_base64), (character) => character.charCodeAt(0));
      state.midiUrl = URL.createObjectURL(new Blob([binary], { type: 'audio/midi' }));
      state.filename = result.filename || 'transkun.mid';
      state.vpSheet = typeof result.vp_sheet === 'string' ? result.vp_sheet : '';
      state.vpFilename = result.vp_filename || 'transkun-vp.txt';
      state.vpOutOfRange = Math.max(0, Number(result.vp_out_of_range) || 0);
      if (state.vpUrl) URL.revokeObjectURL(state.vpUrl);
      state.vpUrl = null;
      if (state.vpSheet) {
        state.vpUrl = URL.createObjectURL(new Blob([state.vpSheet], { type: 'text/plain;charset=utf-8' }));
        elements.vpSheet.textContent = state.vpSheet;
        elements.vpSheet.classList.remove('hidden');
        elements.sheetEmpty.classList.add('hidden');
        elements.sheetNote.textContent = state.vpOutOfRange
          ? `${state.vpOutOfRange.toLocaleString('vi-VN')} nốt ngoài vùng C2–C7 đã được dịch quãng tám để vừa bàn phím VP.`
          : '';
        elements.sheetNote.classList.toggle('hidden', !state.vpOutOfRange);
        elements.downloadSheet.href = state.vpUrl;
        elements.downloadSheet.download = state.vpFilename;
        elements.downloadSheet.classList.remove('disabled');
        elements.downloadSheet.setAttribute('aria-disabled', 'false');
        elements.copySheet.disabled = false;
      } else {
        elements.vpSheet.textContent = '';
        elements.vpSheet.classList.add('hidden');
        elements.sheetEmpty.classList.remove('hidden');
        elements.sheetNote.classList.add('hidden');
        elements.sheetNote.textContent = '';
        elements.downloadSheet.setAttribute('href', '#');
        elements.downloadSheet.removeAttribute('download');
        elements.downloadSheet.classList.add('disabled');
        elements.downloadSheet.setAttribute('aria-disabled', 'true');
        elements.copySheet.disabled = true;
      }
      elements.copySheet.textContent = 'Sao chép';
      state.notes = result.notes || [];
      state.duration = result.duration || 0;
      state.resultReady = true;
      for (const tab of elements.viewTabs) tab.disabled = false;
      elements.noteCount.textContent = state.notes.length.toLocaleString('vi-VN');
      elements.resultDuration.textContent = formatTime(state.duration);
      elements.resultRate.textContent = `${(result.sample_rate / 1000).toFixed(1)} kHz`;
      elements.rollDuration.textContent = formatTime(state.duration);
      elements.pill.className = 'result-pill complete';
      elements.pill.innerHTML = '<span></span> HOÀN TẤT';
      elements.empty.classList.remove('hidden');
      elements.emptyTitle.textContent = state.notes.length ? 'Đang vẽ piano roll…' : 'Bản thu đã được nhận dạng';
      elements.emptyCopy.textContent = state.notes.length ? `${state.notes.length.toLocaleString('vi-VN')} nốt · MIDI và sheet VP sẵn sàng để tải.` : 'Không tìm thấy nốt nhạc trong bản thu.';
      drawRoll();
      applyView(state.format === 'vp' ? 'sheet' : 'roll');
      if (result.engine_log) elements.description.textContent = result.engine_log.replace(/\s+/g, ' ');
      else elements.description.textContent = `${state.notes.length.toLocaleString('vi-VN')} nốt nhạc đã sẵn sàng.`;
      elements.indicator.textContent = 'DONE';
      elements.indicator.className = 'process-indicator';
    } catch (error) {
      const message = error.name === 'AbortError' ? 'Xử lý mất quá nhiều thời gian. Hãy thử bản thu ngắn hơn.' : error.message;
      elements.pill.className = 'result-pill failed';
      elements.pill.innerHTML = '<span></span> ĐÃ DỪNG';
      elements.emptyTitle.textContent = 'Chưa thể nhận dạng bản thu';
      elements.emptyCopy.textContent = message;
      elements.description.textContent = message;
      elements.indicator.textContent = 'ERROR';
      elements.indicator.className = 'process-indicator error';
      setStatus(message, 'error');
    } finally {
      clearTimeout(timeout);
      elements.run.classList.remove('loading');
      setReady(state.serverReady);
      if (elements.status.classList.contains('error')) checkServer();
    }
  }

  async function copySheet() {
    if (!state.vpSheet) return;
    let copied = false;
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(state.vpSheet);
        copied = true;
      }
    } catch {
      copied = false;
    }
    if (!copied) {
      const area = document.createElement('textarea');
      area.value = state.vpSheet;
      area.setAttribute('readonly', '');
      area.className = 'clipboard-proxy';
      document.body.appendChild(area);
      area.select();
      try {
        copied = document.execCommand('copy');
      } catch {
        copied = false;
      }
      area.remove();
    }
    elements.copySheet.textContent = copied ? 'Đã chép ✓' : 'Không chép được';
    clearTimeout(state.copyTimer);
    state.copyTimer = setTimeout(() => {
      elements.copySheet.textContent = 'Sao chép';
    }, 1600);
  }

  elements.input.addEventListener('change', (event) => selectFile(event.target.files[0]));
  elements.dropzone.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); elements.input.click(); }
  });
  for (const eventName of ['dragenter', 'dragover']) {
    elements.dropzone.addEventListener(eventName, (event) => { event.preventDefault(); elements.dropzone.classList.add('dragover'); });
  }
  for (const eventName of ['dragleave', 'drop']) {
    elements.dropzone.addEventListener(eventName, (event) => { event.preventDefault(); elements.dropzone.classList.remove('dragover'); });
  }
  elements.dropzone.addEventListener('drop', (event) => selectFile(event.dataTransfer.files[0]));
  elements.remove.addEventListener('click', () => {
    elements.audio.pause();
    state.file = null;
    elements.input.value = '';
    elements.audio.removeAttribute('src');
    elements.audioCard.classList.add('hidden');
    elements.dropzone.classList.remove('hidden');
    elements.dropTitle.textContent = 'Thả tệp âm thanh vào đây';
    if (state.audioUrl) URL.revokeObjectURL(state.audioUrl);
    state.audioUrl = null;
    clearResult();
    setReady(state.serverReady);
  });
  for (const button of elements.deviceButtons) {
    button.addEventListener('click', () => {
      if (button.disabled) return;
      setDevice(button.dataset.device, true);
      if (state.file) setReady(state.serverReady);
    });
  }
  function previewUnavailable() {
    if (!state.file) return;
    elements.play.disabled = true;
    elements.play.title = 'Trình duyệt không phát được định dạng này; vẫn có thể nhận dạng thành MIDI hoặc sheet VP.';
    elements.meta.textContent = `${(state.file.size / 1024 / 1024).toFixed(1)} MB · không có bản nghe thử`;
  }
  elements.play.addEventListener('click', () => {
    if (elements.audio.paused) elements.audio.play().catch(previewUnavailable);
    else elements.audio.pause();
  });
  elements.audio.addEventListener('error', previewUnavailable);
  elements.audio.addEventListener('loadedmetadata', () => {
    state.duration = state.notes.length ? state.duration : elements.audio.duration;
    elements.duration.textContent = formatTime(elements.audio.duration);
    elements.audio.controls = false;
    elements.meta.textContent = `${(state.file.size / 1024 / 1024).toFixed(1)} MB`;
    drawRoll();
  });
  elements.audio.addEventListener('timeupdate', () => {
    elements.playhead.textContent = formatTime(elements.audio.currentTime);
  });
  elements.audio.addEventListener('play', () => {
    elements.play.setAttribute('aria-label', 'Tạm dừng âm thanh');
    elements.play.innerHTML = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M5 3h2v10H5zm4 0h2v10H9z" fill="currentColor"/></svg>';
  });
  elements.audio.addEventListener('pause', () => {
    elements.play.setAttribute('aria-label', 'Phát âm thanh');
    elements.play.innerHTML = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="m5 3 8 5-8 5V3Z" fill="currentColor"/></svg>';
  });
  for (const button of elements.formatButtons) {
    button.addEventListener('click', () => {
      if (button.disabled) return;
      setFormat(button.dataset.format);
    });
  }
  for (const tab of elements.viewTabs) {
    tab.addEventListener('click', () => {
      if (tab.disabled) return;
      applyView(tab.dataset.view);
    });
  }
  elements.copySheet.addEventListener('click', copySheet);
  elements.downloadSheet.addEventListener('click', (event) => {
    if (elements.downloadSheet.classList.contains('disabled')) event.preventDefault();
  });
  elements.run.addEventListener('click', transcribe);

  const initialThreads = Math.min(8, Math.max(1, Number(navigator.hardwareConcurrency) || 4));
  const preferredThread = [...elements.threads.options].reverse().find((option) => Number(option.value) <= initialThreads);
  if (preferredThread) elements.threads.value = preferredThread.value;
  if ('ResizeObserver' in window) {
    state.resizeObserver = new ResizeObserver(() => { drawRoll(); if (state.file) drawWaveformFromFile(state.file); });
    state.resizeObserver.observe(elements.rollWrap);
    state.resizeObserver.observe(elements.waveform);
  } else window.addEventListener('resize', drawRoll);
  applyDeviceUi();
  applyFormatUi();
  updateHint();
  checkServer();
})();
