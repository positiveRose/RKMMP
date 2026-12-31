"""Shared editing and authenticated file delivery for Audio and Local."""
from base64 import b64encode
import copy
import math
import streamlit as st
from src.models import Dialogue
from src.observability import observe
from src.workspaces import FORMATS


def edited_dialogue(data, edited):
    if len(edited) != len(data["segments"]):
        raise ValueError("Invalid segment count")
    updated = copy.deepcopy(data)
    for original, row in zip(updated['segments'], edited):
        speaker_changed = original['speaker'] != row['speaker']
        if speaker_changed or original['text'] != row['text']:
            # Old acoustic word attribution is no longer authoritative after edits.
            if speaker_changed or row['speaker'] is None:
                original['uncertain'] = row['speaker'] is None
            original.update(speaker=row['speaker'], text=row['text'], words=[])
    updated['metadata']['manual_edits'] = True
    return Dialogue.from_dict(updated)


_PLAYER_JS = """
export default function({ parentElement, data, setStateValue }) {
  // A Streamlit rerun can update the intervals without changing the audio.
  // Keep the media element and its playback state until the source changes.
  let panel = parentElement.querySelector('.player');
  if (!panel) {
    panel = document.createElement('div');
    panel.className = 'player';
    panel.innerHTML = `
      <div class="media"></div>
      <canvas class="wave" hidden width="512" height="48" role="slider" tabindex="0"
              aria-label="Позиция на звуковой волне" aria-valuemin="0"></canvas>
      <div class="controls">
        <button type="button" class="prev" title="Предыдущая реплика" aria-label="Предыдущая реплика">‹</button>
        <button type="button" class="back" title="Назад на 5 секунд · Alt+←">−5 с</button>
        <button type="button" class="forward" title="Вперёд на 5 секунд · Alt+→">+5 с</button>
        <button type="button" class="next" title="Следующая реплика" aria-label="Следующая реплика">›</button>
        <button type="button" class="play" title="Воспроизвести текущую реплику">Слушать реплику</button>
        <select class="speed" aria-label="Скорость воспроизведения">
          <option value="0.75">0,75×</option><option value="1" selected>1×</option>
          <option value="1.25">1,25×</option><option value="1.5">1,5×</option><option value="2">2×</option>
        </select>
        <select class="source" aria-label="Запись">
          <option value="recording">Оригинал</option><option value="cleaned">Очищенная</option>
        </select>
        <button type="button" class="mark" title="Запомнить позицию для разделения реплики">Взять позицию</button>
      </div>
      <div class="status">
        <output class="time"></output><span class="cue"></span><span class="marked"></span>
        <label><input type="checkbox" class="follow"> Следить за всеми репликами</label>
      </div>
      <div class="reading" hidden tabindex="0" aria-label="Текст записи">
      </div>
    `;
    parentElement.append(panel);
  }
  const control = name => panel.querySelector('.' + name);
  const source = control('source');
  const speed = control('speed');
  source.hidden = !data.cleaned;
  if (!data.cleaned) source.value = 'recording';
  const revision = String(data.revision);
  const changed = panel.dataset.revision !== revision || panel.dataset.ref !== data.ref;
  panel.dataset.ref = data.ref;
  panel.dataset.revision = revision;
  if (changed) control('marked').textContent = '';

  let media = control('media').firstElementChild;
  const intervals = data.intervals;
  const time = seconds => {
    const ms = Math.round(seconds * 1000);
    const digits = n => String(n).padStart(2, '0');
    return digits(Math.floor(ms / 3600000)) + ':' + digits(Math.floor(ms / 60000) % 60)
      + ':' + digits(Math.floor(ms / 1000) % 60) + '.' + String(ms % 1000).padStart(3, '0');
  };

  const reading = control('reading');
  const follow = control('follow');
  follow.disabled = !intervals.length;
  let highlighted = Number(reading.dataset.highlighted ?? -1);
  const preferred = () => Number(media.dataset.selected ?? -1);
  // Only address the visible time buttons in this editor. No transcript text is
  // used in selectors, and playback never sends time updates back to Python.
  const host = parentElement.getRootNode().host || parentElement;
  const editor = host.closest('main');
  const playerFrame = host.closest('.st-key-recording_player')?.parentElement;
  let highlightedButton = null;
  let lastActive = -1;
  function showEditor(active) {
    if (!editor) return;
    // Streamlit can render a hidden duplicate for the tooltip.
    const buttons = active < 0 ? [] : editor.querySelectorAll('.st-key-seek_' + active + ' button');
    const button = Array.from(buttons).find(item => item.getClientRects().length) || null;
    const revealed = button && !highlightedButton;
    if (button !== highlightedButton) {
      highlightedButton?.removeAttribute('aria-current');
      highlightedButton = button;
      button?.setAttribute('aria-current', 'true');
    }
    if (button && (revealed || active !== lastActive) && follow.checked && !editor.querySelector('textarea')) {
      const bounds = button.getBoundingClientRect();
      const playerBottom = (playerFrame || panel).getBoundingClientRect().bottom;
      if (bounds.top < playerBottom || bounds.bottom > editor.getBoundingClientRect().bottom) {
        button.scrollIntoView({block: 'center', inline: 'nearest'});
      }
    }
    lastActive = active;
  }
  function showReading(active) {
    reading.hidden = !follow.checked || !intervals.length;
    if (reading.hidden) return;
    const anchor = active >= 0 ? active : Math.max(0, intervals.findLastIndex(([start]) => start <= media.currentTime));
    if (anchor === highlighted && reading.children.length && reading.dataset.revision === revision) {
      for (const line of reading.children) {
        const [start, end] = intervals[Number(line.dataset.index)];
        if (start <= media.currentTime && media.currentTime < end) line.setAttribute('aria-current', 'true');
        else line.removeAttribute('aria-current');
      }
      return;
    }
    highlighted = anchor;
    reading.dataset.highlighted = String(anchor);
    reading.dataset.revision = revision;
    const start = Math.max(0, Math.min(anchor - 2, intervals.length - 5));
    const lines = intervals.slice(start, start + 5).map((range, offset) => {
      const index = start + offset;
      const line = document.createElement('button');
      line.type = 'button';
      line.dataset.index = String(index);
      line.textContent = time(range[0]) + ' · ' + data.lines[index];
      line.onclick = () => seek(range[0], null, index);
      if (range[0] <= media.currentTime && media.currentTime < range[1]) line.setAttribute('aria-current', 'true');
      return line;
    });
    reading.replaceChildren(...lines);
    const current = reading.querySelector('[data-index="' + anchor + '"]');
    if (current) reading.scrollTop = current.offsetTop - reading.clientHeight / 2 + current.clientHeight / 2;
  }
  follow.onchange = () => { highlighted = -2; lastActive = -1; update(); };

  const wave = control('wave');
  const graph = document.createElement('canvas');
  graph.width = wave.width;
  graph.height = wave.height;
  let drawn = null;
  function drawWave() {
    const peaks = data.waves[source.value];
    wave.hidden = !peaks || !Number.isFinite(media.duration) || !!media.error;
    if (wave.hidden) return;
    const context = wave.getContext('2d');
    if (drawn !== peaks) {
      const background = graph.getContext('2d');
      const width = wave.width / peaks.length;
      const height = wave.height / 2;
      background.clearRect(0, 0, wave.width, wave.height);
      background.fillStyle = getComputedStyle(wave).color;
      peaks.forEach((value, i) => {
        background.fillRect(i * width, height - value * height, width, value * height * 2);
      });
      context.fillStyle = getComputedStyle(wave).getPropertyValue('--st-primary-color').trim() || '#007e91';
      drawn = peaks;
    }
    context.clearRect(0, 0, wave.width, wave.height);
    context.drawImage(graph, 0, 0);
    context.fillRect(media.currentTime / media.duration * wave.width, 0, 2, wave.height);
    wave.setAttribute('aria-valuemax', String(media.duration));
    wave.setAttribute('aria-valuenow', String(media.currentTime));
    wave.setAttribute('aria-valuetext', time(media.currentTime));
  }
  wave.onclick = event => {
    const rect = wave.getBoundingClientRect();
    seek(Math.max(0, (event.clientX - rect.left) / rect.width * media.duration));
  };
  wave.onkeydown = event => {
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault();
      seek(Math.max(0, media.currentTime + (event.key === 'ArrowLeft' ? -1 : 1)));
    }
  };

  function update() {
    if (media.dataset.end && media.currentTime >= Number(media.dataset.end)) {
      media.pause();
      const end = Number(media.dataset.end);
      delete media.dataset.end;
      media.currentTime = Math.min(end, media.duration);
    }
    const position = media.currentTime;
    const selected = intervals[preferred()];
    const active = selected && position >= selected[0] && position < selected[1] ?
      preferred() : intervals.findIndex(([start, end]) => position >= start && position < end);
    if (active !== preferred() && media.dataset.pending === undefined) delete media.dataset.selected;
    showReading(active);
    showEditor(active);
    drawWave();
    const previous = active >= 0 ? active - 1 : intervals.findLastIndex(([start]) => start < position);
    const next = active >= 0 ? active + 1 : intervals.findIndex(([start]) => start > position);
    const ready = media.readyState > 0 && !media.error;
    control('time').textContent = time(position);
    control('cue').textContent = media.error ? 'Запись недоступна' :
      active < 0 ? '' : 'Реплика ' + (active + 1) + ' из ' + intervals.length;
    control('play').disabled = !ready || active < 0;
    control('prev').disabled = !ready || previous < 0;
    control('next').disabled = !ready || next < 0 || next >= intervals.length;
    control('mark').disabled = !ready;
    control('back').disabled = !ready || position <= 0;
    control('forward').disabled = !ready || position >= media.duration;
    control('prev').onclick = () => seek(intervals[previous][0], null, previous);
    control('next').onclick = () => seek(intervals[next][0], null, next);
    control('play').onclick = () => seek(...intervals[active], active);
  }

  function seek(position, end = null, index = null) {
    if (!Number.isFinite(position) || position < 0) return;
    if (index === null) delete media.dataset.selected;
    else media.dataset.selected = String(index);
    if (media.readyState === 0) {
      // Only the most recent request survives a delayed metadata load.
      media.dataset.pending = String(position);
      return;
    }
    delete media.dataset.pending;
    const token = String(Number(media.dataset.playToken || 0) + 1);
    media.dataset.playToken = token;
    if (end === null) delete media.dataset.end;
    else media.dataset.end = String(end);
    media.currentTime = Math.min(position, media.duration);
    media.dataset.seekStart = String(media.currentTime);
    if (end !== null) {
      const playing = media;
      const stopAtBoundary = () => {
        if (media === playing && media.dataset.playToken === token && !media.paused && media.dataset.end) {
          if (media.currentTime >= Number(media.dataset.end)) update();
          else requestAnimationFrame(stopAtBoundary);
        }
      };
      media.play().then(stopAtBoundary).catch(() => {});
    }
    update();
  }

  function load(position) {
    const index = changed ? data.index : media ? preferred() : null;
    const cleaned = data.cleaned && source.value === 'cleaned';
    const route = cleaned ? '/_local/cleaned/' : '/_local/recording/';
    const path = route + encodeURIComponent(data.job);
    if (!media || media.getAttribute('src') !== path) {
      if (media) {
        media.pause();
        media.onloadedmetadata = media.ontimeupdate = media.onseeking = media.onseeked = media.onerror = null;
        media.removeAttribute('src');
        media.load();
      }
      media = document.createElement(data.video && !cleaned ? 'video' : 'audio');
      media.controls = true;
      media.preload = 'metadata';
      media.setAttribute('aria-label', 'Запись разговора');
      media.src = path;
      control('media').replaceChildren(media);
    }
    media.dataset.revision = revision;
    media.playbackRate = Number(speed.value);
    media.onloadedmetadata = () => {
      if (media.dataset.pending !== undefined) seek(Number(media.dataset.pending), null, preferred());
      else update();
    };
    media.onseeking = () => {
      if (Math.abs(media.currentTime - Number(media.dataset.seekStart)) > .02) {
        delete media.dataset.end;
        delete media.dataset.selected;
      }
    };
    media.ontimeupdate = media.onseeked = media.onerror = update;
    if (position !== null) seek(position, null, index);
    update();
  }

  source.onchange = () => load(Number(media.dataset.pending ?? media.currentTime));
  speed.onchange = () => { media.playbackRate = Number(speed.value); };
  control('back').onclick = () => seek(Math.max(0, media.currentTime - 5));
  control('forward').onclick = () => seek(media.currentTime + 5);
  control('mark').onclick = () => {
    media.pause();
    const position = media.currentTime;
    control('marked').textContent = 'Отмечено ' + time(position);
    setStateValue('position', {job: data.job, ref: data.ref, revision: data.revision, position});
  };
  panel.onkeydown = event => {
    if (!event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault();
      control(event.key === 'ArrowLeft' ? 'back' : 'forward').click();
    }
  };
  if (changed || reading.dataset.length !== String(intervals.length)) highlighted = -2;
  reading.dataset.length = String(intervals.length);
  for (const line of reading.children) {
    const index = Number(line.dataset.index);
    if (intervals[index]) {
      line.textContent = time(intervals[index][0]) + ' · ' + data.lines[index];
      line.onclick = () => seek(intervals[index][0], null, index);
    }
  }
  load(changed || !media ? data.start : null);
  // Filter and page changes replace the rows without changing the playback time.
  // The editor inserts the text field below the button. On short screens
  // the browser can focus a partially visible field without scrolling it.
  let focusFrame;
  function revealField(event) {
    const field = event.target;
    if (!field.matches('textarea')) return;
    cancelAnimationFrame(focusFrame);
    focusFrame = requestAnimationFrame(() => {
      if (!field.isConnected || field !== field.ownerDocument.activeElement) return;
      const bounds = field.getBoundingClientRect();
      const view = editor.getBoundingClientRect();
      const top = Math.max(view.top, (playerFrame || panel).getBoundingClientRect().bottom);
      if (bounds.top < top || bounds.bottom > view.bottom) {
        field.scrollIntoView({block: 'center', inline: 'nearest'});
      }
    });
  }
  const observer = new MutationObserver(() => showEditor(lastActive));
  if (editor) {
    observer.observe(editor, {childList: true, subtree: true});
    editor.addEventListener('focusin', revealField);
  }
  return () => {
    cancelAnimationFrame(focusFrame);
    editor?.removeEventListener('focusin', revealField);
    observer.disconnect();
    highlightedButton?.removeAttribute('aria-current');
  };
}
"""

_PLAYER_CSS = """
.player {padding: .5rem 0; color: var(--st-text-color); background: var(--st-background-color)}
.media > * {width: 100%; max-height: 36vh; display: block}
.wave {width: 100%; height: 2rem; cursor: pointer; color: var(--st-text-color)}
.wave:focus-visible {outline: 2px solid var(--st-primary-color)}
.controls, .status {display: flex; flex-wrap: wrap; align-items: center; gap: .35rem; margin-top: .35rem}
.controls button, .controls select {
  border: 1px solid var(--st-border-color); border-radius: .45rem;
  font: inherit; color: inherit; background: var(--st-secondary-background-color);
  padding: .25rem .5rem; cursor: pointer; min-height: 2rem;
}
.controls button:disabled {opacity: .6; cursor: default}
.controls button:focus-visible, .controls select:focus-visible {outline: 2px solid var(--st-primary-color)}
.status {font-size: .9rem; font-variant-numeric: tabular-nums; gap: .7rem}
.status .cue {font-weight: 600}
.reading {position: relative; overflow-y: auto; max-height: min(8rem, 18vh); margin-top: .35rem}
.reading button {display:block; text-align:left; color:inherit; font:inherit; font-size:.9rem;
  padding:.3rem .6rem; width:100%; border:0; border-left:4px solid transparent;
  white-space:pre-wrap; overflow-wrap:anywhere; background:transparent; cursor:pointer}
.reading button[aria-current] {border-left-color:var(--st-primary-color);
  background:var(--st-secondary-background-color); font-weight:600}
@media (max-width: 719px) {
  .player {padding: .2rem 0}
  .controls, .status {gap: .25rem; margin-top: .2rem}
  .controls button, .controls select {font-size: .85rem; padding: .2rem .35rem}
  .media > video {max-height: 16vh}
}
"""


def player(job_id, start, revision, video, *, cleaned=False, segments=(), ref=None, index=None, waves=None):
    """Return the last explicitly marked position for this version and seek."""
    ref = ref or job_id
    render = st.components.v2.component("rkmmp_player", js=_PLAYER_JS, css=_PLAYER_CSS)
    result = render(key="recording_" + job_id,
                    data={"job": job_id, "ref": ref, "start": start, "revision": revision, "index": index,
                          "video": video, "cleaned": cleaned, "waves": waves or {},
                          "intervals": [[row.start, row.end] for row in segments],
                          "lines": [row.text for row in segments]},
                    on_position_change=lambda: None)
    mark = result.get("position")
    if not isinstance(mark, dict) or (mark.get("job"), mark.get("ref"), mark.get("revision")) != (
            job_id, ref, revision):
        return None
    position = mark.get("position")
    if type(position) in (float, int) and 0 <= position < math.inf:
        return float(position)
    return None


def local_downloads(workspace, current):
    # Keep only the selected format across reruns. File bytes stay in the
    # authenticated component, never in Streamlit's shared media registry.
    for ext in FORMATS:
        if st.button(f"Подготовить {ext.upper()}", key=f"prepare_{ext}"):
            st.session_state.local_export = (current, ext)
    ref, ext = st.session_state.get("local_export", (None, None))
    if ref != current:
        return
    try:
        with observe("download"):
            payload = b64encode(workspace.read(current, ext)).decode("ascii")
    except (OSError, ValueError, KeyError, TypeError):
        st.warning("Экспорт недоступен. Проверьте целостность сохранённой версии.")
        return
    render = st.components.v2.component("rkmmp_export", js="""
    export default function({ parentElement, data }) {
      const link = document.createElement('a');
      link.download = data.filename;
      link.textContent = data.label;
      link.href = data.uri;
      parentElement.replaceChildren(link);
    }
    """)
    render(key="local_export_link", data={"filename": f"transcript.{ext}", "label": f"Скачать {ext.upper()}",
                                         "uri": f"data:{FORMATS[ext]};base64,{payload}"})


def downloads(workspace, current):
    for ext, mime in FORMATS.items():
        if st.button(f'Подготовить {ext.upper()}', key=f'prepare_{ext}'):
            try:
                with observe("download"):
                    payload = b64encode(workspace.read(current, ext)).decode("ascii")
                # Inline bytes go only to this authenticated WebSocket session. Streamlit's
                # shared media endpoint is not used for protected files.
                st.components.v1.html(
                    f'<a download="transcript.{ext}" href="data:{mime};base64,{payload}">'
                    f'Скачать {ext.upper()}</a>', height=38,
                )
            except OSError:
                st.warning("Экспорт временно недоступен.")
