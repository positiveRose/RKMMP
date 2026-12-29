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

  function update() {
    if (media.dataset.end && media.currentTime >= Number(media.dataset.end)) {
      media.pause();
      delete media.dataset.end;
    }
    const position = media.currentTime;
    const active = intervals.findIndex(([start, end]) => position >= start && position < end);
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
    control('prev').onclick = () => seek(intervals[previous][0]);
    control('next').onclick = () => seek(intervals[next][0]);
    control('play').onclick = () => seek(...intervals[active]);
  }

  function seek(position, end = null) {
    if (!Number.isFinite(position) || position < 0) return;
    if (media.readyState === 0) {
      // Only the most recent request survives a delayed metadata load.
      media.dataset.pending = String(position);
      return;
    }
    delete media.dataset.pending;
    if (end === null) delete media.dataset.end;
    else media.dataset.end = String(end);
    media.currentTime = Math.min(position, media.duration);
    if (end !== null) media.play().catch(() => {});
    update();
  }

  function load(position) {
    const cleaned = data.cleaned && source.value === 'cleaned';
    const route = cleaned ? '/_local/cleaned/' : '/_local/recording/';
    const path = route + encodeURIComponent(data.job);
    if (!media || media.getAttribute('src') !== path) {
      if (media) {
        media.pause();
        media.onloadedmetadata = media.ontimeupdate = media.onseeked = media.onerror = null;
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
      if (media.dataset.pending !== undefined) seek(Number(media.dataset.pending));
      else update();
    };
    media.ontimeupdate = media.onseeked = media.onerror = update;
    if (position !== null) seek(position);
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
  load(changed || !media ? data.start : null);
}
"""

_PLAYER_CSS = """
.player {padding: .5rem 0; color: var(--st-text-color); background: var(--st-background-color)}
.media > * {width: 100%; max-height: 36vh; display: block}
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
"""


def player(job_id, start, revision, video, *, cleaned=False, segments=(), ref=None):
    """Return the last explicitly marked position for this version and seek."""
    ref = ref or job_id
    render = st.components.v2.component("rkmmp_player", js=_PLAYER_JS, css=_PLAYER_CSS)
    result = render(key="recording_" + job_id,
                    data={"job": job_id, "ref": ref, "start": start, "revision": revision,
                          "video": video, "cleaned": cleaned,
                          "intervals": [[row.start, row.end] for row in segments]},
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
    except OSError:
        st.warning("Экспорт временно недоступен.")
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
