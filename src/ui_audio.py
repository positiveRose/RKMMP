"""Shared editing and authenticated file delivery for Audio and Local."""
from base64 import b64encode
import copy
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


def player(job_id, start, revision, video):
    # Streamlit's built-in start_time is integral. Keep the fractional position
    # in component data and use only a fixed, authenticated same-origin route.
    render = st.components.v2.component(
        "rkmmp_player",
        js="""
        export default function({ parentElement, data }) {
          const tag = data.video ? "video" : "audio";
          let media = parentElement.querySelector(tag);
          const path = "/_local/recording/" + encodeURIComponent(data.job);
          if (!media || media.getAttribute("src") !== path) {
            media = document.createElement(tag);
            media.controls = true;
            media.preload = "metadata";
            media.style.width = "100%";
            media.style.maxHeight = "45vh";
            media.setAttribute("aria-label", "Запись разговора");
            media.src = path;
            parentElement.replaceChildren(media);
          }
          if (media.dataset.revision !== String(data.revision)) {
            media.dataset.revision = String(data.revision);
            const seek = () => {
              if (Number.isFinite(data.start) && data.start >= 0 && data.start < media.duration)
                media.currentTime = data.start;
            };
            if (media.readyState) seek();
            else media.addEventListener("loadedmetadata", seek, { once: true });
          }
        }
        """,
    )
    render(key="recording_" + job_id,
           data={"job": job_id, "start": start, "revision": revision, "video": video})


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
