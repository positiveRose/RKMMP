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
