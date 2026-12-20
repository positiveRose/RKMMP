r"""Run: .venv\Scripts\python.exe -m streamlit run app.py"""
from base64 import b64encode
import uuid
import streamlit as st
from config import Settings
from src.audio_processor import SUPPORTED
from src.document_export import timestamp
from src.models import Dialogue
from src.streamlit_auth import require_access
from src.workspaces import AudioWorkspace, FORMATS
from src.observability import error_type, observe, start_metrics_server

start_metrics_server()
st.set_page_config(page_title='РКММП — анализ диалогов', layout='wide')
st.title('Распознавание речевых диалогов')
st.caption('Базовая версия · локальная обработка · русский язык')
def demo():
    st.info("Демонстрация · синтетический пример · загрузки отключены")
    st.text("00:00–00:04  Говорящий 1: Подготовим демонстрационный стенд.")
    st.text("00:04–00:08  Говорящий 2: Проверим изоляцию локальных результатов.")


workspace = AudioWorkspace(require_access(demo))
processing, results = st.tabs(['Обработка', 'Результаты'])

with processing:
    st.info('При первом запуске загружаются веса моделей. Аудио обрабатывается локально. Для Community-1 примите условия на Hugging Face и задайте HF_TOKEN в .env.')
    uploaded = st.file_uploader('Аудио или видео', type=[s[1:] for s in sorted(SUPPORTED)])
    model = st.selectbox('Модель распознавания', ['tiny', 'base', 'small', 'medium', 'large-v3', 'turbo'], index=2)
    count = st.number_input('Количество говорящих (0 — автоматически)', min_value=0, max_value=50, value=0)
    device = st.selectbox('Устройство', ['auto', 'cpu', 'cuda'], help='auto: попытка GPU, при ошибке — повтор на CPU. cuda: ошибки показываются без перехода на CPU.')
    with st.expander('Параметры распознавания'):
        beam = st.number_input('Размер луча поиска', min_value=1, max_value=10, value=5)
        vad = st.checkbox('Фильтр речевой активности (VAD)', value=True)
        context = st.checkbox('Учитывать текст предыдущего сегмента', value=False)
    if st.button('Начать обработку', disabled=uploaded is None, type='primary'):
        try:
            with observe("audio_upload"):
                bar = st.progress(0, text='Подготовка')
                reference = workspace.record(uploaded.name, uploaded.getbuffer(),
                    Settings(model=model, num_speakers=count or None, device=device, beam_size=beam,
                             vad_filter=vad, condition_on_previous_text=context),
                    lambda value, text: bar.progress(value, text=text))
            st.session_state['reference'] = reference
            st.session_state['revision'] = uuid.uuid4().hex
            st.success('Готово. Откройте раздел «Результаты».')
        except Exception as exc:
            st.error(f"Не удалось завершить операцию ({error_type(exc)}).")

with results:
    current = st.session_state.get("reference")
    try:
        available = workspace.completed()
        if available:
            with st.form("previous_record"):
                selected = st.selectbox("Сохранённые результаты", available)
                if st.form_submit_button("Открыть"):
                    st.session_state["reference"] = current = selected
                    st.session_state["revision"] = uuid.uuid4().hex
        data = workspace.result(current).to_dict() if current else None
    except (OSError, ValueError):
        st.error("Результат недоступен.")
        data = None
    if data is None:
        st.write('Здесь появится расшифровка обработанной записи.')
    else:
        st.subheader(data['source'])
        st.write(f"Длительность: {timestamp(data['duration'])}. Говорящих: {len(data['speakers'])}.")
        for warning in data['metadata'].get('warnings', []):
            st.warning(warning)
        st.caption('ID обозначает голос в пределах этой записи и не устанавливает личность. Перекрывающуюся речь и сомнительные назначения проверьте вручную.')
        st.caption('Текст — гипотеза ASR. Оценка probability модели не является измеренной точностью текста или голоса.')
        if data['metadata'].get('alignment_diagnostics'):
            with st.expander('Участки с ограничениями временных меток'):
                st.json(data['metadata']['alignment_diagnostics'])
        if data['metadata'].get('possible_speech_without_asr'):
            with st.expander('Акустические интервалы без текста — требуется прослушивание'):
                st.json(data['metadata']['possible_speech_without_asr'])
        unaligned = data['metadata'].get('unaligned_asr', [])
        if unaligned:
            st.warning('Часть текста сохранена без пригодных временных меток и без назначения говорящего.')
            for item in unaligned:
                st.write(item['text'])
        st.write(' · '.join(f'{label} ({speaker})' for speaker, label in data['speakers'].items()))
        rows = []
        for segment in data['segments']:
            if segment['speaker'] is None:
                status = 'Не определён'
            elif segment.get('uncertain'):
                status = 'Неуверенное назначение'
            else:
                status = 'Назначен'
            rows.append({**{key: segment[key] for key in ('start', 'end', 'speaker', 'text')},
                         'speaker_status': status})
        if rows:
            edited = st.data_editor(rows, key='editor_' + st.session_state['revision'], hide_index=True,
                disabled=['start', 'end', 'speaker_status'], use_container_width=True,
                column_config={'start': st.column_config.NumberColumn('Начало, с'),
                    'end': st.column_config.NumberColumn('Конец, с'),
                    'speaker': st.column_config.SelectboxColumn('Говорящий (ID)', options=list(data['speakers'])),
                    'speaker_status': st.column_config.TextColumn('Статус говорящего', disabled=True),
                    'text': st.column_config.TextColumn('Текст', width='large')})
            if st.session_state.pop('manual_export_saved', False):
                st.success('Сохранена новая версия.')
            if st.button('Сохранить исправления в новые DOCX / TXT / JSON'):
                try:
                    import copy
                    updated = copy.deepcopy(data)
                    for original, row in zip(updated['segments'], edited):
                        speaker_changed = original['speaker'] != row['speaker']
                        if speaker_changed or original['text'] != row['text']:
                            # Old acoustic word attribution is no longer authoritative after edits.
                            if speaker_changed or row['speaker'] is None:
                                original['uncertain'] = row['speaker'] is None
                            original.update(speaker=row['speaker'], text=row['text'], words=[])
                    updated['metadata']['manual_edits'] = True
                    with observe("manual_export"):
                        reference = workspace.save(current, Dialogue.from_dict(updated))
                    st.session_state['reference'] = reference
                    st.session_state['revision'] = uuid.uuid4().hex
                    st.session_state['manual_export_saved'] = True
                    st.rerun()
                except Exception as exc:
                    st.error(f"Не удалось завершить операцию ({error_type(exc)}).")
        elif not unaligned:
            st.info('Речь не распознана.')
        with st.expander('Перекрытия речи'):
            st.json(data['overlaps'])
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
