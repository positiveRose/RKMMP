r"""Run: .venv\Scripts\python.exe -m streamlit run app.py"""
from pathlib import Path
import uuid
import streamlit as st
from config import ROOT, Settings, INPUTS, OUTPUTS
from src.audio_processor import SUPPORTED
from src.document_export import export_documents, timestamp
from src.models import Dialogue
from src.pipeline import process_recording
from src.observability import error_type, observe, start_metrics_server

start_metrics_server()
st.set_page_config(page_title='РКММП — анализ диалогов', layout='wide')
st.title('Распознавание речевых диалогов')
st.caption('Базовая версия · локальная обработка · русский язык')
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
                folder = INPUTS / uuid.uuid4().hex
                folder.mkdir(parents=True, exist_ok=False)
                name = Path(uploaded.name.replace('\\', '/')).name
                if not name or name in {'.', '..'}:
                    raise ValueError("Некорректное имя входного файла")
                source = folder / name
                staged = folder / ('upload-' + uuid.uuid4().hex + '.pending')
                try:
                    with staged.open('xb') as handle:
                        handle.write(uploaded.getbuffer())
                    staged.rename(source)
                finally:
                    staged.unlink(missing_ok=True)
            bar = st.progress(0, text='Подготовка')
            dialogue, paths = process_recording(source, Settings(model=model, num_speakers=count or None,
                device=device, beam_size=beam, vad_filter=vad, condition_on_previous_text=context),
                lambda value, text: bar.progress(value, text=text), source_name=name)
            st.session_state['dialogue'] = dialogue.to_dict()
            st.session_state['paths'] = {k: str(v) for k, v in paths.items()}
            st.session_state['revision'] = uuid.uuid4().hex
            st.success('Готово. Откройте раздел «Результаты».')
        except Exception as exc:
            st.error(f"Не удалось завершить операцию ({error_type(exc)}).")

with results:
    if 'dialogue' not in st.session_state:
        st.write('Здесь появится расшифровка обработанной записи.')
    else:
        data = st.session_state['dialogue']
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
                        paths = export_documents(Dialogue.from_dict(updated), OUTPUTS)
                    st.session_state['dialogue'] = updated
                    st.session_state['paths'] = {k: str(v) for k, v in paths.items()}
                    st.session_state['revision'] = uuid.uuid4().hex
                    st.session_state['manual_export_saved'] = True
                    st.rerun()
                except Exception as exc:
                    st.error(f"Не удалось завершить операцию ({error_type(exc)}).")
        elif not unaligned:
            st.info('Речь не распознана.')
        with st.expander('Перекрытия речи'):
            st.json(data['overlaps'])
        for ext, path in st.session_state.get('paths', {}).items():
            target = Path(path)
            try:
                with observe("download"):
                    payload = target.read_bytes()
            except OSError:
                st.warning("Экспорт временно недоступен. Сохраните новую версию или обратитесь к оператору.")
                continue
            st.download_button(f'Скачать {ext.upper()}', payload, file_name=target.name,
                mime={'docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                      'txt': 'text/plain', 'json': 'application/json'}[ext])
