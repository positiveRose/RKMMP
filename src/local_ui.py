"""One Streamlit navigation tree for the local audio and knowledge workspaces."""
from importlib.util import find_spec
import os
from pathlib import Path
import sqlite3

import streamlit as st

from config import Settings
from src.access import private_path, private_sqlite
from src.audio_jobs import ACTIVE, JobRejected
from src.audio_processor import SUPPORTED, ffmpeg_path
from src.document_export import timestamp
from src.health import queue_metrics, readiness
from src.local_store import METHODS, MODELS, PROVIDERS, Preferences
from src.local_diagnostics import packages, probe, resources, storage
from src.observability import correlation, error_type, observe
from src.rag.answers import AnswerGenerator
from src.rag.deepseek import DeepSeek, DeepSeekBackend
from src.rag.embeddings import REVISION
from src.rag.external_budget import Ledger, Policy
from src.ui_audio import downloads, edited_dialogue, player
from src.ui_search import MAX_QUESTION_LENGTH, display_source, search

STATUS = {"queued": "В очереди", "running": "Обрабатывается", "retry_wait": "Ожидает повтора",
          "completed": "Готово", "failed": "Ошибка", "cancelled": "Отменено"}
STAGE = {"prepare": "Подготовка аудио", "diarization": "Разделение голосов",
         "transcription": "Распознавание речи", "alignment": "Сопоставление реплик", "export": "Экспорт"}
DEVICE = {"auto": "Автоматически", "cpu": "CPU", "cuda": "GPU · CUDA"}
FAILURES = {"disk": "Недостаточно места.", "queue_full": "Очередь заполнена.",
            "rate_limit": "Слишком много заданий. Повторите через минуту.",
            "size": "Проверьте размер файла.", "type": "Формат не поддерживается.",
            "retry_unavailable": "Повтор уже использован."}
ERRORS = (OSError, ValueError, RuntimeError, sqlite3.Error, ImportError, TypeError, KeyError)
CSS = """
<style>
.block-container {max-width: 1080px; padding-top: 3.75rem; padding-bottom: 5rem}
[data-testid="stSidebar"] [data-testid="stSidebarNav"] a {border-radius: .6rem; padding-block: .5rem}
[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] {font-weight: 650}
[data-testid="stMetricValue"] {font-size:1.55rem}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:1rem}
[data-testid="stText"] {white-space:pre-wrap; overflow-wrap:anywhere}
h1,h2,h3 {letter-spacing:-.035em; overflow-wrap:anywhere}
[data-testid="stButton"] button {min-height:2.6rem; border-radius:.65rem}
@media (max-width: 650px) {
  .block-container {padding-inline:1rem; padding-top:3rem}
  [data-testid="stHorizontalBlock"] {flex-wrap:wrap}
  [data-testid="stColumn"] {min-width: min(100%, 12rem)}
  [data-testid="stMetricValue"] {font-size:1.3rem}
}
</style>
"""


def installed_models():
    hub = Path(os.environ["HF_HUB_CACHE"])
    def cached(slug, filename):
        return any((path / filename).is_file() for path in (hub / slug / "snapshots").glob("*"))
    whisper = [m for m in MODELS if cached("models--Systran--faster-whisper-" + m, "model.bin")]
    community = cached("models--pyannote--speaker-diarization-community-1", "config.yaml")
    e5 = Path(os.environ["RKMMP_RAG_E5"])
    e5_ready = (e5.name == REVISION and (e5 / "model.safetensors").is_file()
                and find_spec("transformers") is not None and find_spec("torch") is not None)
    try:
        ffmpeg = Path(ffmpeg_path()).is_file()
    except (OSError, RuntimeError):
        ffmpeg = False
    audio = all(find_spec(name) for name in ("faster_whisper", "pyannote", "torch", "soundfile", "ctranslate2"))
    return whisper, community, e5_ready, audio and ffmpeg


def local_generator(root, owner, *, authorize):
    key = private_path(root / "deepseek.key")
    policy = Policy.from_file(private_path(root / "deepseek-policy.json"))
    ledger = Ledger(private_sqlite(root / "deepseek.sqlite"), policy)
    client = DeepSeek(ledger, key_provider=lambda: private_path(key).read_text("ascii"),
                      connect_timeout=10, timeout=60, deadline=75)
    return AnswerGenerator(DeepSeekBackend(client, "streamlit-grounded-v1:" + owner, authorize=authorize),
                           client.max_output)


class Site:
    def __init__(self, services):
        self.services = services
        self.store = services.store
        self.audio = self.store.audio
        self.rag = self.store.rag
        self.state = st.session_state
        self.pages = {}
        self.whisper, self.community, self.e5, self.engine = installed_models()
        self.external = all(private_path(self.store.root / name).is_file()
                            for name in ("deepseek.key", "deepseek-policy.json"))
        try:
            self.prefs = self.store.preferences()
        except ERRORS:
            st.warning("Настройки повреждены. Используются исходные значения. Сохраните настройки заново.")
            self.prefs = Preferences()

    def run(self):
        st.markdown(CSS, unsafe_allow_html=True)
        for key, title, icon in (
            ("home", "Главная", "home"), ("audio", "Обработка аудио", "graphic_eq"),
            ("transcripts", "Расшифровки", "notes"), ("documents", "Документы", "folder_open"),
            ("questions", "Вопросы и ответы", "forum"), ("history", "История", "history"),
            ("monitoring", "Мониторинг", "monitoring"), ("settings", "Настройки", "settings"),
        ):
            view = self.audio_page if key == "audio" else getattr(self, key)
            self.pages[key] = st.Page(view, title=title, icon=f":material/{icon}:",
                                      url_path=key, default=key == "home")
        page = st.navigation(list(self.pages.values()))
        if requested := st.query_params.get("page"):
            del st.query_params["page"]
            if requested in self.pages:
                self.go(requested)
        st.sidebar.markdown("### РКММП")
        st.sidebar.caption("Локальная библиотека")
        if notice := self.state.pop("notice", None):
            st.success(notice)
        if warning := self.state.pop("history_warning", None):
            st.warning(warning)
        try:
            page.run()
        except JobRejected as error:
            st.warning(FAILURES.get(error.code, "Операция недоступна."))
        except ERRORS as error:
            st.error(f"Операция не выполнена. Проверьте данные и повторите попытку ({error_type(error)}).")

    def go(self, key, **values):
        self.state.update(values)
        if key == "transcripts":
            self.state.seek_revision = self.state.get("seek_revision", 0) + 1
            self.state.pop("selected_version", None)
        if key == "questions" and "document_scope" in values:
            self.state.pop("result", None)
            self.state.pop("last_scope", None)
        st.switch_page(self.pages[key])

    def worker_ready(self):
        worker = self.services.processes.get("worker")
        return worker is not None and worker.poll() is None and readiness("worker", self.audio.queue)["status"] == "healthy"

    @st.fragment(run_every=5)
    def home(self):
        st.title("Записи и документы")
        st.write("Расшифруйте разговор, уточните реплики и найдите ответ по своим материалам.")
        left, right = st.columns(2)
        if left.button("Загрузить запись", type="primary", icon=":material/upload:", width="stretch"):
            self.go("audio")
        if right.button("Задать вопрос", icon=":material/search:", width="stretch"):
            self.go("questions")
        cards = st.columns(3)
        cards[0].metric("Расшифровки", self.audio.result_count(), border=True)
        cards[1].metric("Документы", len(self.rag.documents()), border=True)
        cards[2].metric("Обработчик", "Готов" if self.worker_ready() else "Недоступен", border=True)
        st.caption("Whisper · " + (", ".join(self.whisper) or "нет весов") +
                   " Community-1 · " + ("веса найдены" if self.community else "нет весов") +
                   " E5 · " + ("веса найдены" if self.e5 else "недоступна"))
        st.subheader("Последние задания")
        self.jobs(5)

    def jobs(self, limit=None):
        total = self.audio.job_count()
        if not total:
            st.info("Заданий пока нет. Загрузите аудио или видео, чтобы начать.")
            return
        offset = 0 if limit else self.page_number(total, "Страница заданий")
        jobs = self.audio.jobs(offset=offset)
        if jobs is None:
            st.warning("Очередь временно недоступна.")
            return
        for job in jobs[:limit]:
            with st.container(border=True):
                left, right = st.columns([3, 1])
                left.text(job.source_name)
                left.caption(STATUS[job.status] + " · " + job.id[:8])
                if job.status in ACTIVE:
                    left.progress(job.progress, text=STAGE.get(job.stage, "Ожидание"))
                    if right.button("Отменить", key="cancel_" + job.id):
                        self.audio.queue.cancel(self.store.access.identity, job.id)
                        st.rerun()
                elif job.status == "failed":
                    left.warning(f"Причина: {job.error}. Попыток: {job.attempts}.")
                    if right.button("Повторить", key="retry_" + job.id):
                        self.audio.queue.retry(self.store.access.identity, job.id)
                        st.rerun()
                elif job.status == "completed" and right.button("Открыть", key="open_" + job.id):
                    self.go("transcripts", selected_ref=job.id, seek=0)

    @staticmethod
    def page_number(total, label, key=None):
        if total <= 50:
            return 0
        number = st.number_input(label, 1, (total + 49) // 50, 1, key=key)
        return (number - 1) * 50

    @st.fragment(run_every=3)
    def queue_status(self):
        st.subheader("Очередь")
        if st.button("Обновить состояния"):
            st.rerun()
        self.jobs()

    @st.fragment(run_every=3)
    def audio_page(self):
        st.title("Обработка аудио")
        limits = self.audio.queue.limits
        st.caption(f"До {limits.upload_mib} МиБ и {limits.duration // 60} минут. "
                   "WAV, MP3, M4A, FLAC, MP4, MKV.")
        uploaded = st.file_uploader("Аудио или видео", type=[s[1:] for s in sorted(SUPPORTED)],
                                    max_upload_size=limits.upload_mib)
        model = st.selectbox("Модель Whisper", MODELS, index=MODELS.index(self.prefs.model))
        device = st.selectbox("Устройство", DEVICE.keys(), index=list(DEVICE).index(self.prefs.device),
                              format_func=DEVICE.get, help="Автоматически: сначала GPU, при ошибке — CPU.")
        count = st.number_input("Количество говорящих (0 — автоматически)", 0, 50, 0)
        with st.expander("Параметры распознавания"):
            beam = st.number_input("Размер луча поиска", 1, 10, 5)
            vad = st.checkbox("Фильтр речевой активности (VAD)", True)
            context = st.checkbox("Учитывать текст предыдущего сегмента")
        missing = []
        if model not in self.whisper:
            missing.append("веса Whisper " + model)
        if not self.community:
            missing.append("Community-1")
        if not self.engine:
            missing.append("зависимости обработки или FFmpeg")
        if not self.worker_ready():
            missing.append("обработчик очереди")
        if missing:
            st.warning("Для запуска нужны " + ", ".join(missing) + ". Поиск по документам доступен.")
        if st.button("Начать обработку", type="primary", disabled=uploaded is None or bool(missing)):
            with correlation() as op, observe("audio_upload"):
                job = self.audio.enqueue(uploaded.name, uploaded.getbuffer(),
                                         Settings(model=model, device=device, num_speakers=count or None,
                                                  beam_size=beam, vad_filter=vad,
                                                  condition_on_previous_text=context), correlation_id=op)
            self.state.notice = "Задание принято · " + job[:8]
            st.rerun()
        st.subheader("Очередь")
        if st.button("Обновить состояния"):
            st.rerun()
        self.jobs()

    def history(self):
        st.title("История")
        jobs, questions = st.tabs(["Задания", "Вопросы и ответы"])
        with jobs:
            self.queue_status()
        with questions:
            self.question_history()

    def question_history(self):
        history = self.store.history
        total, _ = history.entries()
        if not total:
            st.info("Сохранённых вопросов пока нет. Включите историю в настройках.")
            return
        offset = self.page_number(total, "Страница вопросов")
        _, entries = history.entries(offset)
        docs = {doc.id: doc for doc in self.rag.documents()}
        for key, date, question, answer, method, sources in entries:
            if any(source["document"] not in docs or docs[source["document"]].version != source["version"]
                   for source in sources):
                continue
            with st.container(border=True):
                st.caption(f"{date[:10]} · {date[11:19]} UTC · {method}")
                st.text(question)
                if answer:
                    st.text(answer)
                for source in sources:
                    doc = docs.get(source["document"])
                    if doc and doc.version == source["version"]:
                        st.caption(f"{doc.source or doc.name} · {doc.version[:12]} · "
                                   f"символы {source['start']}–{source['end']}")
                if st.button("Удалить вопрос", key="delete_question_" + key):
                    history.delete(key)
                    st.rerun()
        if st.checkbox("Подтверждаю очистку истории вопросов"):
            if st.button("Очистить историю вопросов"):
                history.clear()
                st.rerun()

    def monitoring(self):
        st.title("Мониторинг")
        st.write("Сайт работает. Обработчик " + ("готов." if self.worker_ready() else "недоступен."))
        for name in ("prometheus", "grafana"):
            status = "выключен" if self.services.monitoring is None else (
                "доступен" if self.services.ready(name) else "недоступен")
            st.write(name.title() + " · " + status)
        if self.services.monitoring is None:
            st.caption("Чтобы запустить проверенные Prometheus и Grafana, укажите --monitoring-root при запуске.")
        with st.expander("Показатели очереди", expanded=True):
            metrics = queue_metrics(self.audio.queue)
            values = [line for line in metrics.splitlines() if line.startswith("rkmmp_queue_jobs{")]
            for value in values:
                state = value.split('"')[1]
                st.text(f"{STATUS[state]} · {value.rsplit(' ', 1)[-1]}")
        with st.expander("Метрики приложения"):
            from src.observability import _registry
            st.code(metrics + _registry.render(), language=None, wrap_lines=True)
        if st.button("Обновить показатели"):
            self.state.resource_sample = resources()
        if "resource_sample" not in self.state:
            self.state.resource_sample = resources()
        sample = self.state.resource_sample
        st.caption("Использование ресурсов компьютера · обновляется по кнопке")
        if "cpu" in sample:
            st.text(f"CPU · {sample['cpu']:.1f} %")
        if "ram" in sample:
            used, total = sample["ram"]
            st.text(f"RAM · {used / 1024**3:.1f} из {total / 1024**3:.1f} ГиБ")
        for i, load, used, total in sample.get("gpu", []):
            st.text(f"GPU {i} · {load} % · VRAM {used} из {total} МиБ")
        if not sample.get("gpu"):
            st.caption("Данные о загрузке видеокарты недоступны.")
        st.subheader("Система и модели")
        st.write(f"CPU · логических процессоров {os.cpu_count() or 'неизвестно'}")
        if st.button("Проверить GPU и FFmpeg"):
            with st.spinner("Проверяем устройство и FFmpeg…"):
                self.services.probe = probe()
        if result := getattr(self.services, "probe", None):
            gpu = result["device"] if result["gpu"] else "недоступен" if result["gpu"] is False else "ошибка проверки"
            st.text(f"GPU · {gpu}   CUDA · {result['cuda'] or 'нет'}")
            if result.get("vram") and not sample.get("gpu"):
                used, total = result["vram"]
                st.text(f"VRAM при проверке CUDA · {used / 1024**2:.0f} из {total / 1024**2:.0f} МиБ")
            if result["ct2"] is not None:
                st.text("CTranslate2 · CUDA " + ("доступна" if result["ct2"] else "недоступна"))
            st.text("FFmpeg · " + ("проверен" if result["ffmpeg"] else "недоступен"))
        else:
            st.caption("Проверка GPU выполняется по запросу. Она не загружает модели.")
        st.text("Whisper · " + (", ".join(self.whisper) or "нет весов"))
        st.text("Community-1 · " + ("веса найдены" if self.community else "нет весов"))
        st.text("E5 · " + ("веса и зависимости найдены" if self.e5 else "недоступна"))
        if self.services.e5_checked:
            st.caption("E5 проверена в поиске за этот запуск.")
        last = self.audio.jobs(completed_only=True)
        if last:
            data = self.audio.result(last[0].id).metadata
            st.caption(f"Последнее задание · Whisper {data.get('transcription_device', '—')} · "
                       f"Community-1 {data.get('diarization_device', '—')}")
        st.caption(f"Локальная генерация · порт {self.prefs.port} · проверка при запросе")
        st.caption("DeepSeek · " + ("файлы настроены" if self.external else "не настроен") +
                   " · без сетевой проверки")
        with st.expander("Установленные пакеты"):
            for name, version in packages().items():
                st.text(f"{name} · {version or 'не установлен'}")
        st.subheader("Хранилище")
        sizes, volumes = storage(self.store)
        for label, free in volumes:
            st.text(f"{label} · свободно {free / 1024**3:.2f} ГиБ")
        for label in ("Исходные записи", "Расшифровки", "Экспорты", "Документы и версии",
                      "Векторные индексы", "Временные файлы и контрольные точки"):
            st.text(f"{label} · {sizes[label] / 1024**2:.2f} МиБ")
        st.caption("Для SQLite учтён объём содержимого без служебных страниц. "
                   "Модели и резервные копии исключены. Документы удаляются в разделе «Документы».")

    def settings(self):
        st.title("Настройки")
        st.caption("Сохраняются только параметры обработки и поиска. Веса моделей нужны отдельно.")
        with st.form("preferences"):
            st.subheader("Аудио и модели")
            model = st.selectbox("Модель Whisper", MODELS, index=MODELS.index(self.prefs.model),
                                 help="Для обработки нужны локальные веса выбранной модели.")
            device = st.selectbox("Устройство", DEVICE.keys(), index=list(DEVICE).index(self.prefs.device),
                                  format_func=DEVICE.get)
            st.subheader("Поиск")
            method = st.selectbox("Метод поиска", METHODS, index=METHODS.index(self.prefs.method),
                                  help="BM25 ищет слова. Dense сравнивает смысл. Hybrid объединяет выдачи.")
            k = st.slider("Число результатов", 1, 10, self.prefs.k)
            st.subheader("Генерация")
            generator = st.selectbox("Генерация", PROVIDERS, index=PROVIDERS.index(self.prefs.provider),
                                     help="Локальная модель требует отдельный сервер. DeepSeek требует согласия.")
            port = st.number_input("Порт локальной модели", 1, 65535, self.prefs.port)
            st.subheader("История и конфиденциальность")
            history = st.checkbox("Сохранять историю вопросов и ответов", self.prefs.history,
                                  help="Отключение останавливает новые записи. Очистка доступна в истории.")
            save = st.form_submit_button("Сохранить настройки", type="primary")
            reset = st.form_submit_button("Вернуть значения по умолчанию")
        if save or reset:
            self.store.save_preferences(Preferences() if reset else Preferences(model, device, method, k, generator, port, history))
            self.state.notice = "Настройки сохранены."
            st.rerun()
        st.subheader("Хранилище и мониторинг")
        st.caption("Объём материалов и состояние сервисов доступны в разделе «Мониторинг».")
        st.write("E5 · " + ("веса и зависимости найдены" if self.e5 else "нужны веса и зависимости"))
        st.write("DeepSeek · " + ("файлы настроены" if self.external else "не настроен"))
        st.caption("Передача материалов в DeepSeek требует отдельного подтверждения при каждом запросе.")


    def transcripts(self):
        st.title("Расшифровки")
        total = self.audio.result_count()
        if not total:
            st.info("Сохранённые расшифровки появятся после обработки записи.")
            return
        offset = self.page_number(total, "Страница результатов")
        choices = self.audio.completed(offset=offset)
        ref = self.state.get("selected_ref")
        if not choices:
            st.warning("Нет доступных результатов.")
            return
        labels = {key: (self.audio.queue.get(self.store.access.identity, key).source_name
                        if len(key) == 32 else self.audio.result(key).source) for key in choices}
        selected = st.selectbox("Сохранённые результаты", choices,
                                index=choices.index(ref) if ref in choices else 0, key="selected_version",
                                format_func=lambda key: f"{labels[key]} · {key[-8:]}")
        if st.button("Открыть результат"):
            self.state.update(selected_ref=selected, seek=0)
            self.state.seek_revision = self.state.get("seek_revision", 0) + 1
            st.rerun()
        if not ref:
            return
        if selected != ref:
            st.info("Чтобы перейти к выбранной версии, нажмите «Открыть результат».")
        data = self.audio.result(ref)
        st.text(data.source)
        st.caption(f"{timestamp(data.duration)} · Говорящих: {len(data.speakers)} · "
                   f"Версия {ref[-8:]} · {data.metadata.get('transcription_device', '—')}")
        warnings = list(dict.fromkeys(data.metadata.get("warnings", [])))
        if warnings or data.metadata.get("unaligned_asr") or data.overlaps:
            with st.expander("Диагностика · предупреждения и перекрытия"):
                for warning in warnings:
                    st.text(warning)
                if data.metadata.get("unaligned_asr"):
                    st.warning("Текст без точных временных меток")
                    for item in data.metadata["unaligned_asr"]:
                        st.text(item["text"])
                for name, title in (("alignment_diagnostics", "Ограничения временных меток"),
                                    ("possible_speech_without_asr", "Участки без распознанного текста")):
                    if data.metadata.get(name):
                        st.caption(title)
                        st.json(data.metadata[name], expanded=False)
                if data.overlaps:
                    st.caption("Перекрытия речи")
                    st.json(data.to_dict()["overlaps"], expanded=False)
        try:
            source = self.store.recording(ref, data)
        except ERRORS:
            source = None
        if source:
            start = self.state.get("seek", 0)
            job = self.store.job(ref, data)
            player(job.id, start, self.state.get("seek_revision", 0), source.suffix == ".mp4")
            st.caption("Позиция " + timestamp(start))
        else:
            st.info("Исходная запись недоступна. Текст и экспорт сохранены.")
        self.edit(ref, data, source is not None)

    def transcript_actions(self, ref, data, draft, rev, base):
        save, export, index, search = st.columns(4)
        if save.button("Сохранить новую версию", type="primary",
                       disabled=not draft or self.state.get(base + "_conflict", False)):
            rows = [{**s, **draft.get(str(i), {})} for i, s in enumerate(data.to_dict()["segments"])]
            if any(not s["text"].strip() for s in rows):
                st.warning("Заполните пустые реплики.")
                return
            with observe("manual_export"):
                edited = edited_dialogue(data.to_dict(), rows)
                edited.speakers.update(draft.get("names", {}))
                saved = self.store.publish(ref, edited, rev)
            self.state.pop(base, None)
            self.state.pop("selected_version", None)
            self.state.update(selected_ref=saved, notice="Сохранена новая версия.", seek=0)
            self.state.seek_revision = self.state.get("seek_revision", 0) + 1
            st.rerun()
        with export.popover("Скачать версию"):
            if draft:
                st.caption("Экспортируется сохранённая версия без черновика.")
            downloads(self.audio, ref)
        if index.button("Добавить в базу знаний", disabled=bool(draft)):
            from src.rag.documents import MAX_FILE
            if len(self.audio.read(ref, "json")) > MAX_FILE:
                st.warning("Для индексации нужен JSON до 8 МиБ. Экспорт по-прежнему доступен.")
                return
            with observe("import"):
                doc, outcome = self.store.index(ref)
            self.state.notice = {"added": "Расшифровка добавлена.", "updated": "Индекс обновлён.",
                                 "duplicate": "Эта версия уже в базе знаний."}[outcome]
            self.state["document_scope"] = doc.id
            self.state.pop("result", None)
            self.state.pop("last_scope", None)
            st.rerun()
        if search.button("Перейти к вопросам"):
            self.go("questions")

    def edit(self, ref, data, playable):
        rev, changes = self.store.draft(ref)
        base = "draft_" + ref
        if base not in self.state:
            self.state[base] = (rev, changes)
        saved_rev, draft = self.state[base]
        if rev != saved_rev:
            st.warning("Черновик изменён в другой вкладке. Скопируйте свои правки перед обновлением.")
            for speaker, label in draft.get("names", {}).items():
                st.text(f"{speaker} · {label}")
            for i, row in sorted((i, row) for i, row in draft.items() if i != "names"):
                st.text(f"Реплика {int(i) + 1} · {row.get('speaker', '')}")
                st.code(row.get("text", ""), language=None, wrap_lines=True)
            if st.button("Загрузить сохранённый черновик"):
                self.state.pop(base)
                for key in list(self.state):
                    if key.startswith(base + "_"):
                        self.state.pop(key, None)
                st.rerun()
            return
        if self.state.get(base + "_conflict"):
            st.error("Черновик не сохранён. Проверьте свободное место и повторите запись до ухода со страницы.")
            if st.button("Повторить запись черновика"):
                revision = self.store.save_draft(ref, saved_rev, draft)
                self.state[base] = (revision, draft)
                self.state.pop(base + "_conflict")
                st.rerun()
        if draft:
            st.info("Есть черновик. Для экспорта и поиска сохраните новую версию.")
        self.transcript_actions(ref, data, draft, rev, base)
        if not data.segments:
            st.info("Реплик с временными метками нет.")
            return

        def changed(i, field, key, *, value=None):
            revision, edited = self.state[base]
            edited = {**edited, str(i): {**edited.get(str(i), {}), field: self.state[key] if value is None else value}}
            try:
                revision = self.store.save_draft(ref, revision, edited)
                self.state.pop(base + "_conflict", None)
            except ERRORS:
                self.state[base + "_conflict"] = True
            self.state[base] = (revision, edited)

        names = {**data.speakers, **draft.get("names", {})}
        options = [None, *names]
        with st.popover("Переименовать говорящего", disabled=not names):
            voice = st.selectbox("Говорящий для переименования", list(names),
                                 format_func=lambda value: names[value] + " · " + value)
            if voice:
                label = st.text_input("Имя во всей расшифровке", value=names[voice], max_chars=64,
                                      key=f"{base}_name_{voice}").strip()
                if st.button("Применить имя", disabled=not label):
                    if any(label.casefold() == name.strip().casefold() for key, name in names.items() if key != voice):
                        st.warning("Выберите другое имя, чтобы различать говорящих.")
                    else:
                        changed("names", voice, f"{base}_name_{voice}", value=label)
                        st.rerun()

        left, middle, right = st.columns([3, 2, 2])
        query = left.text_input("Найти в расшифровке", key=base + "_search").strip().casefold()
        speaker_filter = middle.selectbox("Говорящий", ["all", *options], key=base + "_filter",
                                          format_func=lambda v: "Все" if v == "all" else names.get(v, "Не определён"))
        uncertain = right.checkbox("Только неуверенные", key=base + "_uncertain")
        visible = []
        editing = self.state.get(base + "_editing")
        for i, segment in enumerate(data.segments):
            row = draft.get(str(i), {})
            speaker = row.get("speaker", segment.speaker)
            text = row.get("text", segment.text)
            if i == editing:
                visible.append((i, segment, speaker, text))
                continue
            if (speaker_filter != "all" and speaker != speaker_filter) or query not in text.casefold():
                continue
            if uncertain and not (speaker is None or (speaker == segment.speaker and segment.uncertain)):
                continue
            visible.append((i, segment, speaker, text))
        st.caption(f"Реплик {len(visible)} из {len(data.segments)} · Правки сохраняются после выхода из поля.")
        if not visible:
            st.info("Реплик по этим условиям нет.")
            return
        offset = self.page_number(len(visible), "Страница реплик", key=f"{base}_page_{len(visible)}")
        if editing is not None:
            current = next((idx for idx, row in enumerate(visible) if row[0] == editing), None)
            if current is not None and not offset <= current < offset + 50:
                st.info("Завершите редактирование перед переходом на другую страницу.")
                offset = current // 50 * 50
        for i, segment, speaker, text in visible[offset:offset+50]:
            clock, content, controls = st.columns([2, 6, 2], vertical_alignment="top")
            clock.caption(timestamp(segment.start) + " – " + timestamp(segment.end))
            clock.text(names.get(speaker, "Не определён"))
            if speaker:
                clock.caption(speaker)
            if segment.overlapping_speakers:
                clock.caption("Перекрытие")
            if speaker is None or (speaker == segment.speaker and segment.uncertain):
                clock.caption("Неуверенно")
            content.text(text)
            if playable and controls.button("К фрагменту", key=f"seek_{i}"):
                self.state.seek = segment.start
                self.state.seek_revision = self.state.get("seek_revision", 0) + 1
                st.rerun()
            if controls.button("Изменить", key=f"edit_{i}"):
                self.state[base + "_editing"] = i
                st.rerun()
            if editing == i:
                with st.container(border=True):
                    key = f"{base}_{i}_speaker"
                    st.selectbox("Говорящий реплики", options, index=options.index(speaker),
                                 format_func=lambda x: names.get(x, "Не определён"),
                                 key=key, on_change=changed, args=(i, "speaker", key))
                    key = f"{base}_{i}_text"
                    st.text_area("Текст реплики", text, key=key, on_change=changed, args=(i, "text", key))
                    if st.button("Готово", key=f"done_{i}"):
                        self.state.pop(base + "_editing", None)
                        st.rerun()

    def source(self, doc):
        try:
            return self.store.source(doc)
        except ERRORS:
            st.warning("Связанная запись недоступна.")
            return None

    def documents(self):
        st.title("Документы")
        docs = {d.id: d for d in self.rag.documents()}
        st.caption("TXT в UTF-8, DOCX или Dialogue JSON · до 8 МиБ. Поиск использует актуальные версии.")
        target = st.selectbox("Документ для обновления", [None, *docs],
                              format_func=lambda k: f"{docs[k].source or docs[k].name} · {k[:8]}"
                              if k else "Новый документ")
        upload = st.file_uploader("Файл документа", type=("txt", "docx", "json"), max_upload_size=8)
        if st.button("Индексировать", type="primary", disabled=upload is None):
            self.audio.queue.check_storage(len(upload.getbuffer()))
            with observe("import"):
                _, outcome = self.rag.put(upload.name, upload.getvalue(), target,
                                          docs[target].version if target else None)
            self.state.notice = {"added": "Документ добавлен.", "updated": "Документ обновлён.",
                                 "duplicate": "Файл уже индексирован."}[outcome]
            st.rerun()
        st.subheader(f"База знаний · {len(docs)}")
        for doc in docs.values():
            with st.expander(f"{doc.source or doc.name} · {doc.version[:10]}"):
                st.caption("Актуальная версия · " + doc.version[:12])
                if doc.aliases:
                    st.text("Подтверждённые форматы: " + ", ".join(doc.aliases))
                if st.checkbox("Показать версии", key="versions_" + doc.id):
                    versions = self.rag.versions(doc.id)
                    version = st.selectbox("Версия для просмотра", versions,
                                           format_func=lambda d: d.version[:12] +
                                           (" · в поиске" if d.version == doc.version else " · архив"),
                                           key="version_" + doc.id)
                    st.code(version.text, language=None, wrap_lines=True)
                if (ref := self.source(doc)) and st.button("Открыть расшифровку", key="ref_" + doc.id):
                    self.go("transcripts", selected_ref=ref, seek=0)
                if st.button("Задать вопрос по документу", key="ask_" + doc.id):
                    self.go("questions", document_scope=doc.id)
                if st.checkbox("Удалить документ и его версии", key="confirm_" + doc.version):
                    if st.button("Подтвердить удаление", key="remove_" + doc.version):
                        with observe("delete"):
                            removed = self.rag.delete(doc.id, doc.version)
                        self.state.notice = "Документ удалён." if removed else "Версия изменилась."
                        st.rerun()


    def questions(self):
        st.title("Вопросы и ответы")
        documents = self.rag.documents()
        docs = {d.id: d for d in documents}
        if not docs:
            st.info("Добавьте документ или расшифровку, чтобы начать поиск.")
            if st.button("Добавить документ"):
                self.go("documents")
            return
        snapshot = self.rag.store.snapshot(documents)
        old_snapshot = self.state.get("offered_snapshot")
        if "document_scope" not in self.state and self.state.get("last_scope"):
            previous = self.state.last_scope
            self.state.update(document_scope=previous[0], meeting=previous[2], speaker=previous[3],
                              limit_time=bool(previous[4]))
            if previous[4]:
                self.state.update(start_time=previous[4][0], end_time=previous[4][1])
        if self.state.get("document_scope") not in docs:
            self.state.pop("document_scope", None)
            self.state.pop("speaker", None)
        with st.expander("Фильтры поиска"):
            target = st.selectbox("Документ", [None, *docs], key="document_scope",
                                  format_func=lambda k: f"{docs[k].source or docs[k].name} · {k[:8]}"
                                  if k else "Все документы")
            doc = docs.get(target)
            version = None
            if doc:
                version = st.selectbox("Версия в поисковом индексе", [doc.version])
                st.caption("Архивные версии доступны для просмотра в разделе «Документы».")
            meetings = sorted({str(d.metadata.get("meeting_id", d.source)) for d in documents if d.source})
            if self.state.get("meeting") not in meetings:
                self.state.pop("meeting", None)
            meeting = st.selectbox("Встреча / источник", [None, *meetings], key="meeting",
                                   format_func=lambda x: x or "Все источники")
            speakers = sorted({b.speaker for b in doc.blocks if b.speaker}) if doc else []
            if self.state.get("speaker") not in speakers:
                self.state.pop("speaker", None)
            speaker = st.selectbox("ID говорящего", [None, *speakers], key="speaker",
                                   format_func=lambda x: x or "Все говорящие", disabled=not speakers)
            interval = None
            if st.checkbox("Ограничить время реплик", key="limit_time"):
                start = st.number_input("Начало, с", min_value=0.0, value=0.0, key="start_time")
                end = st.number_input("Конец, с", min_value=0.0, value=60.0, key="end_time")
                interval = (start, end)
        scope = (target, version, meeting, speaker, interval)
        previous_scope = self.state.get("last_scope")
        self.state.last_scope = scope
        self.state.offered_snapshot = snapshot
        methods = METHODS if self.e5 else ("BM25",)
        # Rotate the form after submitting. A rapid second click must not send
        # a cleared question or reuse consent from the previous form.
        form_id = self.state.get("search_form_id", 0)
        with st.form(f"search_{form_id}"):
            query = st.text_input("Вопрос", max_chars=MAX_QUESTION_LENGTH)
            method = st.selectbox("Метод поиска", methods,
                                  index=methods.index(self.prefs.method) if self.prefs.method in methods else 0)
            top = st.slider("Число результатов", 1, 10, self.prefs.k)
            rebuild = st.checkbox("Переиндексировать E5 перед поиском", disabled=not self.e5)
            provider = st.selectbox("Генерация", PROVIDERS, index=PROVIDERS.index(self.prefs.provider))
            consent = st.checkbox("Разрешаю отправить вопрос и найденные фрагменты в DeepSeek "
                                  "с учётом бюджета", disabled=not self.external)
            submit = st.form_submit_button("Найти", type="primary")
        if not self.external:
            st.caption("DeepSeek не настроен. Поиск и локальная генерация доступны отдельно.")
        if submit:
            self.state.search_form_id = form_id + 1
            if old_snapshot != snapshot or previous_scope != scope:
                self.state.pop("result", None)
                st.warning("Документы или фильтры изменились. Проверьте область поиска и подтвердите запрос заново.")
                return
            if not query.strip():
                st.info("Введите вопрос.")
                return
            if interval and interval[0] >= interval[1]:
                st.warning("Конец интервала должен быть позже начала.")
                return
            if rebuild and method == "BM25":
                st.info("Для переиндексации выберите Dense или Hybrid.")
                return
            if provider == "DeepSeek" and not self.external:
                st.warning("Для DeepSeek нужны отдельный ключ и файл бюджета. Выполняется только поиск.")
                provider = PROVIDERS[0]
            self.state.pop("result", None)

            def retrieved(actual, found):
                if found and actual != "BM25":
                    self.services.e5_checked = True
                self.state.actual_method = actual

            with correlation():
                result = search(self.rag, query, method, top, scope, rebuild, os.environ["RKMMP_RAG_E5"],
                                provider != PROVIDERS[0], "deepseek" if provider == "DeepSeek" else "local",
                                self.prefs.port, consent or provider != "DeepSeek",
                                external=lambda owner, **kw: local_generator(self.store.root, owner, **kw),
                                scoped=True, retrieved=retrieved, expected_snapshot=snapshot)
            self.state.result = (scope, result, query)
            snapshot, hits, answer, _, _ = result
            with self.store.lock:
                try:
                    if self.store.preferences().history:
                        if not self.store.history.record(query, self.state.actual_method, snapshot, hits, answer):
                            self.state.history_warning = "Вопрос или ответ содержит чувствительные данные. История не сохранена."
                except ERRORS:
                    self.state.history_warning = "История не сохранена. Проверьте хранилище."
            st.rerun()
        if "result" not in self.state:
            return
        prev_scope, (snapshot, hits, answer, context, failure), question = self.state.result
        if snapshot != self.rag.store.snapshot(documents) or prev_scope != scope:
            self.state.pop("result")
            return
        self.rag.verify(snapshot)
        st.caption("Запрос · " + self.state.actual_method)
        st.text(question)
        if failure:
            st.warning("Генерация недоступна. " + failure)
        if answer:
            st.subheader({"answered": "Ответ", "partial": "Частичный ответ",
                          "insufficient": "Недостаточно данных", "ambiguous": "Требуется уточнение",
                          "conflicting": "Противоречащие сведения"}[answer.status])
            st.text(answer.text)
            for name, chunk in context.sources.items():
                if chunk in answer.sources:
                    with st.expander(f"Источник {name} · {chunk.name}"):
                        display_source(chunk, name)
            if context.exclusions:
                st.caption(f"Фрагментов вне контекста модели — {len(context.exclusions)}.")
        if not hits:
            st.info("Фрагменты не найдены.")
            return
        st.subheader("Найденные фрагменты")
        for idx, hit in enumerate(hits, 1):
            chunk = hit.chunk
            with st.expander(f"{idx}. {chunk.name} · {chunk.start}–{chunk.end}", expanded=True):
                display_source(chunk, str(idx))
                ref = self.source(docs[chunk.document_id])
                if ref:
                    for block in chunk.blocks:
                        if block.start_seconds is not None and st.button(
                                "К записи · " + timestamp(block.start_seconds), key=f"jump_{idx}_{block.id}"):
                            self.go("transcripts", selected_ref=ref, seek=block.start_seconds)
