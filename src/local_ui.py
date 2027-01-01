"""One Streamlit navigation tree for the local audio and knowledge workspaces."""
from importlib.util import find_spec
import os
from pathlib import Path
import sqlite3
import stat

import streamlit as st

from config import Settings
from src.access import private_path, private_sqlite
from src.audio_jobs import ACTIVE, JobRejected
from src.audio_processor import SUPPORTED, ffmpeg_path
from src.document_export import timestamp
from src.health import queue_metrics, readiness
from src.local_store import METHODS, MODELS, PROVIDERS, Preferences, TimelineMismatch
from src.local_diagnostics import packages, probe, resources, storage
from src.observability import correlation, error_type, observe
from src.rag.answers import AnswerGenerator
from src.rag.deepseek import DeepSeek, DeepSeekBackend
from src.rag.store import IndexChanged
from src.rag.embeddings import REVISION
from src.rag.external_budget import Ledger, Policy
from src.ui_audio import player
from src.local_editor import version_labels, edit, current_segments, _page
from src.local_preview import Upload, listen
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
[data-testid="stSliderThumbValue"], [data-testid="stSliderThumbValue"] p {color:inherit !important}
[data-testid="stTab"][aria-selected="true"], [data-testid="stTab"][aria-selected="true"] p {color:inherit !important; font-weight:650}
@media (min-height: 480px) {
  [data-testid="stLayoutWrapper"]:has(> .st-key-recording_player) {
    position: sticky; top: 3.75rem; z-index: 3; background: var(--background-color);
    max-height: 32vh; overflow-y: auto;
  }
  [data-testid="stMain"]:has(.st-key-recording_player) {scroll-padding-top: calc(3.75rem + 32vh)}
}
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
    def checked_file(name, maximum):
        path = private_path(root / name)
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > maximum:
            raise ValueError("Недопустимый файл внешней настройки")
        if os.name != "nt" and (info.st_uid != os.getuid() or info.st_mode & 0o077):
            raise ValueError("Недостаточная защита внешней настройки")
        return path

    def read_key():
        with checked_file("deepseek.key", 4096).open("rb") as stream:
            value = stream.read(4097)
        if len(value) > 4096:
            raise ValueError("Слишком большой файл ключа")
        return value.decode("ascii")

    def read_policy():
        return Policy.from_file(checked_file("deepseek-policy.json", 16384))

    policy = read_policy()

    def verify():
        authorize()
        if read_policy() != policy:
            raise ValueError("Настройки бюджета изменились. Подтвердите новый запрос.")

    ledger = Ledger(private_sqlite(root / "deepseek.sqlite"), policy)
    client = DeepSeek(ledger, key_provider=read_key,
                      connect_timeout=10, timeout=60, deadline=75)
    return AnswerGenerator(DeepSeekBackend(client, "streamlit-grounded-v1:" + owner, authorize=verify),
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
        try:
            self.external = all(private_path(self.store.root / name).is_file()
                                for name in ("deepseek.key", "deepseek-policy.json"))
        except OSError:
            self.external = False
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
            self.state.pop("seek_index", None)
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
                left.caption(STATUS[job.status])
                with left.expander("Сведения о задании"):
                    st.text(job.id)
                if job.status in ("failed", "cancelled") and job.manual_retries:
                    right.caption("Повтор уже использован.")
                if job.status in ACTIVE:
                    left.progress(job.progress, text=STAGE.get(job.stage, "Ожидание"))
                    if right.button("Отменить", key="cancel_" + job.id):
                        self.audio.queue.cancel(self.store.access.identity, job.id)
                        st.rerun()
                elif job.status == "failed":
                    left.warning(f"Причина: {job.error}. Попыток: {job.attempts}.")
                    if not job.manual_retries and right.button("Повторить", key="retry_" + job.id):
                        self.audio.queue.retry(self.store.access.identity, job.id)
                        st.rerun()
                elif job.status == "cancelled" and not job.manual_retries and right.button(
                        "Повторить отменённое", key="retry_" + job.id):
                    self.audio.queue.retry(self.store.access.identity, job.id)
                    st.rerun()
                elif job.status == "completed" and right.button("Открыть", key="open_" + job.id):
                    self.go("transcripts", selected_ref=job.id, seek=0)

    @staticmethod
    def page_number(total, label, key=None):
        return _page(total, label, key or "page_" + label)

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
        filters = self.sound_options(uploaded)
        with st.expander("Параметры распознавания"):
            language = st.selectbox("Язык записи", ["ru", "en", "de", "fr", "es", "uk", "auto"],
                                    format_func=lambda value: {"ru": "Русский", "en": "Английский", "de": "Немецкий",
                                                              "fr": "Французский", "es": "Испанский", "uk": "Украинский",
                                                              "auto": "Определить автоматически"}[value])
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
        if st.button("Начать обработку", type="primary", disabled=uploaded is None or bool(missing) or filters is None):
            with correlation() as op, observe("audio_upload"):
                job = self.audio.enqueue(uploaded.name, uploaded.getbuffer(),
                                         Settings(model=model, device=device, num_speakers=count or None,
                                                  language=None if language == "auto" else language, **filters,
                                                  beam_size=beam, vad_filter=vad,
                                                  condition_on_previous_text=context), correlation_id=op)
            current = self.audio.queue.get(self.store.access.identity, job)
            status = current.status
            self.state.notice = {"cancelled": "Задание отменено. Для запуска выберите «Повторить отменённое».",
                                 "failed": "Предыдущая попытка завершилась ошибкой. Выберите «Повторить».",
                                 "completed": "Запись уже обработана. Откройте результат в очереди."}.get(
                                     status, "Задание принято.")
            if status in ("failed", "cancelled") and current.manual_retries:
                self.state.notice = STATUS[status] + ". Повтор уже использован."
            st.rerun()
        st.subheader("Очередь")
        if st.button("Обновить состояния"):
            st.rerun()
        self.jobs()

    def sound_options(self, uploaded):
        from src.local_session import COOKIE

        def reset():
            for key in ("noise", "normalize", "hum", "use_filtered", "preview_start"):
                self.state.pop(key, None)

        with st.expander("Улучшение качества звука"):
            levels = {0: "Выключено", 6: "Слабое", 12: "Среднее", 18: "Сильное"}
            noise = st.selectbox("Шумоподавление", levels, format_func=levels.get, key="noise",
                                 help="Уменьшает фоновый шум. Сильная обработка может изменить звучание речи.")
            normalize = st.checkbox("Нормализовать громкость", key="normalize",
                                    help="Выравнивает общий уровень записи с ограничением усиления и пиков.")
            hum = st.checkbox("Уменьшить низкочастотный гул", key="hum",
                              help="Ослабляет частоты ниже 80 Гц.")
            enabled = bool(noise or normalize or hum)
            if noise == 18:
                st.warning("Сильная обработка может изменить звучание речи. Сравните фрагменты.")
            start = st.number_input("Начало фрагмента, с", min_value=0., max_value=float(self.audio.queue.limits.duration),
                                    step=1., format="%.3f", key="preview_start")
            st.caption("Первые 15 секунд от выбранной позиции. Оригинал сохраняется без изменений.")
            identity = (uploaded.file_id, noise, normalize, hum, start) if uploaded else None
            if identity != self.state.get("sound_identity"):
                self.services.session.downloads.discard(self.state.pop("sound_download", None))
                previous = self.state.get("sound_identity")
                if not identity or not previous or identity[:-1] != previous[:-1]:
                    self.state.pop("use_filtered", None)
                for key in ("sound_preview", "sound_upload"):
                    self.state.pop(key, None)
                self.state.sound_identity = identity
            from src.audio_enhancement import Enhancement, filters_available
            options = Enhancement(noise, normalize, hum)
            try:
                executable = Path(ffmpeg_path()).is_file()
            except (OSError, RuntimeError):
                executable = False
            available = executable and filters_available(options)
            buttons = st.columns(3)
            preview = buttons[0].button("Прослушать фрагмент", disabled=not uploaded or not available)
            download = buttons[1].button("Подготовить WAV", disabled=not uploaded or not enabled or not available)
            buttons[2].button("Сбросить настройки", on_click=reset)
            if not executable:
                st.warning("FFmpeg не найден. Установите imageio-ffmpeg или добавьте FFmpeg в PATH.")
                return None
            if not available:
                st.warning("В этой сборке FFmpeg недоступны выбранные фильтры. Отключите их или выберите другую сборку.")
                return None
            if preview or download:
                upload = Upload(Path(uploaded.name).suffix.lower(), uploaded.getvalue(), options)
                if preview:
                    self.state.pop("sound_preview", None)
                    try:
                        with st.spinner("Подготовка фрагмента…"):
                            self.state.sound_preview = listen(self.store, upload, start)
                    except (OSError, ValueError, RuntimeError, ImportError, sqlite3.Error):
                        st.warning("Не удалось прочитать запись. Проверьте формат, длительность и начало фрагмента.")
                if download:
                    gate = self.services.session
                    gate.downloads.discard(self.state.pop("sound_download", None))
                    self.state.sound_upload = upload
                    self.state.sound_download = gate.downloads.register(gate, st.context.cookies.get(COOKIE), upload)
            if result := self.state.get("sound_preview"):
                info, level, original, processed = result
                st.caption(f"{timestamp(level.duration)} · {info.sample_rate} Гц · Каналов: {info.channels}")
                if level.quiet:
                    st.warning("Запись тихая. Попробуйте нормализацию громкости.")
                if level.clipping:
                    st.warning("Есть пики на пределе диапазона. Возможно искажение звука.")
                from src.local_preview import preview_players
                preview_players(original, processed)
            if key := self.state.get("sound_download"):
                st.html(f'<a href="/_local/download/{key}" download="cleaned.wav">Скачать очищенный WAV целиком</a>')
                st.caption("Ссылка действует две минуты для одного скачивания. Для повтора подготовьте WAV заново.")
            use = st.checkbox("Использовать очищенную запись для расшифровки", disabled=not enabled,
                              key="use_filtered")
            st.info("Для распознавания и разделения голосов используется " + ("очищенная запись." if use else "оригинал."))
            return dict(noise_reduction=noise, normalize_volume=normalize, remove_hum=hum) if use else {}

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
                        st.caption(f"{doc.source or doc.name} · "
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
        labels = version_labels(self.store, [*choices, ref] if ref else choices)
        selected = st.selectbox("Сохранённые результаты", choices,
                                index=choices.index(ref) if ref in choices else 0, key="selected_version",
                                format_func=labels.__getitem__)
        if st.button("Открыть результат"):
            self.state.update(selected_ref=selected, seek=0, seek_index=None)
            self.state.seek_revision = self.state.get("seek_revision", 0) + 1
            st.rerun()
        if not ref:
            return
        if selected != ref:
            st.info("Чтобы перейти к выбранной версии, нажмите «Открыть результат».")
        data = self.audio.result(ref)
        if selected != ref:
            st.text(labels[ref])
        st.caption(f"{timestamp(data.duration)} · Говорящих: {len(data.speakers)} · "
                   f"{data.metadata.get('transcription_device', '—')}")
        with st.expander("Дополнительные сведения"):
            st.text(f"Технический идентификатор версии: {ref}")
            if settings := data.metadata.get("enhancement"):
                st.text("Расшифрована очищенная запись · WAV, 16 кГц, моно")
                st.text(f"Шумоподавление: {settings['noise_reduction']} дБ · "
                        f"Нормализация: {'да' if settings['normalize_volume'] else 'нет'} · "
                        f"Фильтр гула: {'да' if settings['remove_hum'] else 'нет'}")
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
        except TimelineMismatch:
            source = None
            st.warning("Временная шкала этой версии видео не подтверждена. Для точных переходов обработайте видео заново.")
        except ERRORS:
            source = None
        position = None
        if source:
            start = self.state.get("seek", 0)
            job = self.store.job(ref, data)
            cleaned = bool(data.metadata.get("enhancement"))
            waves = {}
            if (source.suffix == ".wav" or cleaned) and st.checkbox(
                    "Показать звуковую волну", key="show_wave_" + job.id,
                    help="Пиковые уровни WAV. Нажмите на волну для перехода к нужному времени."):
                if self.state.get("wave_job") != job.id:
                    self.state.pop("wave_data", None)
                try:
                    if "wave_data" not in self.state:
                        self.state.wave_data = self.services.session.waveforms(job.id, cleaned=cleaned)
                        self.state.wave_job = job.id
                    waves = self.state.wave_data
                    if source.suffix == ".wav" and "recording" not in waves:
                        st.info("Волна оригинала доступна для WAV с одним или двумя каналами до 48 кГц.")
                except ERRORS:
                    st.info("Волна доступна для WAV с одним или двумя каналами до 48 кГц.")
            else:
                self.state.pop("wave_data", None)
            with st.container(key="recording_player"):
                position = player(job.id, start, self.state.get("seek_revision", 0), source.suffix == ".mp4",
                                  cleaned=cleaned, index=self.state.get("seek_index"), waves=waves,
                                  segments=current_segments(self.store, ref, data,
                                                            session_draft=self.state.get("draft_" + ref)), ref=ref)
        else:
            st.info("Исходная запись недоступна. Текст и экспорт сохранены.")
        edit(self, ref, data, source is not None, position=position)

    def source(self, doc):
        try:
            return self.store.source(doc)
        except ERRORS:
            st.warning("Связанная запись недоступна.")
            return None

    @staticmethod
    def document_labels(docs):
        return {key: f"{i}. {doc.source or doc.name}" for i, (key, doc) in enumerate(docs.items(), 1)}

    def documents(self):
        st.title("Документы")
        documents, archive = self.rag.document_view()
        docs = {d.id: d for d in documents}
        st.caption("TXT в UTF-8, DOCX или Dialogue JSON · до 8 МиБ. Поиск использует актуальные версии.")
        labels = self.document_labels(docs)
        offered = self.state.get("offered_documents")
        snapshot = self.rag.store.snapshot(tuple(docs.values()))
        self.state.offered_documents = snapshot
        offered_archive = self.state.get("offered_archive")
        self.state.offered_archive = archive
        stale = offered is not None and (offered != snapshot or offered_archive != archive)
        if stale:
            # A different document can have the same visible label in a second tab.
            self.state.update_target = ""
            self.state.document_update_conflict = True
        conflict = self.state.get("document_update_conflict", False)
        if conflict:
            st.warning("База знаний изменилась. Проверьте список и выберите документ заново.")
            if st.button("Подтвердить список документов") and not stale:
                self.state.pop("document_update_conflict")
                st.rerun()
        target = st.selectbox("Документ для обновления", ["", *docs], key="update_target",
                              format_func=lambda k: labels[k] if k else "Новый документ") or None
        upload = st.file_uploader("Файл документа", type=("txt", "docx", "json"), max_upload_size=8)
        if st.button("Индексировать", type="primary", disabled=upload is None) and not conflict:
            self.audio.queue.check_storage(len(upload.getbuffer()))
            try:
                with observe("import"):
                    indexed, outcome = self.rag.put(upload.name, upload.getvalue(), target,
                                              docs[target].version if target else None,
                                              expected_snapshot=snapshot, expected_archive=archive)
            except IndexChanged:
                self.state.document_update_conflict = True
                st.rerun()
            # Track only this write, never an intervening change from another tab.
            current = dict(snapshot)
            self.state.offered_archive = archive + 1
            current[indexed.id] = indexed.version
            self.state.offered_documents = sorted(current.items())
            self.state.notice = {"added": "Документ добавлен.", "updated": "Документ обновлён.",
                                 "duplicate": "Файл уже индексирован."}[outcome]
            st.rerun()
        st.subheader(f"База знаний · {len(docs)}")
        for doc in docs.values():
            with st.expander(labels[doc.id]):
                st.caption("Актуальная версия")
                if st.checkbox("Технические сведения", key="details_" + doc.id):
                    st.text(f"Документ {doc.id} · Версия {doc.version}")
                if doc.aliases:
                    st.text("Подтверждённые форматы: " + ", ".join(doc.aliases))
                if st.checkbox("Показать версии", key="versions_" + doc.id):
                    versions = self.rag.versions(doc.id)
                    titles = {d.version: "Актуальная · в поиске" if d.version == doc.version
                              else f"Архивная версия {i}" for i, d in enumerate(versions)}
                    version = st.selectbox("Версия для просмотра", versions,
                                           format_func=lambda d: titles[d.version],
                                           key="version_" + doc.id)
                    st.code(version.text, language=None, wrap_lines=True)
                if (ref := self.source(doc)) and st.button("Открыть расшифровку", key="ref_" + doc.id):
                    self.go("transcripts", selected_ref=ref, seek=0)
                if st.button("Задать вопрос по документу", key="ask_" + doc.id):
                    self.go("questions", document_scope=doc.id)
                confirm = "confirm_" + doc.version
                if stale or conflict:
                    self.state[confirm] = False
                if st.checkbox("Удалить документ и его версии", key=confirm, disabled=conflict):
                    if st.button("Подтвердить удаление", key="remove_" + doc.version):
                        try:
                            with observe("delete"):
                                removed = self.rag.delete(doc.id, doc.version, expected_archive=archive)
                        except IndexChanged:
                            self.state.document_update_conflict = True
                            st.rerun()
                        if removed:
                            self.state.offered_documents = [row for row in snapshot if row[0] != doc.id]
                            self.state.offered_archive = archive + 1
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
            labels = self.document_labels(docs)
            target = st.selectbox("Документ", [None, *docs], key="document_scope",
                                  format_func=lambda k: labels[k]
                                  if k else "Все документы")
            doc = docs.get(target)
            version = None
            if doc:
                version = doc.version
                st.caption("В поиске актуальная версия документа.")
                st.caption("Архивные версии доступны для просмотра в разделе «Документы».")
            meetings = sorted({str(d.metadata.get("meeting_id", d.source)) for d in documents if d.source})
            if self.state.get("meeting") not in meetings:
                self.state.pop("meeting", None)
            meeting = st.selectbox("Встреча / источник", [None, *meetings], key="meeting",
                                   format_func=lambda x: f"Источник · {x}" if x else "Все источники")
            speaker_scope = (target, version)
            if self.state.get("speaker_scope", speaker_scope) != speaker_scope:
                self.state.pop("speaker", None)
            self.state.speaker_scope = speaker_scope
            speakers = sorted({b.speaker for b in doc.blocks if b.speaker}) if doc else []
            if self.state.get("speaker") not in speakers:
                self.state.pop("speaker", None)
            names = {b.speaker: b.speaker_name for b in doc.blocks if b.speaker_name} if doc else {}
            names["UNKNOWN"] = "Не определён"
            for i, value in enumerate(speakers, 1):
                names[value] = f"{i}. {names.get(value, 'Говорящий')}"
            speaker = st.selectbox("Говорящий", [None, *speakers], key="speaker",
                                   format_func=lambda x: names.get(x, x) if x else "Все говорящие",
                                   disabled=not speakers)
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
                        display_source(chunk, name, compact=True)
            if context.exclusions:
                st.caption(f"Фрагментов вне контекста модели — {len(context.exclusions)}.")
        if not hits:
            st.info("Фрагменты не найдены.")
            return
        st.subheader("Найденные фрагменты")
        for idx, hit in enumerate(hits, 1):
            chunk = hit.chunk
            with st.expander(f"{idx}. {chunk.name} · {chunk.start}–{chunk.end}", expanded=True):
                display_source(chunk, str(idx), compact=True)
                ref = self.source(docs[chunk.document_id])
                if ref:
                    for block in chunk.blocks:
                        if block.start_seconds is not None and st.button(
                                "К записи · " + timestamp(block.start_seconds), key=f"jump_{idx}_{block.id}"):
                            self.go("transcripts", selected_ref=ref, seek=block.start_seconds)
