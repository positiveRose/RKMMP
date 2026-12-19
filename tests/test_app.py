from streamlit.testing.v1 import AppTest
from pathlib import Path


def test_application_starts():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'app.py').run(timeout=30)
    assert not app.exception
    assert app.title[0].value == 'Распознавание речевых диалогов'
    assert len(app.tabs) == 2
    assert app.button[0].disabled


def test_results_can_save_new_exports(tmp_path, monkeypatch):
    import config
    from src.models import Dialogue, AlignedSegment
    monkeypatch.setattr(config, 'ROOT', tmp_path)
    dialogue = Dialogue('диалог.wav', 'ru', 2, '2026-11-11', {'SPEAKER_00': 'Говорящий 1'},
                        [AlignedSegment(0, 1, 'SPEAKER_00', 'Привет.')])
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'app.py')
    app.session_state['dialogue'] = dialogue.to_dict()
    app.session_state['revision'] = 'test'
    app.run(timeout=30)
    assert not app.exception
    app.button[1].click().run(timeout=30)
    assert not app.exception
    paths = app.session_state['paths']
    assert set(paths) == {'docx', 'txt', 'json'}
    assert all(Path(p).is_file() for p in paths.values())


def test_unaligned_asr_is_visible_without_false_no_speech():
    from src.models import Dialogue
    dialogue = Dialogue('test.wav', 'ru', 1, '2026-11-19', {}, [], metadata={
        'unaligned_asr': [{'text': 'Да, макет.'}],
        'alignment_diagnostics': [{'code': 'segment_time_invalid'}],
        'possible_speech_without_asr': [{'start': 0, 'end': 1, 'speaker': 'a'}]})
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'app.py')
    app.session_state['dialogue'] = dialogue.to_dict()
    app.session_state['revision'] = 'unaligned'
    app.run(timeout=30)
    assert not app.exception
    assert any('Да, макет.' in item.value for item in app.markdown)
    assert not any(item.value == 'Речь не распознана.' for item in app.info)
    assert any('без пригодных временных меток' in item.value for item in app.warning)
