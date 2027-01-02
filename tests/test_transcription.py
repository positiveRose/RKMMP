"""Boundary handling with mocked decoder output, not an ML test."""
from types import SimpleNamespace as Item
import sys
from unittest.mock import patch
import wave
import json
import math
import pytest
import soundfile  # Load native NumPy dependencies before patch.dict restores sys.modules.
from config import Settings
from src.transcription import transcribe


def test_bad_word_times_preserve_full_text_and_clip_duration(tmp_path):
    path = tmp_path / 'test.wav'
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b'\x01\x00' * 16000)
    segment = Item(start=0, end=1.2, text=' Полный текст.', words=[
        Item(start=.1, end=.2, word=' Полный', probability=.9),
        Item(start=.5, end=.5, word=' текст.', probability=.9)])
    class FakeModel:
        def __init__(self, *args, **kwargs):
            pass
        def transcribe(self, *args, **kwargs):
            return iter([segment]), Item(language='ru')
    modules = {'ctranslate2': Item(get_supported_compute_types=lambda d: {'int8'}),
               'faster_whisper': Item(WhisperModel=FakeModel)}
    with patch.dict(sys.modules, modules), patch('src.runtime.configure_cuda_dlls'):
        result = transcribe(path, Settings(), 'cpu')
    assert result['segments'][0]['text'] == 'Полный текст.'
    assert result['segments'][0]['end'] == 1
    assert result['segments'][0]['words'] == []


def test_digital_silence_never_invents_text_even_without_vad(tmp_path):
    path = tmp_path / 'silence.wav'
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b'\x00' * 32000)
    with patch('src.runtime.configure_cuda_dlls') as configure:
        result = transcribe(path, Settings(vad_filter=False), 'cuda')
    assert result['segments'] == []
    assert result['device'] == 'not_used'
    assert result['skipped'] == 'digital_silence'
    configure.assert_not_called()


@pytest.fixture
def decode(tmp_path):
    path = tmp_path / 'speech.wav'
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b'\x01\x00' * 16000)
    def run(segments):
        class FakeModel:
            def __init__(self, *args, **kwargs):
                pass
            def transcribe(self, *args, **kwargs):
                assert kwargs['word_timestamps'] is True
                return iter(segments), Item(language='ru')
        modules = {'ctranslate2': Item(get_supported_compute_types=lambda d: {'int8'}),
                   'faster_whisper': Item(WhisperModel=FakeModel)}
        with patch.dict(sys.modules, modules), patch('src.runtime.configure_cuda_dlls'):
            return transcribe(path, Settings(), 'cpu')
    return run


@pytest.mark.parametrize('start,end', [(0, 0), (2, 3), (math.nan, .8), (None, .8), (.8, math.inf)])
def test_invalid_segment_time_keeps_text_without_inventing_time(decode, start, end):
    result = decode([Item(start=start, end=end, text=' Да, макет.', words=[])])
    assert result['segments'] == []
    assert result['unaligned_segments'][0]['text'] == 'Да, макет.'
    assert result['diagnostics'][0]['code'] == 'segment_time_invalid'
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('bad', [(0, 0), (math.nan, .3), (None, .3), (.2, math.inf)])
def test_bad_word_time_preserves_segment_and_raw(decode, bad):
    segment = Item(start=0, end=1, text='Да ага', words=[
        Item(start=0, end=.2, word='Да', probability=.01),
        Item(start=bad[0], end=bad[1], word=' ага', probability=None)])
    result = decode([segment])
    assert result['segments'][0]['text'] == 'Да ага'
    assert result['segments'][0]['words'] == []
    assert len(result['raw_segments'][0]['words']) == 2
    assert result['diagnostics'][0]['code'] == 'word_time_invalid'
    json.dumps(result, allow_nan=False)


def test_incomplete_valid_words_use_full_text(decode):
    segment = Item(start=0, end=1, text='Да ага', words=[Item(start=0, end=.2, word='Да', probability=.9)])
    result = decode([segment])
    assert result['segments'][0]['words'] == []
    assert result['segments'][0]['text'] == 'Да ага'
    assert result['diagnostics'][0]['code'] == 'word_text_mismatch'


def test_short_low_probability_reply_is_kept(decode):
    result = decode([Item(start=.2, end=.22, text='Кто?', words=[
        Item(start=.2, end=.22, word='Кто?', probability=.001)])])
    assert result['segments'][0]['words'][0]['text'] == 'Кто?'
    assert result['segments'][0]['words'][0]['probability'] == .001


def test_empty_generator_and_blank_segment(decode):
    assert decode([])['segments'] == []
    result = decode([Item(start=0, end=1, text=' ', words=[])])
    assert result['segments'] == []
    assert len(result['raw_segments']) == 1


def test_late_decoder_exception_is_not_a_success(decode):
    def output():
        yield Item(start=0, end=.2, text='Да', words=[])
        raise RuntimeError('decoder failed')
    with pytest.raises(RuntimeError, match='decoder failed'):
        decode(output())


@pytest.mark.parametrize("second", [(.2, .5), (.1, .9)])
def test_bad_word_order_preserves_complete_asr_text(decode, second):
    source = Item(start=0, end=1, text="Да да", words=[
        Item(start=.1, end=.9, word="Да", probability=.8),
        Item(start=second[0], end=second[1], word=" да", probability=.7)])
    result = decode([source])
    assert result["segments"][0]["text"] == "Да да"
    assert result["segments"][0]["words"] == []
    assert result["diagnostics"][0]["code"] == "word_order_invalid"
    assert len(result["raw_segments"][0]["words"]) == 2

def test_automatic_language_on_digital_silence(tmp_path):
    import soundfile as sf
    from config import Settings
    from src.transcription import transcribe

    path = tmp_path / "silence.wav"
    sf.write(path, [0.0] * 16000, 16000)
    result = transcribe(path, Settings(language=None), "cpu")
    assert result["language"] == "und" and result["skipped"] == "digital_silence"
    assert result["segments"] == []
