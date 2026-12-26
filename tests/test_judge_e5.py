import sys
from types import SimpleNamespace

import pytest

from rag_study import deepseek_judge
from rag_study.deepseek_experiment import runtime_manifest, runtime_matches
from rag_study.deepseek_resume_runtime import BEFORE, PLANS


@pytest.fixture
def worker_script(monkeypatch):
    monkeypatch.setitem(sys.modules, "ragas.embeddings.base", SimpleNamespace(BaseRagasEmbedding=object))
    launch = deepseek_judge.Popen
    children = []

    def install(script):
        def start(command, **kwargs):
            assert command[-1] == "--ready"
            assert "DEEPSEEK_API_KEY" not in kwargs["env"]
            assert kwargs["env"]["RKMMP_RAG_E5"] == str(deepseek_judge.E5_PATH)
            worker = launch([sys.executable, "-I", "-B", "-X", "utf8", "-c", script], **kwargs)
            children.append(worker)
            return worker

        monkeypatch.setattr(deepseek_judge, "Popen", start)
        return children

    return install


def test_e5_waits_for_model_before_starting_request_deadline(monkeypatch, worker_script):
    monkeypatch.setattr(deepseek_judge, "E5_TIMEOUT", 3)
    children = worker_script("""
import json
import sys
import time

time.sleep(1.7)
print(json.dumps({"status": "ready"}), flush=True)
assert json.loads(sys.stdin.readline()) == ["Алёна Ёлкина"]
time.sleep(1.7)
print(json.dumps({"vectors": [[1.0] * 384]}), flush=True)
""")
    with deepseek_judge.local_e5() as embeddings:
        assert embeddings.embed_text("Алёна Ёлкина") == [1.0] * 384
    assert children[0].returncode == 0


def test_e5_startup_exit_reports_original_error_stderr_and_exit_code(worker_script):
    worker_script("""
import sys
import traceback

try:
    raise FileNotFoundError("test model file")
except FileNotFoundError:
    traceback.print_exc()
    sys.exit(23)
""")
    with pytest.raises(deepseek_judge.E5IPCError) as error, deepseek_judge.local_e5():
        pytest.fail("A failed worker must never yield an embedding adapter")
    assert isinstance(error.value.__cause__, EOFError)
    assert "итоговый код=23" in str(error.value)
    assert "Traceback" in str(error.value)
    assert "FileNotFoundError: test model file" in str(error.value)


@pytest.mark.parametrize("ready", [False, True])
def test_e5_deadlines_report_protocol_stage(monkeypatch, worker_script, ready):
    monkeypatch.setattr(deepseek_judge, "E5_TIMEOUT", 1)
    startup = 'print(\'{"status":"ready"}\', flush=True)\n' if ready else ""
    children = worker_script("import sys\n" + startup + "sys.stdin.read()\n")
    stage = "ожидание эмбеддингов" if ready else "запуск и загрузка модели"
    with pytest.raises(deepseek_judge.E5IPCError, match=stage) as error, deepseek_judge.local_e5() as embeddings:
        embeddings.embed_text("test")
    assert "нет сообщения" in str(error.value)
    assert children[0].returncode == 0


@pytest.mark.parametrize(("reply", "diagnostic"), [
    ("raise SystemExit(17)", "итоговый код=17"),
    ("print('not JSON', flush=True)", "ожидание эмбеддингов"),
    ("print(json.dumps({'vectors': [[1.0]]}), flush=True)", "некорректные векторы"),
    ("print(json.dumps({'vectors': ['bad']}), flush=True)", "некорректные векторы"),
    ("print(json.dumps({'vectors': [[True] * 384]}), flush=True)", "некорректные векторы"),
    ("print(json.dumps({'error': 'sample worker failure'}), flush=True)", "ошибка worker"),
])
def test_e5_bad_reply_stops_transport(worker_script, reply, diagnostic):
    worker_script('import json, sys\nprint(\'{"status":"ready"}\', flush=True)\nsys.stdin.readline()\n' + reply)
    with pytest.raises(deepseek_judge.E5IPCError, match=diagnostic), deepseek_judge.local_e5() as embeddings:
        embeddings.embed_text("test")


def test_only_pinned_runtime_can_judge_existing_plans(monkeypatch):
    from rag_study import deepseek_resume_runtime as compatibility

    current = runtime_manifest()
    path = "rag_study/judge_embeddings.py"
    previous = {path: "synthetic-before"}
    monkeypatch.setattr(compatibility, "PLANS", {"synthetic-plan"})
    monkeypatch.setattr(compatibility, "BEFORE", previous)
    monkeypatch.setattr(compatibility, "AFTER", {path: current["source_sha256"][path]})
    frozen = current | {"source_sha256": current["source_sha256"] | previous}
    plan = {"experiment_id": "synthetic-plan", "runtime": frozen}
    assert runtime_matches(plan, judge_only=True)
    assert not runtime_matches(plan, judge_only=False)
    altered = frozen | {"source_sha256": frozen["source_sha256"] | {"rag_study/run_e5.py": "changed"}}
    assert not runtime_matches(plan | {"runtime": altered}, judge_only=True)
    assert not runtime_matches(plan | {"experiment_id": "unregistered"}, judge_only=True)
