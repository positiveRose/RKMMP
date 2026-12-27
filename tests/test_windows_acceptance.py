"""Functional flow through both Streamlit entry points, with simulated model output."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from threading import Thread

import pytest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.access import Access
from src.audio_jobs import AudioQueue
from src.document_export import export_documents
from src.job_worker import Worker
from src.models import AlignedSegment, Dialogue
from src.workspaces import AudioWorkspace, RagWorkspace

ROOT=Path(__file__).resolve().parents[1]


def named(widgets,label):
    return next(widget for widget in widgets if widget.label.startswith(label))


@pytest.fixture
def local_generator():
    state={"prompts":[],"fail":False}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_):
            pass

        def respond(self,value,status=200):
            data=json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.respond({"default_generation_settings":{"n_ctx":4096},"total_slots":1})

        def do_POST(self):
            value=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path=="/apply-template":
                state["prompts"].append(value["messages"])
                self.respond({"prompt":"fixture context <think></think>"})
            elif self.path=="/tokenize":
                self.respond({"tokens":[1,2,3]})
            elif state["fail"]:
                self.respond({"error":"synthetic upstream failure"},503)
            else:
                reply=json.dumps({"status":"answered","answer":"Calibration confirmed [S1].","source_ids":["S1"]})
                self.respond({"content":reply,"truncated":False,"tokens_evaluated":3,
                              "tokens_predicted":12,"stop_type":"eos"})

    server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
    thread=Thread(target=server.serve_forever)
    thread.start()
    try:
        yield server.server_port,state
    finally:
        server.shutdown()
        thread.join(4)
        server.server_close()


def test_fixture_upload_queue_reopen_export_and_rag_import(ui_auth, monkeypatch, local_generator):
    accounts,identity,current=ui_auth
    queue=AudioQueue(accounts)
    queue.initialize()
    monkeypatch.delenv("RKMMP_RAG_E5",raising=False)
    monkeypatch.setenv("RKMMP_RAG_PROVIDER","local")
    port,recorder=local_generator
    monkeypatch.setenv("RKMMP_RAG_LLM_PORT",str(port))
    audio=AppTest.from_file(ROOT/"app.py").run()
    audio.file_uploader[0].upload("fixture.wav",b"fixture input","audio/wav")
    audio.run()
    named(audio.button,"Начать обработку").click().run()
    assert not audio.exception and len(queue.list(identity("alpha")))==1
    (accepted,)=queue.list(identity("alpha"))
    assert accepted.status=="queued"

    def simulate_models(*args,execution,output_dir,**kwargs):
        dialogue=Dialogue("fixture.wav","ru",3,"fixture",{"S":"Test speaker"},
                          [AlignedSegment(1,2,"S","Calibration marker alpha")])
        execution.export(lambda:export_documents(dialogue,output_dir))

    assert Worker(queue,processor=simulate_models).run_one()
    assert queue.get(identity("alpha"),accepted.id).status=="completed"
    reopened=AppTest.from_file(ROOT/"app.py").run()
    named(reopened.button,"Открыть").click().run()
    assert not reopened.exception
    named(reopened.button,"Подготовить TXT").click().run()
    assert len(reopened.get("iframe"))==1
    owner=Access(accounts,identity("alpha"))
    workspace=AudioWorkspace(owner)
    data=workspace.read(accepted.id,"json")
    assert json.loads(data)["segments"][0]["start"]==1

    rag=AppTest.from_file(ROOT/"rag_app.py").run()
    rag.file_uploader[0].upload("transcript.json",data,"application/json")
    named(rag.button,"Индексировать").click().run()
    named(rag.text_input,"Вопрос").input("calibration")
    named(rag.button,"Найти").click().run()
    assert any("Calibration marker alpha" in item.value for item in rag.code)
    assert any("1.000–2.000" in item.value for item in rag.text)
    named(rag.checkbox,"Сгенерировать").check()
    named(rag.button,"Найти").click().run()
    assert any("Calibration confirmed [S1]" in item.value for item in rag.text)
    assert "Calibration marker alpha" in json.dumps(recorder["prompts"],ensure_ascii=False)
    recorder["fail"]=True
    named(rag.button,"Найти").click().run()
    assert rag.error and any("Calibration marker alpha" in item.value for item in rag.code)
    current["identity"]=identity("beta")
    rag.run()
    reopened.run()
    assert not rag.code and not reopened.get("iframe")
    assert queue.list(identity("beta"))==[]
    assert RagWorkspace(Access(accounts,identity("beta"))).documents()==()
    rag.file_uploader[0].upload("beta.txt",b"calibration marker beta","text/plain")
    named(rag.button,"Индексировать").click().run()
    named(rag.text_input,"Вопрос").input("calibration")
    named(rag.button,"Найти").click().run()
    assert all("Calibration marker alpha" not in item.value for item in rag.code)
    assert any("calibration marker beta" in item.value for item in rag.code)
