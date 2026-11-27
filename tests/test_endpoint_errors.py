"""The endpoint's errors (session 9 of the Lodestar plan): NLP25 unknown models, NLP23+INF17
status codes, NLP11 what a failure record holds. The model and MongoDB are replaced."""

import importlib
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app"
GOOD_ANSWER = "area:\n  type: bbox\nentities:\n  - id: 0\n    type: nwr\n    name: cafe\n"


@pytest.fixture
def service(monkeypatch, tmp_path):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("invented prompt")
    for name, value in {"PROMPT_FILE": str(prompt), "LLMHUB_MODEL": "invented-model",
                        "LLMHUB_ENDPOINT": "http://127.0.0.1:9/v1", "LLMHUB_KEY": "invented-key",
                        "MONGO_URI": "mongodb://127.0.0.1:9/?serverSelectionTimeoutMS=100",
                        "MONGO_DB_NAME": "invented", "MONGO_COLLECTION_NAME": "invented",
                        "MAX_RETRIES": "2"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(APP))
    for name in ("main", "llmhub_inference", "imr_check", "adopt_generation"):
        sys.modules.pop(name, None)
    main = importlib.import_module("main")
    llmhub = importlib.import_module("llmhub_inference")
    adopt = importlib.import_module("adopt_generation")
    logged, sent = [], []

    async def log(document):
        logged.append(document)

    async def no_wait(seconds):
        return None

    async def search(word):
        return [{"imr": [{"or": [{"key": "amenity", "operator": "=", "value": word}]}]}]

    monkeypatch.setattr(main, "log_to_mongodb", log)
    monkeypatch.setattr(main.asyncio, "sleep", no_wait)
    monkeypatch.setattr(adopt, "search_osm_tag", search)
    from fastapi.testclient import TestClient

    def call(answer=GOOD_ANSWER, model="llmhub", error=None):
        async def query(sentence, environment):
            sent.append(sentence)
            if error is not None:
                raise error
            return llmhub.LLMHubResponse(content=answer)

        monkeypatch.setattr(llmhub, "query", query)
        response = TestClient(main.app).post("/transform-sentence-to-imr", json={
            "sentence": "Cafes in Bonn", "model": model, "username": "test", "environment": "test"})
        return response, sent, logged

    yield call, main, adopt, monkeypatch
    for name in ("main", "llmhub_inference", "imr_check", "adopt_generation"):
        sys.modules.pop(name, None)


# NLP25: the T5, Llama and SageMaker paths are gone; an unknown model is answered at once.

@pytest.mark.parametrize("model", ["t5", "llama", "sagemaker", "invented"])
def test_an_unknown_model_is_a_400_without_retries(service, model):
    call, *_ = service
    response, sent, logged = call(model=model)
    assert response.status_code == 400
    assert response.json()["errorType"] == "unknownModel"
    assert sent == []


def test_the_hub_model_still_answers(service):
    call, *_ = service
    response, sent, logged = call()
    assert response.status_code == 200 and response.json()["imr"]["nodes"][0]["name"] == "cafe"
