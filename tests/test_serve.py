"""Start the real server on a free port and call it the way SageMaker does."""

import json
import tarfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

import serve
import train
from conftest import ROOT


@pytest.fixture(scope="module")
def url(tmp_path_factory):
    import joblib
    folder = tmp_path_factory.mktemp("model")
    with tarfile.open(train.train(ROOT / "data/requests.csv", folder, "v-test", 8)) as archive:
        archive.extractall(folder, filter="data")
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
    server.model, server.version = joblib.load(folder / "model.joblib"), "v-test"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def post(url, body):
    request = urllib.request.Request(url + "/invocations", body, {"Content-Type": "application/json"})  # noqa: S310
    try:
        with urllib.request.urlopen(request, timeout=10) as reply:  # noqa: S310
            return reply.status, json.loads(reply.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_health(url):
    assert urllib.request.urlopen(url + "/ping", timeout=10).status == 200  # noqa: S310


def test_prediction_names_the_model_version(url):
    status, body = post(url, b'{"text": "The invoice amount is wrong."}')
    assert status == 200 and body["modelVersion"] == "v-test"
    assert body["team"] == max(body["scores"], key=body["scores"].get)
    assert abs(sum(body["scores"].values()) - 1) < 0.01


@pytest.mark.parametrize("body", [b"", b"nope", b"[]", b"{}", b'{"text": 5}', b'{"text": "  "}',
                                  b'{"text": "' + b"x" * 4001 + b'"}', b"x" * 16_001])
def test_bad_input_gets_a_400(url, body):
    status, reply = post(url, body)
    assert status == 400 and "error" in reply
