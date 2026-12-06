import importlib
import io
import os

import cv2
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

from tests.conftest import FakePredictor, synthetic_fundus


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DR_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("DR_REFERENCE_DIR", str(tmp_path / "does-not-exist"))
    monkeypatch.setenv("DR_SKIP_MODEL_WARMUP", "1")
    monkeypatch.delenv("SMTP_USER", raising=False)
    monkeypatch.delenv("SMTP_PASSWORD", raising=False)

    from src.config import config
    importlib.reload(config)
    import src.visualization.comparison_panel as cp
    importlib.reload(cp)
    import src.inference.pipeline as pipeline
    importlib.reload(pipeline)
    import app.backend.main as main
    importlib.reload(main)

    fake = FakePredictor()
    monkeypatch.setattr(pipeline, "get_predictor", lambda: fake)
    monkeypatch.setattr(main, "get_predictor", lambda: fake)

    with TestClient(main.app) as c:
        yield c


def jpeg_bytes(img=None):
    ok, buf = cv2.imencode(".jpg", synthetic_fundus() if img is None else img)
    return buf.tobytes()


def test_app_starts_without_data_folder_and_serves_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "DR Explainable AI" in r.text
    assert client.get("/static/app.js").status_code == 200


def test_config_and_health(client):
    cfg = client.get("/api/config").json()
    assert cfg["email_enabled"] is False
    assert cfg["reference_counts"] == [0, 0, 0, 0, 0]
    assert client.get("/api/health").json()["model_loaded"] is True


def test_full_analysis_flow(client):
    r = client.post("/api/analyze", files={"file": ("eye.jpg", jpeg_bytes(), "image/jpeg")})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["prediction"] == "Moderate"
    assert len(d["probabilities"]) == 5
    for url in d["images"].values():
        img = client.get(url)
        assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"

    pdf = client.get(d["report_url"])
    assert pdf.status_code == 200
    reader = PdfReader(io.BytesIO(pdf.content))
    assert reader.is_encrypted
    assert not reader.decrypt("wrong-password")
    assert reader.decrypt(d["report_password"])


def test_password_not_stored_and_no_plain_pdf(client, tmp_path):
    d = client.post("/api/analyze", files={"file": ("eye.jpg", jpeg_bytes())}).json()
    folder = tmp_path / "results" / d["result_id"]
    files = os.listdir(folder)
    assert "report.pdf" not in files and "report_secure.pdf" in files
    for name in files:
        assert d["report_password"].encode() not in (folder / name).read_bytes()


def test_upload_filename_cannot_escape(client, tmp_path):
    target = tmp_path / "escaped.jpg"
    r = client.post("/api/analyze", files={"file": (str(target), jpeg_bytes())})
    assert r.status_code == 200
    assert not target.exists()


def test_rejects_bad_uploads(client):
    assert client.post("/api/analyze", files={"file": ("x.py", b"print(1)")}).status_code == 400
    assert client.post("/api/analyze", files={"file": ("x.jpg", b"not an image")}).status_code == 400
    assert client.post("/api/analyze", files={"file": ("x.jpg", b"")}).status_code == 400
    assert client.post("/api/analyze").status_code == 422


def test_result_paths_are_validated(client):
    assert client.get("/api/results/../../etc/passwd").status_code == 404
    assert client.get("/api/results/" + "a" * 32 + "/..%2F..%2Fsecret.jpg").status_code == 404
    assert client.get("/api/results/" + "a" * 32 + "/gradcam.jpg").status_code == 404
    assert client.get("/api/reports/not-an-id/report.pdf").status_code == 404


def test_old_insecure_endpoints_are_gone(client):
    assert client.post("/send-report", json={"email": "a@b.co", "pdf_path": "/etc/passwd"}).status_code in (404, 405)
    assert client.get("/outputs/report/dr_report.pdf").status_code == 404


def test_email_disabled_and_no_path_parameter(client):
    d = client.post("/api/analyze", files={"file": ("eye.jpg", jpeg_bytes())}).json()
    r = client.post(f"/api/reports/{d['result_id']}/email", json={"email": "doc@example.com", "pdf_path": "/etc/passwd"})
    assert r.status_code == 503


def test_email_sends_server_side_file(client, monkeypatch):
    import app.backend.main as main
    sent = []
    monkeypatch.setenv("SMTP_USER", "sender@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "secret")
    monkeypatch.setattr(main, "send_email", lambda to, path, rid: sent.append((to, path)))

    d = client.post("/api/analyze", files={"file": ("eye.jpg", jpeg_bytes())}).json()
    assert client.post(f"/api/reports/{d['result_id']}/email", json={"email": "bad"}).status_code == 400
    r = client.post(f"/api/reports/{d['result_id']}/email", json={"email": "doc@example.com"})
    assert r.status_code == 200
    assert sent[0][0] == "doc@example.com" and sent[0][1].endswith(os.path.join(d["result_id"], "report_secure.pdf"))


def test_reference_endpoints_without_images(client):
    assert client.get("/api/reference/0").json()["images"] == []
    assert client.get("/api/reference/9").status_code == 404
    assert client.get("/api/reference/0/..%2F..%2Fsrc").status_code == 404


def test_rejects_decompression_bomb_and_downscales_large_images():
    import numpy as np
    from PIL import Image

    from src.inference.pipeline import InvalidImage, decode_image

    buf = io.BytesIO()
    Image.new("L", (9000, 6000)).save(buf, format="PNG")      # 54 MP, tiny file
    with pytest.raises(InvalidImage):
        decode_image(buf.getvalue())

    big = np.zeros((4000, 5000, 3), np.uint8)
    big[1000:3000, 1000:4000] = 120
    ok, enc = cv2.imencode(".jpg", big)
    assert max(decode_image(enc.tobytes()).shape[:2]) == 3072


def test_about_page_and_metrics(client, tmp_path, monkeypatch):
    import json

    from src.config import config

    r = client.get("/about")
    assert r.status_code == 200 and "The grading scale" in r.text
    assert client.get("/static/about.js").status_code == 200

    monkeypatch.setattr(config, "METRICS_PATH", str(tmp_path / "missing.json"))
    assert client.get("/api/metrics").json() == {"published": False}

    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"accuracy": 0.8, "qwk": 0.85}))
    monkeypatch.setattr(config, "METRICS_PATH", str(path))
    data = client.get("/api/metrics").json()
    assert data["published"] is True and data["qwk"] == 0.85


def test_reference_credit_and_images(tmp_path, monkeypatch):
    import json

    from src.config import config
    import src.visualization.comparison_panel as cp
    import app.backend.main as main

    ref = tmp_path / "refs"
    for g in range(5):
        (ref / str(g)).mkdir(parents=True)
        cv2.imwrite(str(ref / str(g) / f"IDRiD_{g}.jpg"), synthetic_fundus(size=300, seed=g))
    (ref / "CREDITS.json").write_text(json.dumps({"text": "Reference images: IDRiD", "url": "https://idrid.grand-challenge.org/"}))
    monkeypatch.setattr(config, "REFERENCE_DIR", str(ref))
    monkeypatch.setattr(cp, "REFERENCE_DIR", str(ref))
    monkeypatch.setattr(main, "get_predictor", lambda: FakePredictor())
    monkeypatch.setattr(main.pipeline, "get_predictor", lambda: FakePredictor())

    with TestClient(main.app) as c:
        cfg = c.get("/api/config").json()
        assert cfg["reference_counts"] == [1, 1, 1, 1, 1]
        assert cfg["reference_credit"]["text"] == "Reference images: IDRiD"
        urls = c.get("/api/reference/2").json()["images"]
        assert c.get(urls[0]).status_code == 200
        assert c.get("/api/reference/2/CREDITS.json").status_code == 404


def test_non_fundus_upload_is_refused_but_can_be_overridden(client):
    import numpy as np

    selfie_like = np.full((600, 800, 3), (200, 190, 170), np.uint8)
    cv2.ellipse(selfie_like, (400, 300), (140, 190), 0, 0, 360, (120, 150, 210), -1)
    data = jpeg_bytes(selfie_like)

    r = client.post("/api/analyze", files={"file": ("me.jpg", data)})
    assert r.status_code == 422
    assert r.json()["detail"]["code"] == "not_fundus"
    assert "fundus" in r.json()["detail"]["message"]

    forced = client.post("/api/analyze", files={"file": ("me.jpg", data)}, data={"skip_fundus_check": "true"})
    assert forced.status_code == 200 and forced.json()["fundus_check_passed"] is False
