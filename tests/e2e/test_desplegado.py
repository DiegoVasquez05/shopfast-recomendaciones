"""Pruebas de sistema y de seguridad contra el sistema DESPLEGADO (AWS).

    BASE_URL=https://<IP> pytest tests/e2e -v --noconftest

Se omiten si no se define BASE_URL. Variables opcionales:
  DASHBOARD_SECRET (cliente OAuth2 'dashboard'), AGENT_SECRET ('agent-console'),
  EXPECT_SAGEMAKER=1 (exige que la predicción venga del endpoint de SageMaker).
"""
from __future__ import annotations

import os
import socket
import ssl
import time
from urllib.parse import urlparse

import httpx
import pytest

BASE = os.getenv("BASE_URL", "").rstrip("/")
pytestmark = pytest.mark.skipif(not BASE, reason="definir BASE_URL para probar el sistema desplegado")
HOST = urlparse(BASE).hostname or ""
LOCAL = HOST in ("localhost", "127.0.0.1")
DASH = os.getenv("DASHBOARD_SECRET") or "cambiar2"
AGENT = os.getenv("AGENT_SECRET") or "cambiar3"


@pytest.fixture(scope="module")
def http():
    with httpx.Client(base_url=BASE, verify=False, timeout=15) as c:
        yield c


def token(http, client_id, secret):
    r = http.post("/oauth/token", data={"grant_type": "client_credentials", "client_id": client_id,
                                        "client_secret": secret})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["access_token"]}


@pytest.fixture(scope="module")
def auth(http):
    return token(http, "dashboard", DASH)


# ------------------------------------------------------------------ funcionales
def test_s01_health_y_dependencias(http):
    assert http.get("/health").json()["status"] == "ok"
    deps = http.get("/ready").json()
    assert deps["ready"] is True and deps["dependencies"]["vector_store"] == "pgvector"


def test_s02_prediccion_del_modelo(http, auth):
    r = http.post("/api/v1/nlu/predict", headers=auth, json={"text": "no tengo señal en el celu po"}).json()
    assert r["intent"] == "technical_support" and r["confidence"] > 0.5
    if os.getenv("EXPECT_SAGEMAKER") == "1":
        assert r["source"] == "sagemaker"


def test_s03_flujo_conversacional_bajo_sla(http, auth):
    sid = None
    for texto in ["wena po", "cuánto debo de la boleta?", "cómo activo el roaming"]:
        t = time.perf_counter()
        r = http.post("/api/v1/chat/messages", headers=auth,
                      json={"user_id": "demo:e2e", "text": texto, "session_id": sid, "customer_id": "C-1001"})
        assert r.status_code == 200 and (time.perf_counter() - t) < 3.0
        sid = r.json()["session_id"]


def test_s04_grafana_y_dashboard_publicados(http):
    assert http.get("/grafana/login").status_code == 200
    assert http.get("/dashboard/").status_code == 200


# ------------------------------------------------------------------- seguridad
def test_sec01_http_redirige_a_https():
    r = httpx.get(f"http://{HOST}/widget", follow_redirects=False, timeout=10)
    assert r.status_code == 301 and r.headers["location"].startswith("https://")


def test_sec02_solo_tls13():
    ctx = ssl.create_default_context()
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
    ctx.maximum_version = ssl.TLSVersion.TLSv1_2
    with pytest.raises(ssl.SSLError):
        with socket.create_connection((HOST, 443), timeout=10) as s, ctx.wrap_socket(s, server_hostname=HOST):
            pass
    ctx13 = ssl.create_default_context()
    ctx13.check_hostname, ctx13.verify_mode = False, ssl.CERT_NONE
    with socket.create_connection((HOST, 443), timeout=10) as s, ctx13.wrap_socket(s, server_hostname=HOST) as tls:
        assert tls.version() == "TLSv1.3"


def test_sec03_cabeceras_de_seguridad(http):
    h = http.get("/widget").headers
    assert "max-age" in h.get("strict-transport-security", "")
    assert h.get("x-content-type-options") == "nosniff" and h.get("x-frame-options") == "SAMEORIGIN"
    assert "nginx/" not in h.get("server", "")  # no se expone la versión


def test_sec04_autenticacion_obligatoria(http):
    assert http.post("/api/v1/chat/messages", json={"user_id": "x", "text": "hola"}).status_code == 401
    assert http.get("/api/v1/model", headers={"Authorization": "Bearer a.b.c"}).status_code == 401
    bad = http.post("/oauth/token", data={"grant_type": "client_credentials", "client_id": "dashboard",
                                          "client_secret": "incorrecta"})
    assert bad.status_code == 401


def test_sec05_autorizacion_por_scopes(http):
    agente = token(http, "agent-console", AGENT)
    assert http.post("/api/v1/chat/messages", headers=agente, json={"user_id": "x", "text": "hola"}).status_code == 403
    assert http.get("/api/v1/privacy/users/demo", headers=agente).status_code == 403


def test_sec06_validacion_de_entrada(http, auth):
    assert http.post("/api/v1/chat/messages", headers=auth, json={"user_id": "x", "text": "a" * 1001}).status_code == 422
    assert http.post("/api/v1/chat/messages", headers=auth, json={"user_id": "x"}).status_code == 422


def test_sec07_inyeccion_no_afecta_al_sistema(http, auth):
    for ataque in ["' OR 1=1; DROP TABLE mensajes; --", "<script>alert(1)</script>", "{{7*7}} ${jndi:ldap://x}"]:
        r = http.post("/api/v1/chat/messages", headers=auth, json={"user_id": "demo:e2e", "text": ataque})
        assert r.status_code == 200 and "<script>" not in r.json()["reply"]
    assert http.get("/ready").json()["ready"] is True


def test_sec08_pii_enmascarada_y_derecho_al_olvido(http, auth):
    user = f"demo:pii-{int(time.time())}"
    http.post("/api/v1/chat/messages", headers=auth,
              json={"user_id": user, "text": "mi correo es ana@correo.cl y mi rut 12.345.678-9"})
    datos = http.get(f"/api/v1/privacy/users/{user}", headers=auth).json()
    textos = " ".join(m["texto"] for m in datos["mensajes"])
    assert "ana@correo.cl" not in textos and "12.345.678-9" not in textos and "[EMAIL]" in textos
    assert http.delete(f"/api/v1/privacy/users/{user}", headers=auth).json()["eliminado"]["mensajes"] >= 2


def test_sec09_webhook_whatsapp_rechaza_firma_invalida(http):
    r = http.post("/webhooks/whatsapp", content=b'{"entry":[]}', headers={"X-Hub-Signature-256": "sha256=00"})
    assert r.status_code == 401


@pytest.mark.skipif(LOCAL, reason="desde la misma red Docker /metrics está permitido")
def test_sec10_metricas_internas_no_expuestas(http):
    assert http.get("/metrics").status_code == 403


def test_sec11_rate_limit(http):
    """Último a propósito: satura el límite de /oauth (20 req/min por IP en Nginx)."""
    codes = [http.post("/oauth/token", data={"grant_type": "client_credentials", "client_id": "x",
                                             "client_secret": "y"}).status_code for _ in range(40)]
    assert 429 in codes
