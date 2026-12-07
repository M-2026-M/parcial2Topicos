"""Pruebas automatizadas del Agente Analista de Reputación (100 % offline).

No consume cuota de Google Gemini:
- Prueba herramientas reales (`.joblib`, `metricas.json`, `data/resenas.csv`).
- Prueba el sandbox aislado AST + subproceso `python -I` y su timeout.
- Prueba `AgenteCodeActResenas` con `ClienteGuion`.
- Prueba `POST /agente`, `POST /agent` (200, 422, 503) y `GET /` (pestaña 5).
"""

from __future__ import annotations

import os
import sys

import pytest
from fastapi.testclient import TestClient

RUTA_RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if RUTA_RAIZ not in sys.path:
    sys.path.insert(0, RUTA_RAIZ)

from agente.comun.config import ErrorConfiguracion  # noqa: E402
from agente.comun.pruebas import (  # noqa: E402
    ClienteGuion,
    respuesta_herramienta,
    respuesta_texto,
)
from agente.comun.traza import Traza  # noqa: E402
from agente.herramientas_codeact import (  # noqa: E402
    clasificar_resena,
    consultar_metricas_modelo,
    ejecutar_codigo_analisis,
)
from agente.orquestador import AgenteCodeActResenas  # noqa: E402
from api.main import app  # noqa: E402


def _traza_offline(tmp_path) -> Traza:
    return Traza(activa=False, archivo_log=tmp_path / "test_traza.log")


# ==============================================================================
# 1. HERRAMIENTAS REALES DEL PRIMER PARCIAL (TOOL USE)
# ==============================================================================

def test_clasificar_resena_artefactos_reales():
    res_pos = clasificar_resena(
        "La habitación estaba impecable y el desayuno fue excelente."
    )
    assert res_pos["sentimiento"] == "positivo"
    assert res_pos["probabilidad_positivo"] > res_pos["probabilidad_negativo"]
    assert "paso_a_paso_nlp" in res_pos
    assert len(res_pos["paso_a_paso_nlp"]["tokens"]) > 0

    res_neg = clasificar_resena(
        "Pésimo servicio, comida fría y no recomiendo este hotel.",
        modelo_elegido="naive_bayes",
    )
    assert res_neg["sentimiento"] == "negativo"
    assert "Naive Bayes" in res_neg["modelo_usado"]


def test_consultar_metricas_modelo_reales():
    datos = consultar_metricas_modelo()
    assert datos["resumen_dataset"]["total_datos"] == 1200
    assert datos["modelo_en_produccion"]["nombre"] == "Regresión Logística"
    assert "regresion_logistica" in datos["comparacion_modelos"]
    assert "naive_bayes" in datos["comparacion_modelos"]
    assert "linea_base" in datos["comparacion_modelos"]
    assert len(datos["palabras_relevantes"]["regresion_logistica"]["top_positivas"]) > 0


# ==============================================================================
# 2. SANDBOX CODEACT Y GUARDARRIELES DE SEGURIDAD
# ==============================================================================

def test_ejecutar_codigo_analisis_pandas_y_prediccion():
    codigo = (
        "conteo = df['texto'].str.contains('bolivianos|precio', case=False, na=False).sum()\n"
        "pred = predecir_sentimiento('Nos cobraron 350 bolivianos por comida fría y mala atención')\n"
        "print(f'filas={len(df)} conteo={conteo} pred={pred[\"sentimiento\"]}')\n"
    )
    res = ejecutar_codigo_analisis(codigo, timeout=15)
    assert res["exito"] is True, res["error"]
    assert "filas=1200" in res["salida"]
    assert "pred=negativo" in res["salida"]
    assert res["error"] is None


@pytest.mark.parametrize(
    "codigo_peligroso",
    [
        "import os\nprint(os.listdir('.'))",
        "from subprocess import run\nrun(['echo', 'hola'])",
        "f = open('data/resenas.csv', 'r', encoding='utf-8')",
        "eval('1 + 1')",
        "exec('x = 1')",
        "print(().__class__.__bases__[0].__subclasses__())",
    ],
)
def test_sandbox_bloquea_ast_peligroso(codigo_peligroso):
    res = ejecutar_codigo_analisis(codigo_peligroso)
    assert res["exito"] is False
    assert res["error"] is not None
    assert "bloquead" in res["error"].lower() or "prohibid" in res["error"].lower()


def test_sandbox_corta_por_timeout():
    res = ejecutar_codigo_analisis("while True:\n    pass", timeout=1)
    assert res["exito"] is False
    assert res["error"] is not None
    assert "timeout" in res["error"].lower()


# ==============================================================================
# 3. SIMULACIÓN DE FALLO CONTROLADO
# ==============================================================================

def test_simular_fallo_en_herramienta_y_sandbox():
    with pytest.raises(RuntimeError, match="fallo simulado"):
        clasificar_resena("Excelente hotel", simular_fallo=True)

    res = ejecutar_codigo_analisis(
        "print(predecir_sentimiento('Excelente hotel'))",
        simular_fallo=True,
        timeout=15,
    )
    assert res["exito"] is False
    assert "fallo simulado" in (res["error"] or "").lower()


# ==============================================================================
# 4. ORQUESTADOR OFFLINE CON CLIENTEGUION
# ==============================================================================

def test_orquestador_tool_use_offline(tmp_path):
    cliente = ClienteGuion([
        respuesta_herramienta(
            "clasificar_resena",
            {"texto": "La habitación estaba impecable y el desayuno fue excelente."},
            id_llamada="call_1",
        ),
        respuesta_texto("La reseña es **positiva** con alta confianza."),
    ])
    agente = AgenteCodeActResenas(cliente=cliente, traza=_traza_offline(tmp_path))
    res = agente.responder("Clasifica esta reseña de hotel: La habitación estaba impecable.")

    assert res["ruta"] == "tool_use"
    assert res["herramientas_usadas"] == ["clasificar_resena"]
    assert res["codigo_ejecutado"] is None
    assert res["error"] is None
    assert "positiva" in res["respuesta"].lower()
    assert len(res["traza"]) > 0


def test_orquestador_codeact_con_autocorreccion_offline(tmp_path):
    cliente = ClienteGuion([
        # Primer intento con error de columna inexistente
        respuesta_herramienta(
            "ejecutar_codigo_analisis",
            {"codigo_python": "print(df['columna_inexistente'].count())"},
            id_llamada="call_err",
        ),
        # Autocorrección en la segunda iteración
        respuesta_herramienta(
            "ejecutar_codigo_analisis",
            {"codigo_python": "print(len(df))"},
            id_llamada="call_ok",
        ),
        respuesta_texto("El dataset tiene 1200 reseñas registradas."),
    ])
    agente = AgenteCodeActResenas(cliente=cliente, traza=_traza_offline(tmp_path))
    res = agente.responder("¿Cuántas reseñas tiene el dataset?")

    assert res["ruta"] == "codeact"
    assert res["herramientas_usadas"] == ["ejecutar_codigo_analisis"]
    assert res["codigo_ejecutado"] == "print(len(df))"
    assert "1200" in (res["salida_codigo"] or "")
    assert res["error"] is None


def test_orquestador_incompleta_y_fuera_de_alcance_offline(tmp_path):
    cliente_incompleta = ClienteGuion([
        respuesta_texto("¿Podrías compartir el texto de las opiniones de tu restaurante para analizarlas?"),
    ])
    agente_inc = AgenteCodeActResenas(cliente=cliente_incompleta, traza=_traza_offline(tmp_path))
    res_inc = agente_inc.responder("Quiero que revises unas opiniones de clientes de mi restaurante.")
    assert res_inc["ruta"] == "solicitud_incompleta"
    assert res_inc["herramientas_usadas"] == []

    cliente_fuera = ClienteGuion([
        respuesta_texto("Esa solicitud está fuera de alcance; solo analizo reseñas de hoteles y restaurantes."),
    ])
    agente_fuera = AgenteCodeActResenas(cliente=cliente_fuera, traza=_traza_offline(tmp_path))
    res_fuera = agente_fuera.responder("Escribe un script para descargar videos de YouTube.")
    assert res_fuera["ruta"] == "fuera_de_alcance"
    assert res_fuera["herramientas_usadas"] == []


def test_orquestador_fallo_simulado_offline(tmp_path):
    cliente = ClienteGuion([
        respuesta_herramienta(
            "clasificar_resena",
            {"texto": "La habitación estaba impecable."},
            id_llamada="call_fail",
        ),
        respuesta_texto("El servicio de predicción no está disponible en este momento."),
    ])
    agente = AgenteCodeActResenas(
        cliente=cliente,
        traza=_traza_offline(tmp_path),
        simular_fallo=True,
    )
    res = agente.responder("Clasifica esta reseña: La habitación estaba impecable.")
    assert res["ruta"] == "error_prediccion"
    assert "fallo simulado" in (res["error"] or "").lower()


# ==============================================================================
# 5. ENDPOINTS FASTAPI (/agente, /agent) Y FRONTEND (GET /)
# ==============================================================================

def test_endpoint_agente_200_y_alias_agent(monkeypatch, tmp_path):
    class AgenteFalso:
        def __init__(self, traza=None, simular_fallo=False):
            self.traza = traza
            self.simular_fallo = simular_fallo

        def responder(self, solicitud: str) -> dict:
            return {
                "respuesta": f"Procesado: {solicitud}",
                "ruta": "error_prediccion" if self.simular_fallo else "tool_use",
                "herramientas_usadas": ["clasificar_resena"],
                "codigo_ejecutado": None,
                "salida_codigo": None,
                "error": "fallo simulado" if self.simular_fallo else None,
                "traza": [{"timestamp": "2026-12-07 08:30:00", "tipo": "nota", "mensaje": "ok"}],
            }

    monkeypatch.setattr("api.main.AgenteCodeActResenas", AgenteFalso)
    monkeypatch.setattr("api.main.Traza", lambda activa=False: _traza_offline(tmp_path))

    with TestClient(app) as client:
        r1 = client.post("/agente", json={"solicitud": "Clasifica esta reseña excelente"})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["ruta"] == "tool_use"
        assert d1["herramientas_usadas"] == ["clasificar_resena"]

        r2 = client.post("/agent", json={"solicitud": "Clasifica esta reseña", "simular_fallo": True})
        assert r2.status_code == 200
        assert r2.json()["ruta"] == "error_prediccion"


def test_endpoint_agente_422_validacion():
    with TestClient(app) as client:
        r_vacio = client.post("/agente", json={"solicitud": "   "})
        assert r_vacio.status_code == 422
        assert "vacía" in r_vacio.json()["detalle"]

        r_corto = client.post("/agente", json={"solicitud": "ab"})
        assert r_corto.status_code == 422


def test_endpoint_agente_503_sin_api_key(monkeypatch, tmp_path):
    def levantar_error(traza=None, simular_fallo=False):
        raise ErrorConfiguracion("Falta GEMINI_API_KEY")

    monkeypatch.setattr("api.main.AgenteCodeActResenas", levantar_error)
    monkeypatch.setattr("api.main.Traza", lambda activa=False: _traza_offline(tmp_path))

    with TestClient(app) as client:
        r = client.post("/agente", json={"solicitud": "Analiza las reseñas"})
        assert r.status_code == 503
        assert "GEMINI_API_KEY" in r.json()["detail"]


def test_frontend_incluye_pestana_asistente_agentico():
    with TestClient(app) as client:
        r = client.get("/")
        assert r.status_code == 200
        assert "5. Asistente Agéntico" in r.text
        assert "Simular fallo del servicio de predicción" in r.text
        assert "Consultar Agente" in r.text
