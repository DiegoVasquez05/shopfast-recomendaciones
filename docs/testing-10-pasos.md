# Proceso de testeo en 10 pasos — TelecomBot AI

| # | Paso | Qué se hizo en el proyecto | Evidencia / cómo se ejecuta |
|---|---|---|---|
| 1 | **Análisis de requisitos de prueba** | Se derivaron criterios verificables del caso: latencia ≤ 3 s, disponibilidad 99,9%, 1.000 conversaciones, español chileno, derivación a humano, Ley 19.628, piloto 10%. | Tabla RF/RNF de la EP2 → criterios de aceptación de cada prueba |
| 2 | **Planificación** | Niveles de prueba (unitaria, integración, sistema, carga, seguridad), herramientas (pytest, Locust, GitHub Actions) y entornos (local en memoria, docker-compose, AWS). | Este documento y `docs/pruebas.md` |
| 3 | **Diseño de casos de prueba** | 21 casos unitarios/integración (TC01–TC21) y 15 casos de sistema y seguridad sobre el despliegue (S01–S04, SEC01–SEC11). | `tests/test_nlp.py`, `tests/test_api.py`, `tests/e2e/test_desplegado.py` |
| 4 | **Preparación del entorno** | Entorno reproducible: modo memoria para pruebas rápidas, docker-compose idéntico a producción y la EC2 en AWS. Simulador de Siebel con modo caos para provocar fallas. | `docker-compose.yml`, `app/siebel_mock/` |
| 5 | **Preparación de datos de prueba** | Split estratificado 85/15 de Bitext, corpus es-CL de prueba y **67 frases chilenas escritas a mano** que no se usan para entrenar; 15 clientes ficticios en el CRM simulado. | `data/eval_es_cl.csv`, `training/train.py` |
| 6 | **Pruebas unitarias** | Normalizador chileno, enmascarado de PII, cifrado, sentimiento, Circuit Breaker, métricas del modelo. | `pytest tests/test_nlp.py` (TC01–TC05, TC21) |
| 7 | **Pruebas de integración** | API ↔ NLU ↔ RAG ↔ cola ↔ worker ↔ Siebel; entrega asíncrona, reintentos y DLQ; handoff por WebSocket; webhook WhatsApp. | `pytest tests/test_api.py` (TC06–TC20) |
| 8 | **Pruebas de sistema (end-to-end) en AWS** | Flujo conversacional completo bajo el SLA, predicción del modelo en SageMaker, Grafana y dashboard publicados. | `make e2e HOST=<IP>` (S01–S04) · job "4 · Pruebas post-despliegue" del pipeline |
| 9 | **Pruebas no funcionales: rendimiento y seguridad** | **Carga:** Locust, 300 usuarios en AWS, p95 = 1,9 s, 0,01% de errores. **Seguridad:** HTTPS obligatorio, solo TLS 1.3, cabeceras de seguridad, 401/403 sin credenciales o sin permisos, validación de entrada, inyección SQL/XSS, PII enmascarada y derecho al olvido, firma de webhooks, `/metrics` no expuesto, rate limit 429. | `make load HOST=<IP>` · `make e2e HOST=<IP>` (SEC01–SEC11) · panel "Respuestas 401/403/429" en Grafana |
| 10 | **Reporte, regresión y mejora continua** | Todas las pruebas corren en GitHub Actions en cada push (regresión); el despliegue ejecuta las pruebas post-despliegue; resultados como artefactos JUnit; hallazgos convertidos en mejoras. | Pestaña Actions del repositorio · `docs/pruebas.md` |

## Hallazgos de las pruebas que generaron mejoras

| Hallazgo | Prueba que lo detectó | Mejora aplicada |
|---|---|---|
| El Circuit Breaker no se abría con 2 workers (cada uno contaba sus fallas) | Prueba de resiliencia en docker-compose (modo caos) | Estado compartido en Redis con operaciones atómicas (TC21) |
| El handoff no llegaba al agente si estaba conectado a otra réplica | Prueba de handoff con varias réplicas | Fan-out de eventos con Redis Pub/Sub |
| La consola de agentes se desconectaba con casos pendientes en PostgreSQL | Prueba manual en AWS | Serialización de fechas en el WebSocket |
| El worker se caía por comentarios en el `.env` | Despliegue en AWS | La configuración ignora comentarios |
| La prueba de carga quedaba bloqueada por el rate limit de Nginx | Locust desde una sola IP | Lista de IPs exentas solo durante la prueba |
| Grafana rechazaba las consultas (origin not allowed) | Prueba de Grafana tras Nginx | Reenvío de cabeceras `Host` / `X-Forwarded-*` |
| Métricas inconsistentes con 2 procesos por contenedor | Revisión de Prometheus | 1 proceso por contenedor y 3 réplicas |
