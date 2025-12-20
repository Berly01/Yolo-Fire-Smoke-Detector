# Yolo-Fire-Smoke-Detector

¡Guía rápida para desplegar un modelo YOLO en Vertex AI y probarlo!

---

## Descripción
**Repositorio** para empaquetar y desplegar un modelo YOLO (detección de fuego/humo) en **Vertex AI** usando un contenedor Docker.

## Requisitos
- Cuenta de Google Cloud con **Vertex AI** habilitado y facturación activa
- gcloud SDK instalado y autenticado (`gcloud auth login`)
- Docker instalado
- Permisos adecuados (por ejemplo, `roles/ai.platformAdmin` y acceso a Artifact/Container Registry)
- Python 3.8+ (para herramientas de prueba locales)

## Estructura del repositorio
- `app_vertex.py` — servidor de inferencia (API HTTP) listo para Vertex
- `Dockerfile` — define la imagen de contenedor
- `test_client.py` — cliente para enviar imágenes y comprobar respuestas
- `requirements.txt` — dependencias Python
- `parameters_schema.yaml`, `instances_schema.yaml`, `predictions_schema.yaml` — esquemas para solicitudes/ respuestas

---

## Despliegue (resumen)
1. Construir la imagen Docker:

```bash
docker build -t gcr.io/PROJECT_ID/yolo-vertex:latest .
```

2. Autorizar y subir la imagen a Artifact Registry:

```bash
gcloud auth configure-docker
docker push gcr.io/PROJECT_ID/yolo-vertex:latest
```

3. Crear el modelo a Vertex AI usando la imagen:

```bash
gcloud ai models upload \
  --region=REGION \
  --display-name="yolo-vertex" \
  --container-image-uri="gcr.io/PROJECT_ID/yolo-vertex:latest"
```

4. Crear un endpoint y desplegar el modelo:

```bash
gcloud ai endpoints create --region=REGION --display-name="yolo-endpoint"

gcloud ai endpoints deploy-model ENDPOINT_ID \
  --model=MODEL_ID \
  --region=REGION \
  --machine-type="n1-standard-4" \
  --min-replica-count=1
```

---

## Pruebas / Inferencia
- Con `test_client.py`:

```bash
python test_client.py --project PROJECT_ID --region REGION --endpoint ENDPOINT_ID --image ./examples/fire.jpg
```

- Con `gcloud` (ejemplo JSON):

```bash
gcloud ai endpoints predict --region=REGION --endpoint=ENDPOINT_ID --json-request=request.json
```

Asegúrate de que el contenedor expone el puerto y la ruta que `app_vertex.py` utiliza (por defecto HTTP POST para inferencia).

---

## Variables útiles
- `PROJECT_ID`, `REGION`, `IMAGE_URI`, `MODEL_ID`, `ENDPOINT_ID`

---