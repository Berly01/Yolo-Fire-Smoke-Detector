from flask import Flask, request, jsonify
import os
from ultralytics import YOLO
import cv2
import numpy as np
from werkzeug.utils import secure_filename
import torch
import base64
from io import BytesIO
from PIL import Image
from google.cloud import storage
import tempfile
from transformers import AutoFeatureExtractor, ASTForAudioClassification
import librosa
from moviepy.editor import VideoFileClip
import torch.nn.functional as F

app = Flask(__name__)

UPLOAD_FOLDER = '/tmp/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'mp4', 'avi', 'mov'}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Configuración de Vertex AI desde variables de entorno
AIP_HTTP_PORT = int(os.getenv('AIP_HTTP_PORT', '8080'))
AIP_HEALTH_ROUTE = os.getenv('AIP_HEALTH_ROUTE', '/health')
AIP_PREDICT_ROUTE = os.getenv('AIP_PREDICT_ROUTE', '/predict')

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
if device == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")

model = YOLO("/app/models/firedetect-11x.pt")
model.to(device)

print("Loading audio classification model...")
audio_feature_extractor = AutoFeatureExtractor.from_pretrained("MIT/ast-finetuned-audioset-14-14-0.443")
audio_model = ASTForAudioClassification.from_pretrained("MIT/ast-finetuned-audioset-14-14-0.443")
audio_model.to(device)
audio_model.eval()
print("Audio model loaded successfully")

# Cliente de Cloud Storage
storage_client = storage.Client()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def is_video_file(filename):
    return filename.rsplit('.', 1)[1].lower() in {'mp4', 'avi', 'mov'}

def parse_gcs_uri(uri):
    """Parsear URI de GCS: gs://bucket/path/to/file"""
    if not uri.startswith('gs://'):
        raise ValueError("URI debe comenzar con gs://")
    
    parts = uri[5:].split('/', 1)
    bucket_name = parts[0]
    blob_name = parts[1] if len(parts) > 1 else ''
    
    return bucket_name, blob_name

def download_from_gcs(gcs_uri):
    """Descargar archivo desde Cloud Storage"""
    try:
        bucket_name, blob_name = parse_gcs_uri(gcs_uri)
        
        bucket = storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_name)
        
        file_extension = os.path.splitext(blob_name)[1]
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=file_extension)
        
        blob.download_to_filename(temp_file.name)
        
        return temp_file.name
    
    except Exception as e:
        raise Exception(f"Error descargando desde GCS: {str(e)}")

def is_video_url(url):
    """Verificar si URL apunta a un video"""
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm']
    return any(url.lower().endswith(ext) for ext in video_extensions)

def extract_audio_from_video(video_path):
    """
    Extrae el audio de un archivo de video y lo guarda temporalmente.
    
    Args:
        video_path (str): Ruta al archivo de video
        
    Returns:
        str: Ruta al archivo de audio temporal
    """
    try:
        # Crear archivo temporal para el audio
        temp_audio = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
        temp_audio.close()
        
        # Cargar el video y extraer audio
        video_clip = VideoFileClip(video_path)
        
        if video_clip.audio is None:
            return None
        
        audio_clip = video_clip.audio
        audio_clip.write_audiofile(temp_audio.name, logger=None)
        
        # Cerrar clips
        audio_clip.close()
        video_clip.close()
        
        return temp_audio.name
    
    except Exception as e:
        print(f"Error extrayendo audio: {str(e)}")
        return None

def classify_audio(audio_path, top_k=5):
    """
    Clasifica el audio usando el modelo AST.
    
    Args:
        audio_path (str): Ruta al archivo de audio
        top_k (int): Número de clasificaciones principales a retornar
        
    Returns:
        dict: Resultados de la clasificación
    """
    try:
        # Cargar audio con librosa (resample a 16kHz)
        waveform, sampling_rate = librosa.load(audio_path, sr=16000)
        
        # Extraer características
        inputs = audio_feature_extractor(
            waveform, 
            sampling_rate=sampling_rate, 
            return_tensors="pt"
        )
        
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Hacer predicción
        with torch.no_grad():
            logits = audio_model(**inputs).logits
        
        # Aplicar softmax para obtener probabilidades
        probabilities = F.softmax(logits, dim=-1)[0]
        
        # Obtener top-k predicciones
        top_probs, top_indices = torch.topk(probabilities, top_k)
        
        classifications = []
        for prob, idx in zip(top_probs, top_indices):
            label = audio_model.config.id2label[idx.item()]
            confidence = prob.item()
            classifications.append({
                "label": label,
                "confidence": round(confidence, 4)
            })
        
        predicted_class_id = torch.argmax(logits, dim=-1).item()
        predicted_label = audio_model.config.id2label[predicted_class_id]
        predicted_confidence = probabilities[predicted_class_id].item()
        
        return {
            "primary_classification": {
                "label": predicted_label,
                "confidence": round(predicted_confidence, 4)
            },
            "top_classifications": classifications,
            "audio_duration_seconds": round(len(waveform) / sampling_rate, 2)
        }
    
    except Exception as e:
        return {
            "error": f"Error clasificando audio: {str(e)}"
        }

# Health check endpoint requerido por Vertex AI
@app.route(AIP_HEALTH_ROUTE, methods=['GET'])
def health():
    gpu_info = {
        "available": torch.cuda.is_available(),
        "device": device
    }
    if torch.cuda.is_available():
        gpu_info["name"] = torch.cuda.get_device_name(0)
        gpu_info["memory_allocated"] = f"{torch.cuda.memory_allocated(0) / 1024**3:.2f} GB"
        gpu_info["memory_reserved"] = f"{torch.cuda.memory_reserved(0) / 1024**3:.2f} GB"
    
    return jsonify({
        "status": "healthy",
        "models": {
            "vision": "YOLO11 Fire Detection",
            "audio": "AST AudioSet Classification"
        },
        "gpu": gpu_info
    }), 200

# Predict endpoint requerido por Vertex AI
@app.route(AIP_PREDICT_ROUTE, methods=['POST'])
def predict():
    """
    Vertex AI espera el formato:
    {
      "instances": [
        {
          "image": "base64_encoded_image",
          "image_url": "gs://bucket/path/to/image.jpg",
          "video_url": "gs://bucket/path/to/video.mp4"
        }
      ],
      "parameters": {
        "frame_interval": 10,
        "max_detections": 50,
        "analyze_audio": true,
        "audio_top_k": 5
      }
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'instances' not in data:
            return jsonify({"error": "Expected 'instances' in request body"}), 400
        
        instances = data['instances']
        parameters = data.get('parameters', {})
        frame_interval = parameters.get('frame_interval', 10)
        max_detections = parameters.get('max_detections', 50)
        analyze_audio = parameters.get('analyze_audio', True)
        audio_top_k = parameters.get('audio_top_k', 5)
        
        predictions = []
        
        for instance in instances:
            temp_file = None
            temp_audio = None
            
            try:
                # Opción 1: Video desde Cloud Storage
                if 'video_url' in instance:
                    video_uri = instance['video_url']
                    
                    if not video_uri.startswith('gs://'):
                        predictions.append({
                            "error": "video_url debe comenzar con gs://",
                            "status": "failed"
                        })
                        continue
                    
                    # Descargar desde GCS
                    temp_file = download_from_gcs(video_uri)
                    
                    # Procesar video
                    detections = process_video(temp_file, frame_interval, max_detections)
                    detections['source'] = video_uri
                    detections['status'] = 'success'
                    detections['type'] = 'video'
                    
                    # Analizar audio si está habilitado
                    if analyze_audio:
                        print(f"Extracting and analyzing audio from video...")
                        temp_audio = extract_audio_from_video(temp_file)
                        
                        if temp_audio:
                            audio_results = classify_audio(temp_audio, top_k=audio_top_k)
                            detections['audio_analysis'] = audio_results
                        else:
                            detections['audio_analysis'] = {
                                "message": "No audio track found in video"
                            }
                    
                    predictions.append(detections)
                
                # Opción 2: Imagen/Video desde Cloud Storage (URL genérica)
                elif 'image_url' in instance:
                    gcs_uri = instance['image_url']
                    
                    if not gcs_uri.startswith('gs://'):
                        predictions.append({
                            "error": "image_url debe comenzar con gs://",
                            "status": "failed"
                        })
                        continue
                    
                    # Descargar desde GCS
                    temp_file = download_from_gcs(gcs_uri)
                    
                    # Detectar si es video o imagen
                    if is_video_url(gcs_uri):
                        detections = process_video(temp_file, frame_interval, max_detections)
                        detections['type'] = 'video'
                        
                        # Analizar audio si es video
                        if analyze_audio:
                            temp_audio = extract_audio_from_video(temp_file)
                            if temp_audio:
                                audio_results = classify_audio(temp_audio, top_k=audio_top_k)
                                detections['audio_analysis'] = audio_results
                            else:
                                detections['audio_analysis'] = {
                                    "message": "No audio track found in video"
                                }
                    else:
                        detections = process_image(temp_file)
                        detections = {
                            "detections": detections,
                            "type": "image"
                        }
                    
                    detections['source'] = gcs_uri
                    detections['status'] = 'success'
                    predictions.append(detections)
                
                # Opción 3: Imagen en base64
                elif 'image' in instance:
                    image_data = instance['image']
                    
                    # Decodificar base64
                    if ',' in image_data:
                        image_data = image_data.split(',')[1]
                    
                    image_bytes = base64.b64decode(image_data)
                    image = Image.open(BytesIO(image_bytes))
                    
                    # Convertir a formato para YOLO
                    image_np = np.array(image)
                    
                    # Procesar con YOLO
                    detections = process_image_data(image_np)
                    predictions.append({
                        "detections": detections,
                        "type": "image",
                        "source": "base64",
                        "status": "success"
                    })
                
                else:
                    predictions.append({
                        "error": "Se requiere 'image', 'image_url' o 'video_url'",
                        "status": "failed"
                    })
            
            except Exception as e:
                predictions.append({
                    "error": str(e),
                    "status": "failed"
                })
            
            finally:
                # Limpiar archivos temporales
                if temp_file and os.path.exists(temp_file):
                    try:
                        os.remove(temp_file)
                    except Exception as cleanup_error:
                        print(f"Error limpiando archivo temporal: {cleanup_error}")
                
                if temp_audio and os.path.exists(temp_audio):
                    try:
                        os.remove(temp_audio)
                    except Exception as cleanup_error:
                        print(f"Error limpiando audio temporal: {cleanup_error}")
        
        return jsonify({"predictions": predictions}), 200
    
    except Exception as e:
        return jsonify({
            "error": str(e),
            "status": "failed"
        }), 500


def process_image_data(image_np):
    """Procesar imagen numpy array"""
    results = model(image_np, device=device)
    detections = []
    
    for result in results:
        if len(result.boxes) > 0:
            for box in result.boxes:
                class_id = int(box.cls)
                confidence = float(box.conf)
                class_name = model.names[class_id]
                coords = box.xyxy[0].tolist()
                
                detections.append({
                    "class": class_name,
                    "confidence": round(confidence, 4),
                    "bbox": {
                        "x1": round(coords[0], 2),
                        "y1": round(coords[1], 2),
                        "x2": round(coords[2], 2),
                        "y2": round(coords[3], 2)
                    }
                })
    
    return detections

def process_image(filepath):
    """Procesar imagen desde archivo"""
    results = model(filepath, device=device)
    detections = []
    
    for result in results:
        if len(result.boxes) > 0:
            for box in result.boxes:
                class_id = int(box.cls)
                confidence = float(box.conf)
                class_name = model.names[class_id]
                coords = box.xyxy[0].tolist()
                
                detections.append({
                    "class": class_name,
                    "confidence": round(confidence, 4),
                    "bbox": {
                        "x1": round(coords[0], 2),
                        "y1": round(coords[1], 2),
                        "x2": round(coords[2], 2),
                        "y2": round(coords[3], 2)
                    }
                })
    
    return detections

def process_video(filepath, frame_interval=10, max_detections=50):
    """
    Procesar video con parámetros configurables
    
    Args:
        filepath: Ruta al archivo de video
        frame_interval: Analizar cada N frames (default: 10)
        max_detections: Máximo de detecciones a retornar (default: 50)
    """
    cap = cv2.VideoCapture(filepath)
    
    if not cap.isOpened():
        raise ValueError("No se pudo abrir el archivo de video")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if fps > 0 else 0
    
    frame_count = 0
    detections_summary = []
    fire_detected_frames = 0
    total_detections = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Analizar cada N frames
        if frame_count % frame_interval == 0:
            results = model(frame, device=device, imgsz=640, conf=0.6, iou=0.5)
            
            frame_detections = []
            frame_has_fire = False
            
            for result in results:
                if len(result.boxes) > 0:
                    frame_has_fire = True
                    for box in result.boxes:
                        class_id = int(box.cls)
                        confidence = float(box.conf)
                        class_name = model.names[class_id]
                        coords = box.xyxy[0].tolist()
                        
                        frame_detections.append({
                            "class": class_name,
                            "confidence": round(confidence, 4),
                            "bbox": {
                                "x1": round(coords[0], 2),
                                "y1": round(coords[1], 2),
                                "x2": round(coords[2], 2),
                                "y2": round(coords[3], 2)
                            },
                            "timestamp": round(frame_count / fps, 2) if fps > 0 else frame_count
                        })
                        total_detections += 1
            
            if frame_has_fire:
                fire_detected_frames += 1
            
            if frame_detections:
                detections_summary.append({
                    "frame": frame_count,
                    "timestamp": round(frame_count / fps, 2) if fps > 0 else None,
                    "detections": frame_detections
                })
    
    cap.release()
    
    # Calcular estadísticas
    frames_analyzed = (frame_count // frame_interval)
    fire_percentage = (fire_detected_frames / frames_analyzed * 100) if frames_analyzed > 0 else 0
    
    return {
        "video_info": {
            "total_frames": total_frames,
            "fps": round(fps, 2),
            "duration_seconds": round(duration, 2),
            "resolution": f"{width}x{height}"
        },
        "analysis_summary": {
            "frames_analyzed": frames_analyzed,
            "frame_interval": frame_interval,
            "frames_with_fire": fire_detected_frames,
            "fire_detection_percentage": round(fire_percentage, 2),
            "total_detections": total_detections
        },
        "detections": detections_summary[:max_detections]
    }

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=AIP_HTTP_PORT, debug=False)