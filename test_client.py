import requests
import json
from google.auth import default
from google.auth.transport.requests import Request
import time

class VertexAIFireDetectionClient:
    """Cliente para interactuar con el endpoint de detección de incendios en Vertex AI"""
    
    def __init__(self, endpoint_url):
        """
        Inicializar cliente
        
        Args:
            endpoint_url: URL completa del endpoint de Vertex AI
            Ejemplo: "https://REGION-aiplatform.googleapis.com/v1/projects/PROJECT_ID/locations/REGION/endpoints/ENDPOINT_ID:predict"
        """
        self.endpoint_url = endpoint_url
        self.credentials, self.project = default()
        
    def _get_auth_token(self):
        """Obtener token de autenticación de Google Cloud"""
        if not self.credentials.valid:
            self.credentials.refresh(Request())
        return self.credentials.token
    
    def predict_video_from_gcs(self, video_url, frame_interval=10, max_detections=50, 
                               analyze_audio=True, audio_top_k=5, timeout=300):
        """
        Analizar video desde Google Cloud Storage
        
        Args:
            video_url: URI del video en GCS (gs://bucket/path/to/video.mp4)
            frame_interval: Analizar cada N frames (default: 10)
            max_detections: Máximo de detecciones a retornar (default: 50)
            analyze_audio: Analizar el audio del video (default: True)
            audio_top_k: Número de clasificaciones de audio a retornar (default: 5)
            timeout: Tiempo máximo de espera en segundos (default: 300)
        
        Returns:
            dict: Respuesta con las predicciones
        """
        
        payload = {
            "instances": [
                {
                    "video_url": video_url
                }
            ],
            "parameters": {
                "frame_interval": frame_interval,
                "max_detections": max_detections,
                "analyze_audio": analyze_audio,
                "audio_top_k": audio_top_k
            }
        }
        
        headers = {
            "Authorization": f"Bearer {self._get_auth_token()}",
            "Content-Type": "application/json"
        }
        
        print(f"Analizando video: {video_url}")
        print(f"Parámetros: frame_interval={frame_interval}, max_detections={max_detections}")
        if analyze_audio:
            print(f"Análisis de audio: Habilitado (top {audio_top_k} clasificaciones)")
        
        start_time = time.time()
        
        try:
            response = requests.post(
                self.endpoint_url,
                headers=headers,
                json=payload,
                timeout=timeout
            )
            
            elapsed_time = time.time() - start_time
            
            response.raise_for_status()
            result = response.json()
            
            print(f"Análisis completado en {elapsed_time:.2f} segundos")
            
            return result
            
        except requests.exceptions.Timeout:
            print(f"Timeout después de {timeout} segundos")
            raise
        except requests.exceptions.RequestException as e:
            print(f"Error en la solicitud: {str(e)}")
            if hasattr(e.response, 'text'):
                print(f"Respuesta del servidor: {e.response.text}")
            raise
    
    def predict_image_from_gcs(self, image_url):
        """
        Analizar imagen desde Google Cloud Storage
        
        Args:
            image_url: URI de la imagen en GCS (gs://bucket/path/to/image.jpg)
        
        Returns:
            dict: Respuesta con las predicciones
        """
        
        payload = {
            "instances": [
                {
                    "image_url": image_url
                }
            ]
        }
        
        headers = {
            "Authorization": f"Bearer {self._get_auth_token()}",
            "Content-Type": "application/json"
        }
        
        print(f"Analizando imagen: {image_url}")
        
        try:
            response = requests.post(
                self.endpoint_url,
                headers=headers,
                json=payload,
                timeout=60
            )
            
            response.raise_for_status()
            result = response.json()
            
            print(f"Análisis completado")
            
            return result
            
        except requests.exceptions.RequestException as e:
            print(f"Error en la solicitud: {str(e)}")
            if hasattr(e.response, 'text'):
                print(f"Respuesta del servidor: {e.response.text}")
            raise

def print_video_results(result):
    """Función helper para imprimir resultados de manera legible"""
    
    if 'predictions' not in result:
        print("No se encontraron predicciones en la respuesta")
        return
    
    for i, prediction in enumerate(result['predictions'], 1):
        print(f"\n{'='*60}")
        print(f"RESULTADO {i}")
        print(f"{'='*60}")
        
        if prediction.get('status') == 'failed':
            print(f"Error: {prediction.get('error', 'Error desconocido')}")
            continue
        
        # Información del video
        if 'video_info' in prediction:
            info = prediction['video_info']
            print(f"\nInformación del Video:")
            print(f"   • Duración: {info.get('duration_seconds', 0):.2f} segundos")
            print(f"   • FPS: {info.get('fps', 0):.2f}")
            print(f"   • Resolución: {info.get('resolution', 'N/A')}")
            print(f"   • Total de frames: {info.get('total_frames', 0)}")
        
        # Resumen del análisis
        if 'analysis_summary' in prediction:
            summary = prediction['analysis_summary']
            print(f"\n🔍 Resumen del Análisis Visual:")
            print(f"   • Frames analizados: {summary.get('frames_analyzed', 0)}")
            print(f"   • Frames con fuego: {summary.get('frames_with_fire', 0)}")
            print(f"   • Porcentaje de detección: {summary.get('fire_detection_percentage', 0):.2f}%")
            print(f"   • Total de detecciones: {summary.get('total_detections', 0)}")
        
        # Análisis de audio
        if 'audio_analysis' in prediction:
            audio = prediction['audio_analysis']
            print(f"\n🔊 Análisis de Audio:")
            
            if 'error' in audio:
                print(f"   Error: {audio['error']}")
            elif 'message' in audio:
                print(f"   {audio['message']}")
            else:
                if 'audio_duration_seconds' in audio:
                    print(f"   • Duración del audio: {audio['audio_duration_seconds']:.2f} segundos")
                
                if 'primary_classification' in audio:
                    primary = audio['primary_classification']
                    print(f"   • Clasificación principal: {primary['label']}")
                    print(f"   • Confianza: {primary['confidence']:.2%}")
                
                if 'top_classifications' in audio:
                    print(f"\n   Top clasificaciones de audio:")
                    for j, classification in enumerate(audio['top_classifications'][:5], 1):
                        print(f"      {j}. {classification['label']}: {classification['confidence']:.2%}")
        
        # Detecciones visuales
        if 'detections' in prediction and prediction['detections']:
            print(f"\nDetecciones Visuales (mostrando primeras 5):")
            for j, detection in enumerate(prediction['detections'][:5], 1):
                frame = detection.get('frame', 0)
                timestamp = detection.get('timestamp', 0)
                detections_in_frame = detection.get('detections', [])
                
                print(f"\n   Frame {frame} (t={timestamp:.2f}s):")
                for det in detections_in_frame:
                    print(f"      • {det['class']}: {det['confidence']:.2%}")
                    bbox = det.get('bbox', {})
                    if bbox:
                        print(f"        Bbox: ({bbox['x1']:.0f}, {bbox['y1']:.0f}) -> ({bbox['x2']:.0f}, {bbox['y2']:.0f})")


if __name__ == "__main__":
    
    # Configuración
    ENDPOINT_URL = "https://us-central1-aiplatform.googleapis.com/v1/projects/YOUR_PROJECT_ID/locations/us-central1/endpoints/YOUR_ENDPOINT_ID:predict"
    
    # Crear cliente
    client = VertexAIFireDetectionClient(ENDPOINT_URL)
    
    # EJEMPLO 1: Analizar un solo video
    print("\n" + "="*60)
    print("EJEMPLO 1: Analizar un video")
    print("="*60)
    
    video_url = "gs://your-bucket/videos/fire-test.mp4"
    
    try:
        result = client.predict_video_from_gcs(
            video_url=video_url,
            frame_interval=15,  # Analizar cada 15 frames
            max_detections=10,  # Máximo 10 detecciones
            analyze_audio=True,  # Analizar audio
            audio_top_k=5,  # Top 5 clasificaciones de audio
            timeout=300  # 5 minutos de timeout
        )
        
        print_video_results(result)
        
        # Guardar resultados en archivo JSON
        with open('detecciones_video.json', 'w') as f:
            json.dump(result, f, indent=2)
        print("\nResultados guardados en 'detecciones_video.json'")
        
    except Exception as e:
        print(f"Error: {e}")
    
    # EJEMPLO 2: Analizar una imagen
    print("\n" + "="*60)
    print("EJEMPLO 3: Analizar una imagen")
    print("="*60)
    
    image_url = "gs://your-bucket/images/fire-test.jpg"
    
    try:
        result = client.predict_image_from_gcs(image_url)
        
        if 'predictions' in result:
            for pred in result['predictions']:
                if 'detections' in pred:
                    print(f"\n🔥 Detecciones encontradas: {len(pred['detections'])}")
                    for det in pred['detections']:
                        print(f"   • {det['class']}: {det['confidence']:.2%}")
        
    except Exception as e:
        print(f"Error: {e}")
    
    # EJEMPLO 3: Solicitud REST pura (sin clase)
    print("\n" + "="*60)
    print("EJEMPLO 4: Solicitud REST directa")
    print("="*60)
    
    from google.auth import default
    from google.auth.transport.requests import Request
    
    credentials, project = default()
    credentials.refresh(Request())
    
    payload = {
        "instances": [
            {
                "video_url": "gs://your-bucket/videos/fire-test.mp4"
            }
        ],
        "parameters": {
            "frame_interval": 10,
            "max_detections": 50
        }
    }
    
    headers = {
        "Authorization": f"Bearer {credentials.token}",
        "Content-Type": "application/json"
    }
    
    response = requests.post(
        ENDPOINT_URL,
        headers=headers,
        json=payload,
        timeout=300
    )
    
    if response.status_code == 200:
        result = response.json()
        print("Solicitud exitosa")
        print(json.dumps(result, indent=2))
    else:
        print(f"Error {response.status_code}: {response.text}")