"""
Asistente Visual Web
Ejecutar: python app.py
Abrir navegador: http://localhost:5000
"""

from flask import Flask, render_template, Response, jsonify, request
import cv2
from ultralytics import YOLO
import pyttsx3
import threading
import queue
import time
import os
import base64
from io import BytesIO
from PIL import Image
import numpy as np

app = Flask(__name__)

# ================= CONFIGURACIÓN =================
MODELO = 'yolov8n.pt'          # Modelo nano
CONFIANZA = 0.4                 # Umbral de confianza
CAMARA_INDICE = 1               # Cámara USB externa (cambia según tu caso)

# ================= INICIALIZACIONES =================
print("🚀 Iniciando Asistente Visual Web...")

# Cargar modelo YOLO
try:
    model = YOLO(MODELO)
    model.to('cpu')
    print("✅ Modelo YOLO cargado")
except Exception as e:
    print(f"❌ Error cargando modelo: {e}")
    model = None

# Inicializar voz (offline)
try:
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    engine.setProperty('volume', 0.9)
    print("✅ Síntesis de voz lista")
    
    # Cola para comandos de voz (para no bloquear)
    voz_queue = queue.Queue()
    
    def hablar_en_hilo(texto):
        """Ejecuta la síntesis de voz en un hilo separado"""
        def _hablar():
            engine.say(texto)
            engine.runAndWait()
        threading.Thread(target=_hablar, daemon=True).start()
    
    hablar = hablar_en_hilo
except Exception as e:
    print(f"⚠️ Error con voz: {e}")
    def hablar(texto):
        print(f"[Voz no disponible] {texto}")

# Inicializar cámara
def init_camera():
    cap = cv2.VideoCapture(CAMARA_INDICE, cv2.CAP_DSHOW)  # Forzar DirectShow
    if not cap.isOpened():
        return None

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Evitar acumulación de frames
    return cap


camera = init_camera()

# ================= FUNCIONES DE DETECCIÓN =================
def detectar_objetos(frame):
    """Detecta objetos en un frame y devuelve lista y imagen anotada"""
    if model is None:
        return [], frame
    
    results = model(frame, conf=CONFIANZA, verbose=False)
    objetos_detectados = []
    
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            nombre = model.names[cls]
            objetos_detectados.append({
                'nombre': nombre,
                'confianza': round(conf, 2)
            })
    
    # Obtener frame anotado
    annotated_frame = results[0].plot()
    
    return objetos_detectados, annotated_frame

def generar_frames():
    global camera
    
    while True:
        if camera is None:
            camera = init_camera()
            if camera is None:
                time.sleep(1)
                continue
        
        try:
            ret, frame = camera.read()
            if not ret:
                camera.release()
                camera = init_camera()
                time.sleep(0.5)
                continue
            
            # 🔥 NO DETECCIÓN AQUÍ
            annotated = frame

            # Codificar frame como JPEG
            ret, buffer = cv2.imencode('.jpg', annotated)
            if not ret:
                continue

            frame_bytes = buffer.tobytes()  # 🔥 ESTA LÍNEA ES OBLIGATORIA

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        except Exception as e:
            print(f"Error en streaming: {e}")
            time.sleep(0.1)


# ================= RUTAS WEB =================
@app.route('/')
def index():
    """Página principal"""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Streaming de video MJPEG"""
    return Response(generar_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/detectar', methods=['POST'])
def detectar():
    """Endpoint para detectar objetos en el frame actual"""
    global camera
    
    if camera is None:
        camera = init_camera()
        if camera is None:
            return jsonify({'error': 'Cámara no disponible'}), 500
    
    try:
        # Capturar frame actual
        ret, frame = camera.read()
        if not ret:
            return jsonify({'error': 'Error capturando imagen'}), 500
        
        # Detectar objetos
        objetos, annotated = detectar_objetos(frame)
        
        # Guardar imagen para debug
        cv2.imwrite('ultima_deteccion.jpg', annotated)
        
        # Preparar respuesta
        objetos_unicos = list(set([obj['nombre'] for obj in objetos]))
        
        if objetos_unicos:
            mensaje = f"He detectado: {', '.join(objetos_unicos)}"
        else:
            mensaje = "No he detectado objetos conocidos"
        
        # Hablar (en hilo separado)
        hablar(mensaje)
        
        return jsonify({
            'success': True,
            'objetos': objetos,
            'mensaje': mensaje,
            'objetos_unicos': objetos_unicos
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/capturar', methods=['GET'])
def capturar():
    """Captura y devuelve la imagen actual"""
    global camera
    
    if camera is None:
        camera = init_camera()
        if camera is None:
            return jsonify({'error': 'Cámara no disponible'}), 500
    
    ret, frame = camera.read()
    if not ret:
        return jsonify({'error': 'Error capturando'}), 500
    
    # Codificar como base64
    ret, buffer = cv2.imencode('.jpg', frame)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    
    return jsonify({
        'imagen': f'data:image/jpeg;base64,{img_base64}'
    })

@app.route('/cambiar_camara/<int:indice>', methods=['POST'])
def cambiar_camara(indice):
    """Cambia la cámara activa"""
    global camera, CAMARA_INDICE
    
    try:
        # Probar nueva cámara
        test_cap = cv2.VideoCapture(indice)
        if test_cap.isOpened():
            test_cap.release()
            
            # Cerrar cámara actual
            if camera:
                camera.release()
            
            # Abrir nueva cámara
            CAMARA_INDICE = indice
            camera = init_camera()
            
            return jsonify({
                'success': True,
                'mensaje': f'Cámara {indice} activada'
            })
        else:
            return jsonify({
                'success': False,
                'mensaje': f'Cámara {indice} no disponible'
            })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/listar_camaras', methods=['GET'])
def listar_camaras():
    """Lista todas las cámaras disponibles"""
    camaras = []
    for i in range(5):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            camaras.append({
                'indice': i,
                'tipo': 'Integrada' if i == 0 else 'USB',
                'disponible': True
            })
            cap.release()
        else:
            camaras.append({
                'indice': i,
                'tipo': 'Integrada' if i == 0 else 'USB',
                'disponible': False
            })
    
    return jsonify({
        'camaras': camaras,
        'actual': CAMARA_INDICE
    })

@app.route('/test_voz', methods=['POST'])
def test_voz():
    """Prueba la síntesis de voz"""
    data = request.json
    texto = data.get('texto', 'Hola, soy tu asistente visual')
    
    try:
        hablar(texto)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ================= INICIO =================
if __name__ == '__main__':
    print("\n" + "="*50)
    print("🌐 ASISTENTE VISUAL WEB")
    print("="*50)
    print("📸 Cámara seleccionada:", CAMARA_INDICE)
    print("🚀 Servidor iniciado en: http://localhost:5000")
    print("📱 Accede desde cualquier dispositivo en la red")
    print("="*50)
    
    # Ejecutar servidor
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)