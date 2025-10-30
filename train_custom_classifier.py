import tensorflow as tf
import numpy as np
import librosa
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from joblib import dump
import pathlib

# --- CONFIGURACIÓN DE RUTAS Y PARÁMETROS ---
# La ruta a tu modelo YAMNet guardado (SavedModel)
YAMNET_MODEL_PATH = 'lite-model_yamnet_classification_tflite_1.tflite'  
# La carpeta que contiene TODOS tus archivos de audio (.wav) para entrenamiento
# Ej: /home/pi/audio_data/ (Debe tener las subcarpetas de las 6 clases)
AUDIO_DATA_ROOT = 'path/to/your/custom_audio_data' 
FS = 16000
AUDIO_DURATION_SEC = 4.0

# Define las 6 clases exactas que entrenarás (DEBEN coincidir con tu Allowlist)
TARGET_CLASSES = [
    "Doorbell",
    "Smoke detector, smoke alarm",
    "Fire alarm",
    "Telephone bell ringing",
    "Water tap, faucet",
    "Baby cry, infant cry"
]

# --- 1. FUNCIÓN DE EXTRACCIÓN DE EMBEDDINGS ---
def extract_yamnet_embeddings(file_path, yamnet_model):
    """Carga, prepara y extrae el vector de embeddings de un solo clip de audio."""
    # Cargar y asegurar 16kHz
    audio, sr = librosa.load(file_path, sr=FS)
    
    # Pad o Truncate el audio a 4 segundos
    desired_samples = int(AUDIO_DURATION_SEC * FS)
    if len(audio) < desired_samples:
        audio = np.pad(audio, (0, desired_samples - len(audio)), 'constant')
    else:
        audio = audio[:desired_samples]
        
    # Convertir a tensor y obtener embeddings (yamnet_model es el extractor)
    audio_tensor = tf.constant(audio, dtype=tf.float32)
    # 
    # Usamos 'output_2' o el nombre correcto para los embeddings
    embedding = yamnet_model(audio_tensor)['output_2'].numpy()
    
    # GlobalAveragePooling para reducir la dimensión de tiempo (432, 1024) -> (1024)
    # MediaPipe ya lo hace, pero aquí lo forzamos para el clasificador ligero
    return np.mean(embedding, axis=0) 

# --- 2. PREPARACIÓN DEL DATASET ---
embeddings_list = []
labels_list = []

# Cargar el modelo YAMNet localmente para la extracción
yamnet_spec = tf.saved_model.load(YAMNET_MODEL_PATH)
yamnet_embedder = yamnet_spec.signatures['serving_default']

# Asume que tus archivos están en subdirectorios nombrados según las clases (e.g., 'Doorbell/clip1.wav')
audio_root = pathlib.Path(AUDIO_DATA_ROOT)

print("Iniciando extracción de embeddings...")
for class_name in TARGET_CLASSES:
    class_path = audio_root / class_name
    for audio_file in class_path.glob('*.wav'):
        try:
            embedding = extract_yamnet_embeddings(str(audio_file), yamnet_embedder)
            embeddings_list.append(embedding)
            labels_list.append(class_name)
        except Exception as e:
            print(f"Error procesando {audio_file}: {e}")

# Convertir listas a arrays de NumPy
X = np.array(embeddings_list)
le = LabelEncoder()
Y = le.fit_transform(labels_list)

# Guardar el LabelEncoder para usar en el script de inferencia (¡CRÍTICO!)
dump(le, 'label_encoder.joblib')

# Dividir para entrenamiento y validación
X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.2, random_state=42)
print(f"Dataset final: {X.shape[0]} muestras. Embedding size: {X.shape[1]}")

# --- 3. DISEÑO Y ENTRENAMIENTO DEL CLASIFICADOR LIGERO ---
NUM_CLASSES = len(le.classes_)

classifier_model = tf.keras.Sequential([
    # El input es el vector de embedding (ej. 1024 dimensiones)
    tf.keras.layers.Dense(units=128, activation='relu', input_shape=(X_train.shape[1],)),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(units=NUM_CLASSES, activation='softmax')
])

classifier_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Early Stopping para evitar el sobreajuste
early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

print("\nIniciando entrenamiento del clasificador ligero...")
history = classifier_model.fit(
    X_train,
    Y_train,
    epochs=100, 
    batch_size=32,
    validation_data=(X_val, Y_val),
    callbacks=[early_stop],
    verbose=1
)
print("Entrenamiento completado.")

# --- 4. CUANTIZACIÓN Y GUARDADO ---
# El clasificador ligero se guarda en formato .h5, luego se cuantiza y se convierte a TFLite
MODEL_NAME = 'custom_home_classifier'
classifier_model.save(f'{MODEL_NAME}.h5')

# --- Generación del TFLite (requiere que el modelo se haya guardado y cargado) ---
# TFLite conversion and quantization logic goes here (as discussed previously)
# ... The final TFLite model will replace the YAMNET model in your inference script.