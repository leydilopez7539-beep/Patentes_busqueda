import pandas as pd
import random
import time

tecnologias = [
    "Sistema de Inteligencia Artificial", "Membrana de Grafeno", 
    "Procesador Cuántico", "Red Neuronal Convolucional", 
    "Turbina Aerodinámica", "Nanobots Médicos", 
    "Batería de Estado Sólido", "Sensor IoT"
]

aplicaciones = [
    "para diagnóstico oncológico", "para purificación de aguas residuales",
    "en optimización de redes eléctricas", "para vehículos autónomos",
    "aplicado a la agricultura de precisión", "para almacenamiento de energía"
]

metodos = [
    "utilizando aprendizaje profundo (deep learning).",
    "basado en la resonancia de plasmones superficiales.",
    "mediante el uso de aleaciones de titanio-níquel.",
    "aprovechando el entrelazamiento cuántico."
]

def generar_patente_sintetica():
    tech = random.choice(tecnologias)
    app = random.choice(aplicaciones)
    met = random.choice(metodos)
    
    # Añadimos un código serial único para evitar duplicados exactos
    codigo_serial = f"PT-{random.randint(100000, 999999)}"
    titulo = f"[{codigo_serial}] {tech} {app}"
    
    descripcion = f"La presente invención describe un {tech.lower()} diseñado {app}, {met} Mejora la eficiencia en un {random.randint(15, 85)}%."
    return {"titulo": titulo, "descripcion": descripcion}

if __name__ == "__main__":
    cantidad = 5000  # Generaremos 5,000 patentes para la prueba
    print(f"Generando {cantidad} patentes sintéticas...")
    inicio = time.time()
    
    datos = [generar_patente_sintetica() for _ in range(cantidad)]
    
    # Eliminamos el subset=['titulo'] para que evalúe toda la fila
    df = pd.DataFrame(datos).drop_duplicates()
    df.to_csv("dataset_patentes.csv", index=False)
    
    print(f"¡Listo! Archivo 'dataset_patentes.csv' creado en {round(time.time() - inicio, 2)} segundos con {len(df)} registros.")