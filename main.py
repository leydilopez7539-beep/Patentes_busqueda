"""
Implementación de un índice de búsqueda vectorial basado en HNSW 
para la recuperación semántica avanzada de patentes.

"""

import os
import time
import numpy as np
import hnswlib
import pandas as pd
from fastapi import FastAPI, Depends, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, Integer, String
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from sentence_transformers import SentenceTransformer

# ==========================================
# 1. MOTOR VECTORIAL E INTELIGENCIA ARTIFICIAL
# ==========================================
class VectorEngine:
    def __init__(self, dimension: int = 384):
        self.index = hnswlib.Index(space='cosine', dim=dimension)
        self.index.init_index(max_elements=20000, ef_construction=200, M=16)
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ IA y Motor HNSW base cargados.")

    def encode(self, text: str):
        return self.model.encode([text])

# ==========================================
# 2. BASE DE DATOS RELACIONAL (SQLITE)
# ==========================================
DB_URL = "sqlite:///./sistema_innovacion.db"
engine = create_engine(DB_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

class PatenteDB(Base):
    __tablename__ = 'patentes'
    id = Column(Integer, primary_key=True, index=True)
    titulo = Column(String)
    descripcion = Column(String)

Base.metadata.create_all(bind=engine)

# ==========================================
# 3. MODELOS DE DATOS (Para recibir información web)
# ==========================================
class PatenteCreate(BaseModel):
    titulo: str
    descripcion: str

# ==========================================
# 4. APLICACIÓN BACKEND
# ==========================================
app = FastAPI(title="Motor Semántico de Patentes")
vector_engine = VectorEngine()

def get_db():
    db = SessionLocal()
    try: yield db
    finally: db.close()

@app.on_event("startup")
def startup_event():
    db = SessionLocal()
    
    if db.query(PatenteDB).count() == 0 and os.path.exists("dataset_patentes.csv"):
        print("⏳ Base de datos vacía. Cargando datos desde CSV a SQL...")
        df = pd.read_csv("dataset_patentes.csv")
        for _, row in df.iterrows():
            p = PatenteDB(titulo=row['titulo'], descripcion=row['descripcion'])
            db.add(p)
        db.commit()
        print("✅ Datos guardados en SQLite.")

    patentes = db.query(PatenteDB).all()
    total_patentes = len(patentes)
    
    if total_patentes > 0:
        print(f"⏳ Construyendo grafo HNSW en RAM para {total_patentes} patentes...")
        textos = [f"{p.titulo} {p.descripcion}" for p in patentes]
        ids = [p.id for p in patentes]
        
        vectores = vector_engine.model.encode(textos)
        vector_engine.index.add_items(vectores, np.array(ids))
        print("✅ Motor vectorial HNSW rehidratado y LISTO para buscar.")
    db.close()

# --- NUEVO ENDPOINT PARA REGISTRAR DESDE LA WEB ---
@app.post("/api/patentes")
def registrar_patente(patente: PatenteCreate, db: Session = Depends(get_db)):
    try:
        # 1. Guardar en SQLite
        p = PatenteDB(titulo=patente.titulo, descripcion=patente.descripcion)
        db.add(p)
        db.commit()
        db.refresh(p)
        
        # 2. Generar Vector y guardar en HNSW
        vec = vector_engine.encode(f"{p.titulo} {p.descripcion}")
        vector_engine.index.add_items(vec, np.array([p.id]))
        
        return {"status": "success", "id": p.id, "mensaje": "Patente indexada correctamente"}
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/buscar")
def buscar_patentes(query: str, k: int = 6, db: Session = Depends(get_db)):
    start = time.perf_counter()
    
    elementos_en_grafo = vector_engine.index.element_count
    if elementos_en_grafo == 0:
        return {"latencia_ms": 0, "resultados": []}
    
    k_real = min(k, elementos_en_grafo)
    vec = vector_engine.encode(query)
    labels, dists = vector_engine.index.knn_query(vec, k=k_real)
    
    resultados = []
    for label, dist in zip(labels[0], dists[0]):
        p = db.query(PatenteDB).get(int(label))
        if p:
            resultados.append({
                "id": p.id,
                "titulo": p.titulo,
                "descripcion": p.descripcion,
                "similitud": round((1 - float(dist)) * 100, 1)
            })
            
    latencia_ms = round((time.perf_counter() - start) * 1000, 2)
    return {
        "latencia_ms": latencia_ms,
        "resultados": resultados
    }

# ==========================================
# 5. INTERFAZ GRÁFICA (ACTUALIZADA CON PANEL DE REGISTRO)
# ==========================================
@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    return """
    <!DOCTYPE html>
    <html lang="es">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Buscador Semántico de Patentes</title>
        <script src="https://cdn.tailwindcss.com"></script>
        <script src="https://unpkg.com/vue@3/dist/vue.global.js"></script>
        <style>
            body { background-color: #0f172a; color: #f8fafc; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
            .glass-panel { background: rgba(30, 41, 59, 0.7); border: 1px solid rgba(51, 65, 85, 0.8); backdrop-filter: blur(10px); }
            .gradient-text { background: linear-gradient(to right, #38bdf8, #818cf8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
            .tab-active { border-bottom: 2px solid #818cf8; color: #818cf8; font-weight: bold; }
        </style>
    </head>
    <body>
        <div id="app" class="max-w-5xl mx-auto p-6 min-h-screen flex flex-col gap-6">
            
            <header class="glass-panel p-6 rounded-2xl shadow-xl border-t-4 border-t-indigo-500">
                <h1 class="text-3xl font-extrabold tracking-tight mb-2">Motor de Recuperación Semántica <span class="gradient-text">HNSW</span></h1>
                <p class="text-slate-400 text-sm mb-4">Sistema de gestión de innovación tecnológica basado en Inteligencia Artificial.</p>
                <div class="bg-slate-900/50 p-3 rounded-lg inline-block border border-slate-700">
                    <p class="text-xs text-slate-300"><span class="font-bold text-indigo-400">Autores:</span> Elias Joshimar Valdez Salamanca & Leidy Madu Lopez Mamani</p>
                </div>
            </header>

            <div class="flex gap-6 border-b border-slate-700 px-4">
                <button @click="vistaActual = 'buscar'" class="pb-3 px-2 transition" :class="{'tab-active': vistaActual === 'buscar', 'text-slate-400': vistaActual !== 'buscar'}">
                    🔍 Búsqueda Semántica
                </button>
                <button @click="vistaActual = 'registrar'" class="pb-3 px-2 transition" :class="{'tab-active': vistaActual === 'registrar', 'text-slate-400': vistaActual !== 'registrar'}">
                    ➕ Registrar Nueva Patente
                </button>
            </div>

            <div v-show="vistaActual === 'buscar'" class="flex flex-col gap-6 transition-all duration-500">
                <section class="glass-panel p-6 rounded-2xl shadow-lg">
                    <label class="block text-sm font-semibold text-slate-300 mb-3">Ingrese el concepto tecnológico a buscar:</label>
                    <div class="flex gap-4">
                        <input v-model="query" @keyup.enter="buscar" type="text" placeholder="Ej: Dispositivos para limpiar el mar..." 
                               class="w-full bg-slate-900 text-white border border-slate-600 rounded-xl p-4 focus:outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/50 transition">
                        <button @click="buscar" :disabled="cargandoBusqueda" 
                                class="bg-indigo-600 hover:bg-indigo-500 text-white px-8 py-4 rounded-xl font-bold transition shadow-lg w-48">
                            <span v-if="!cargandoBusqueda">Buscar</span>
                            <span v-else>Procesando...</span>
                        </button>
                    </div>
                </section>

                <section v-if="busquedaRealizada" class="flex-1 flex flex-col gap-4">
                    <div class="flex items-center justify-between bg-slate-800/50 p-4 rounded-xl border border-slate-700">
                        <div class="text-sm"><span class="text-slate-400">Complejidad algorítmica:</span> <span class="font-mono text-emerald-400 font-bold">O(log N)</span></div>
                        <div class="text-sm"><span class="text-slate-400">Latencia de recuperación:</span> <span class="font-mono text-amber-400 font-bold ml-1">{{ metricas.latencia }} ms</span></div>
                    </div>
                    <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
                        <div v-for="res in resultados" :key="res.id" class="glass-panel p-5 rounded-xl hover:border-indigo-500/50 transition cursor-default flex flex-col h-full">
                            <div class="flex justify-between items-start mb-3">
                                <span class="text-xs font-mono bg-slate-900 text-slate-400 px-2 py-1 rounded border border-slate-700">ID DB: #{{ res.id }}</span>
                                <span class="text-xs font-bold px-2 py-1 rounded" :class="res.similitud > 50 ? 'bg-emerald-500/20 text-emerald-400 border border-emerald-500/30' : 'bg-amber-500/20 text-amber-400 border border-amber-500/30'">
                                    Similitud: {{ res.similitud }}%
                                </span>
                            </div>
                            <h3 class="text-lg font-bold text-slate-100 mb-2 leading-tight">{{ res.titulo }}</h3>
                            <p class="text-slate-400 text-sm leading-relaxed flex-1">{{ res.descripcion }}</p>
                        </div>
                    </div>
                </section>
            </div>

            <div v-show="vistaActual === 'registrar'" class="glass-panel p-8 rounded-2xl shadow-lg transition-all duration-500 max-w-2xl mx-auto w-full mt-4 border border-slate-700">
                <h2 class="text-xl font-bold text-slate-200 mb-6">Ingreso de Nueva Propiedad Intelectual</h2>
                
                <div v-if="mensajeRegistro" class="mb-6 p-4 rounded-lg bg-emerald-500/20 border border-emerald-500/30 text-emerald-400 font-bold text-center">
                    {{ mensajeRegistro }}
                </div>

                <div class="space-y-5">
                    <div>
                        <label class="block text-sm text-slate-400 mb-2">Título de la Patente</label>
                        <input v-model="nuevaPatente.titulo" type="text" placeholder="Ej: Motor de Propulsión Iónica" class="w-full bg-slate-900 border border-slate-700 rounded-lg p-3 focus:outline-none focus:border-indigo-500 text-white">
                    </div>
                    <div>
                        <label class="block text-sm text-slate-400 mb-2">Descripción Técnica (Abstract)</label>
                        <textarea v-model="nuevaPatente.descripcion" rows="4" placeholder="Describa el funcionamiento y aplicación tecnológica..." class="w-full bg-slate-900 border border-slate-700 rounded-lg p-3 focus:outline-none focus:border-indigo-500 text-white"></textarea>
                    </div>
                    <button @click="registrar" :disabled="cargandoRegistro" class="w-full bg-emerald-600 hover:bg-emerald-500 text-white py-3 rounded-lg font-bold transition shadow-lg mt-2">
                        <span v-if="!cargandoRegistro">Registrar e Indexar Patente</span>
                        <span v-else>Generando Embedding e indexando...</span>
                    </button>
                </div>
            </div>

        </div>

        <script>
            const { createApp, ref } = Vue;
            createApp({
                setup() {
                    const vistaActual = ref('buscar');
                    
                    // Variables Búsqueda
                    const query = ref('');
                    const resultados = ref([]);
                    const metricas = ref({ latencia: 0 });
                    const busquedaRealizada = ref(false);
                    const cargandoBusqueda = ref(false);

                    // Variables Registro
                    const nuevaPatente = ref({ titulo: '', descripcion: '' });
                    const cargandoRegistro = ref(false);
                    const mensajeRegistro = ref('');

                    const buscar = async () => {
                        if (!query.value.trim()) return;
                        cargandoBusqueda.value = true;
                        try {
                            const response = await fetch(`/api/buscar?query=${encodeURIComponent(query.value)}&k=6`);
                            if (!response.ok) throw new Error("Error del servidor");
                            const data = await response.json();
                            resultados.value = data.resultados;
                            metricas.value.latencia = data.latencia_ms;
                            busquedaRealizada.value = true;
                        } catch (error) {
                            console.error("Error:", error);
                        } finally {
                            cargandoBusqueda.value = false;
                        }
                    };

                    const registrar = async () => {
                        if (!nuevaPatente.value.titulo || !nuevaPatente.value.descripcion) {
                            alert("Por favor complete título y descripción.");
                            return;
                        }
                        cargandoRegistro.value = true;
                        mensajeRegistro.value = '';
                        
                        try {
                            const response = await fetch("/api/patentes", {
                                method: "POST",
                                headers: { "Content-Type": "application/json" },
                                body: JSON.stringify(nuevaPatente.value)
                            });
                            const data = await response.json();
                            
                            if (response.ok) {
                                mensajeRegistro.value = `¡Éxito! Patente indexada correctamente (ID: #${data.id}). Ya puede buscarla semánticamente.`;
                                nuevaPatente.value = { titulo: '', descripcion: '' };
                                setTimeout(() => { mensajeRegistro.value = ''; vistaActual.value = 'buscar'; }, 4000);
                            } else {
                                alert("Error al registrar patente.");
                            }
                        } catch (error) {
                            console.error("Error:", error);
                        } finally {
                            cargandoRegistro.value = false;
                        }
                    };

                    return { vistaActual, query, resultados, metricas, busquedaRealizada, cargandoBusqueda, nuevaPatente, cargandoRegistro, mensajeRegistro, buscar, registrar };
                }
            }).mount('#app');
        </script>
    </body>
    </html>
    """

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)