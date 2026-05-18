# Metodología UML - Proyecto de Detección de Tumores Cerebrales

## 1) Objetivo
Definir una metodología técnica, trazable y ejecutable para construir un sistema de detección/segmentación de tumores cerebrales con énfasis en `MorphSnakes`, desde la obtención de datos hasta el despliegue final.

## 2) Alcance del proceso
- Modalidad inicial objetivo: MRI cerebral (T1, T1c, T2, FLAIR).
- Resultado del sistema: segmentación del tumor, métricas (Dice/IoU/Hausdorff), reporte de inferencia y paquete desplegable.
- Estado actual: dataset no definido; la metodología contempla selección y homologación posterior.

## 3) Actores principales
- Investigador de IA
- Ingeniero de Datos
- MLOps/DevOps
- Médico Radiólogo (validador)
- Sistema de Almacenamiento de Imágenes
- Sistema de Inferencia en Producción

## 4) Casos de uso relevantes (de extremo a extremo)
- CU-01: Obtener y registrar datasets candidatos.
- CU-02: Validar calidad y cumplimiento de datos (formato, anonimización, etiquetas).
- CU-03: Preprocesar imágenes (normalización, skull stripping opcional, resampling).
- CU-04: Ejecutar segmentación con MorphSnakes (baseline y ajustes).
- CU-05: Entrenar/comparar modelos complementarios (opcional: U-Net u otros).
- CU-06: Evaluar resultados con métricas clínicas y técnicas.
- CU-07: Versionar artefactos (datos/modelo/configuración).
- CU-08: Desplegar servicio de inferencia.
- CU-09: Monitorear desempeño y deriva.
- CU-10: Reentrenar y reversionar.

## 5) Diagrama de Casos de Uso (UML)
```plantuml
@startuml
left to right direction
actor "Investigador IA" as AI
actor "Ingeniero de Datos" as DE
actor "MLOps/DevOps" as OPS
actor "Médico Radiólogo" as RAD
actor "Sistema de Almacenamiento" as STORE
actor "Servicio Clínico" as CLIN

rectangle "Plataforma Detección Tumor Cerebral" {
  usecase "CU-01\nObtener datasets" as UC1
  usecase "CU-02\nValidar calidad/anonimización" as UC2
  usecase "CU-03\nPreprocesar MRI" as UC3
  usecase "CU-04\nSegmentar con MorphSnakes" as UC4
  usecase "CU-05\nEntrenar/comparar modelos" as UC5
  usecase "CU-06\nEvaluar métricas" as UC6
  usecase "CU-07\nVersionar artefactos" as UC7
  usecase "CU-08\nDesplegar inferencia" as UC8
  usecase "CU-09\nMonitorear en producción" as UC9
  usecase "CU-10\nReentrenar" as UC10
}

DE --> UC1
DE --> UC2
DE --> UC3
AI --> UC4
AI --> UC5
AI --> UC6
RAD --> UC6
AI --> UC7
OPS --> UC7
OPS --> UC8
CLIN --> UC8
OPS --> UC9
AI --> UC10
STORE --> UC1
STORE --> UC3

UC4 .> UC3 : <<include>>
UC5 .> UC3 : <<include>>
UC6 .> UC4 : <<include>>
UC6 .> UC5 : <<extend>>
UC8 .> UC7 : <<include>>
UC10 .> UC9 : <<triggered by>>
@enduml
```

## 6) Diagrama de Actividades (pipeline general)
```plantuml
@startuml
start
:Definir objetivo clínico y criterios de éxito;
:Identificar datasets candidatos;
if (Dataset seleccionado?) then (Sí)
  :Ingesta y catalogación;
else (No)
  :Solicitar fuentes adicionales;
  stop
endif

:Control de calidad y anonimización;
if (Cumple calidad mínima?) then (Sí)
  :Preprocesamiento MRI;
  :Segmentación baseline con MorphSnakes;
  :Entrenamiento/comparativa de modelos adicionales;
  :Evaluación técnica + validación clínica;
  if (Cumple umbrales?) then (Sí)
    :Empaquetado y versionado;
    :Despliegue en staging;
    :Pruebas de integración;
    if (Aprobado en staging?) then (Sí)
      :Despliegue producción;
      :Monitoreo y alertas;
      :Ciclo de mejora/reentrenamiento;
    else (No)
      :Ajustar configuración/modelo;
    endif
  else (No)
    :Ajustar preprocesamiento y/o modelo;
  endif
else (No)
  :Depurar datos y repetir ingesta;
endif
stop
@enduml
```

## 7) Diagrama de Componentes (arquitectura lógica)
```plantuml
@startuml
package "Data Layer" {
  [Dataset Registry]
  [Raw MRI Storage]
  [Processed MRI Storage]
}

package "ML Layer" {
  [Preprocessing Service]
  [MorphSnakes Segmentation]
  [Model Training Service]
  [Evaluation Service]
  [Model Registry]
}

package "Serving Layer" {
  [Inference API]
  [Report Generator]
  [Monitoring/Drift Service]
}

[Dataset Registry] --> [Preprocessing Service]
[Raw MRI Storage] --> [Preprocessing Service]
[Preprocessing Service] --> [Processed MRI Storage]
[Processed MRI Storage] --> [MorphSnakes Segmentation]
[Processed MRI Storage] --> [Model Training Service]
[MorphSnakes Segmentation] --> [Evaluation Service]
[Model Training Service] --> [Evaluation Service]
[Evaluation Service] --> [Model Registry]
[Model Registry] --> [Inference API]
[Inference API] --> [Report Generator]
[Inference API] --> [Monitoring/Drift Service]
@enduml
```

## 8) Diagrama de Despliegue (UML)
```plantuml
@startuml
node "Workstation Investigación" as WS {
  artifact "Notebooks/Experimentos"
  artifact "Pipelines de Entrenamiento"
}

node "Servidor de Datos" as DS {
  database "MRI Storage"
  database "Metadata/Labels DB"
}

node "CI/CD + Registry" as CICD {
  artifact "Container Registry"
  artifact "Model Registry"
}

node "Cluster Producción" as PROD {
  node "API Pod" {
    artifact "Inference API"
  }
  node "Worker Pod" {
    artifact "Preprocessing + MorphSnakes"
  }
  node "Monitoring Pod" {
    artifact "Logs/Metrics/Drift"
  }
}

WS --> DS : Ingesta/Curación
WS --> CICD : Push modelos/imagenes
CICD --> PROD : Deploy automatizado
PROD --> DS : Lectura de estudios
@enduml
```

## 9) Criterios de salida por fase
- Datos: dataset aprobado con trazabilidad y metadatos mínimos.
- Modelado: baseline MorphSnakes reproducible con configuración versionada.
- Evaluación: métricas acordadas y validación clínica documentada.
- Despliegue: API funcional, monitoreo activo, y estrategia de rollback.

## 10) Próximos entregables recomendados
- Definir plantilla de selección de dataset (calidad, sesgo, licencia, cobertura clínica).
- Formalizar umbrales de aceptación (Dice/IoU/sensibilidad/especificidad).
- Diseñar contrato de API de inferencia (entrada DICOM/NIfTI, salida máscara y reporte).
