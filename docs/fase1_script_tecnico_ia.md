# Fase 1 de la metodología (versión técnica IA): adquisición controlada del dataset de origen

## Objetivo técnico de la fase
La Fase 1 tiene como objetivo formalizar la adquisición de datos que alimentará el pipeline de IA para detección y segmentación de tumores cerebrales. En esta etapa se fija una única fuente de verdad para el arranque experimental, se instrumenta la trazabilidad de ingestión y se define un protocolo de validación estructural que garantice que los datos son aptos para procesamiento automatizado. La fuente seleccionada es el **Figshare Brain Tumor Dataset (Cheng)**, y toda la cadena de experimentación inicial se ancla en esa procedencia.

Desde la perspectiva de ingeniería, la fase resuelve tres problemas críticos: origen confiable, repetibilidad de descarga y consistencia mínima del contenido. Sin esos tres elementos, cualquier métrica de segmentación obtenida en fases posteriores carecería de soporte técnico robusto. Por ello, la fase no se interpreta como una tarea logística, sino como un módulo de control de calidad temprano que reduce deuda técnica acumulada.

## Especificación de fuente y alcance
La fuente primaria se define por URL oficial de Figshare, versión pública disponible y licencia asociada. El alcance de adquisición considera exclusivamente archivos oficiales del dataset seleccionado, evitando mezcla con copias no verificadas o repositorios espejo que alteren metadatos. Cada archivo descargado debe poder asociarse a:
- Identificador de caso.
- Estructura `.mat` esperada.
- Clase tumoral declarada.
- Artefacto de delimitación (borde/máscara) cuando aplique.

El alcance no incluye, en esta fase, integración con datasets 3D multimodales externos. Esa restricción es deliberada: permite aislar variables, acelerar ciclos de prueba y validar el pipeline de lectura/análisis sobre un dominio controlado.

## Arquitectura de ingestión propuesta
Para garantizar reproducibilidad, la fase define una arquitectura mínima de ingestión con separación de responsabilidades:
- **Capa de adquisición**: descarga controlada de archivos desde fuente primaria.
- **Capa de verificación**: checksum o validación de integridad de contenido descargado.
- **Capa de parsing**: lectura de `.mat` y extracción de campos relevantes.
- **Capa de normalización de metadatos**: serialización de información clave en esquema tabular.
- **Capa de auditoría**: registro de incidencias y estado de procesamiento por archivo.

La adopción de esta arquitectura evita pipelines monolíticos difíciles de depurar. Además, facilita que la fase pueda ejecutarse múltiples veces con resultados equivalentes, condición indispensable para trabajos académicos y para trazabilidad de modelos.

## Contrato de datos de entrada y salida
La fase define un contrato explícito para impedir ambigüedades entre módulos:
- **Entrada**: archivo `.mat` bruto proveniente de Figshare.
- **Salida mínima**:
  - `image_array`: matriz de intensidades 2D.
  - `class_label`: etiqueta categórica del tumor.
  - `mask_array` o representación derivable desde borde tumoral.
  - `patient_or_case_id`: identificador disponible en el registro.
  - `shape`: dimensiones originales.
  - `ingestion_status`: estado de éxito/error.

La salida debe almacenarse en un formato intermedio consistente con etapas futuras (por ejemplo, estructuras `numpy` y tabla de metadatos en `csv/parquet`). Cualquier archivo que no cumpla contrato se marca como inválido y se documenta en el log de auditoría.

## Reglas de calidad de datos en Fase 1
La calidad no se evalúa solo por cantidad de archivos, sino por conformidad con reglas operativas. La fase adopta cinco reglas obligatorias:
- **R1 Completitud**: número de muestras leídas respecto al total esperado.
- **R2 Integridad estructural**: existencia de campos requeridos en `.mat`.
- **R3 Integridad numérica**: ausencia de valores no definidos que rompan operaciones básicas.
- **R4 Coherencia dimensional**: identificación de resoluciones y su distribución.
- **R5 Coherencia de etiqueta**: validación de etiquetas dentro del dominio permitido.

Estas reglas generan indicadores cuantitativos de calidad inicial. Si cualquiera cae por debajo del umbral acordado por el equipo, la fase permanece abierta y se ejecuta un ciclo de corrección.

## Preparación del dataset para segmentación con MorphSnakes
Aunque el entrenamiento/segmentación formal corresponde a fases posteriores, esta fase debe dejar listo el material para su uso inmediato en MorphSnakes. Por tanto, la salida de adquisición incorpora decisiones técnicas anticipadas:
- Homologación de tipo de dato de imagen (`float32` recomendado para procesamiento).
- Registro de intensidad mínima y máxima por imagen para normalización posterior.
- Representación explícita de máscara binaria en el mismo espacio de la imagen.
- Estructuración por particiones lógicas (`train`, `val`, `test`) sin fuga de información por caso.

El enfoque en MorphSnakes exige bordes y contornos manejables; por ello, la fase prioriza verificaciones visuales por muestreo y chequeos de consistencia máscara-imagen. Esta comprobación reduce riesgo de calibrar hiperparámetros sobre anotaciones defectuosas.

## Gestión de sesgo y límites de inferencia
La versión técnica reconoce límites estadísticos y clínicos del dataset seleccionado:
- Dominio 2D y modalidad única.
- Posible desbalance de clases por número de cortes.
- Representatividad geográfica e institucional acotada.

Para evitar conclusiones erróneas, la fase documenta que los resultados obtenidos con esta fuente describen desempeño en un entorno de prueba controlado y no equivalen a validación clínica generalizable. El protocolo incorpora medidas de control:
- Partición estratificada.
- Reporte de métricas por clase además de promedio global.
- Registro de supuestos de transferencia a dominios externos.

La presencia de estos controles desde Fase 1 fortalece el valor de los resultados y evita sobreinterpretación en presentaciones técnicas.

## Seguridad, licencia y cumplimiento documental
La adquisición de datos se enmarca en cumplimiento de licencia abierta declarada por la fuente (CC BY 4.0), con citación adecuada del recurso original. El protocolo incluye:
- Registro de versión/fecha de descarga.
- Conservación de referencia bibliográfica y URL fuente.
- Restricción de modificaciones sobre archivos crudos; cualquier transformación se guarda como derivado.

Este esquema protege la reproducibilidad y la transparencia del proyecto. Además, facilita auditorías futuras cuando se comparen resultados entre iteraciones o se integre un segundo dataset.

## Entregables técnicos obligatorios
La fase se cierra únicamente si se generan los siguientes entregables:
- `data_source_report.md`: documento de procedencia, licencia y parámetros de descarga.
- `ingestion_manifest.csv`: inventario por archivo con estado de parsing.
- `quality_report.md`: indicadores de R1 a R5 y incidencias.
- `metadata_table.parquet` o `csv`: catálogo estructurado de muestras válidas.
- `data_dictionary.md`: definición de campos y tipos.

Estos entregables funcionan como interfaz entre Fase 1 y Fase 2. Su ausencia implica bloqueo metodológico, ya que impediría trazabilidad y reproducibilidad en entrenamiento.

## Criterios de aceptación y readiness para la siguiente fase
La fase se acepta cuando:
- Al menos el umbral de completitud acordado está cumplido.
- No existen errores críticos de parsing pendientes.
- La consistencia de etiqueta y dimensiones está documentada.
- El conjunto validado puede leerse de extremo a extremo en un proceso automatizado.
- Se dispone de reporte de calidad y diccionario de datos.

Cumplidos esos criterios, el dataset queda marcado como `ready_for_preprocessing`. A partir de ese estado, la fase siguiente puede implementar normalización, aumento de datos y experimentación sistemática con MorphSnakes sin reabrir incertidumbres sobre origen y calidad de entrada.

## Conclusión técnica
La selección de Figshare para la Fase 1 responde a una estrategia de ingeniería incremental: maximizar control metodológico, minimizar fricción operativa y acelerar validación del pipeline base. El valor de esta decisión no reside únicamente en que el dataset sea ligero, sino en que permite estructurar una ingestión auditable, con contrato de datos explícito y reportes de calidad verificables.

Bajo este enfoque, la fase transforma una decisión de fuente en una infraestructura de confianza para el resto del proyecto. La IA de segmentación no parte de supuestos implícitos, sino de datos trazables, reglas operativas y criterios de aceptación objetivos. Esa disciplina técnica es la condición necesaria para escalar, en etapas posteriores, hacia datasets clínicamente más exigentes sin perder rigor ni continuidad experimental.

