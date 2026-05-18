# Fase 1 de la metodología: obtención y definición de la fuente de datos

## Contexto y propósito de la fase
La primera fase metodológica del proyecto de detección y segmentación de tumores cerebrales establece una decisión fundacional: definir de manera explícita y defendible de dónde se extraerán los datos con los que se construirá el primer ciclo de experimentación. Esta fase no se limita a una actividad de descarga; se trata de un proceso técnico y científico que condiciona la validez de los resultados, la reproducibilidad del trabajo y la viabilidad de los siguientes componentes del pipeline, incluyendo el preprocesamiento, la segmentación basada en MorphSnakes y la evaluación cuantitativa.

Dentro de ese marco, el equipo determina que la fuente inicial de datos será el **Figshare Brain Tumor Dataset (Cheng)**. Esta selección responde a criterios de oportunidad metodológica: tamaño manejable para iteraciones rápidas, disponibilidad pública, estructura etiquetada por tipo de tumor y presencia de información de delimitación tumoral en formato utilizable para experimentación de segmentación. La fase queda orientada a construir una base sólida que permita demostrar trazabilidad de datos, consistencia de anotaciones y control de sesgos tempranos, antes de escalar hacia colecciones de mayor complejidad clínica y volumétrica.

## Justificación de la fuente seleccionada
La elección de Figshare se formula como una decisión de arranque controlado. El proyecto necesita una primera plataforma de entrenamiento metodológico donde el equipo pueda validar hipótesis, depurar errores de ingeniería y estandarizar criterios de análisis sin incurrir en costos computacionales altos ni en tiempos extensos de preparación. Bajo ese criterio, el dataset ofrece una ventaja clara: concentra miles de imágenes MRI 2D T1 con contraste, con una organización suficientemente estructurada para iniciar de inmediato tareas de limpieza, estandarización y evaluación.

La fuente seleccionada también permite una narrativa académica clara para sustentar la metodología ante revisores o asesores: existe una procedencia conocida, una estructura documentada y un uso frecuente en estudios introductorios de clasificación y segmentación tumoral. Esto facilita la comparación de resultados preliminares con trabajos previos y aporta una línea base defendible para la Fase 1. El equipo no afirma que Figshare sea el destino final del proyecto, sino el punto de partida más eficiente para la calibración técnica y metodológica.

## Procedencia de los datos y alcance de extracción
En esta fase, la extracción de datos se centra en el repositorio oficial de Figshare asociado al dataset de tumores cerebrales desarrollado por Cheng y colaboradores. El conjunto contiene imágenes de resonancia magnética cerebral, organizadas en archivos `.mat`, e incluye etiquetas de clase tumoral y elementos de delimitación tumoral que permiten construir máscaras binarias para tareas de segmentación.

El alcance de extracción se define con precisión para evitar ambigüedad operativa. La fase contempla:
- Descarga del conjunto oficial completo desde la fuente primaria.
- Verificación de integridad por archivo y total de registros.
- Trazabilidad mínima por elemento: identificador del caso, clase asociada, dimensiones de imagen y estado de máscara.
- Registro de cualquier inconsistencia detectada (archivos corruptos, metadatos faltantes, diferencias de resolución).

Al delimitar el alcance de extracción, el equipo evita incorporar fuentes secundarias o mezclas no controladas durante la Fase 1. Este criterio favorece consistencia interna y permite atribuir resultados de manera transparente a una sola procedencia de datos.

## Criterios metodológicos para validar la extracción
La extracción no se considera concluida únicamente por el hecho de haber descargado archivos. La fase exige criterios de validación explícitos para aceptar el dataset como base experimental. Los criterios definidos son los siguientes:
- **Completitud**: disponibilidad de la totalidad de archivos esperados según la descripción oficial.
- **Legibilidad**: capacidad de lectura programática de los `.mat` sin errores sistemáticos.
- **Coherencia estructural**: presencia consistente de campos clave (imagen, etiqueta, borde o máscara tumoral).
- **Coherencia dimensional**: detección y clasificación de resoluciones distintas para planificar normalización.
- **Coherencia semántica**: correspondencia entre etiqueta declarada y estructura del registro.

Si cualquiera de esos criterios falla de forma significativa, la metodología establece que la fase no puede cerrarse y requiere un ciclo de corrección. Esto puede implicar redescarga parcial, descarte justificado de casos anómalos o redefinición de reglas de ingestión.

## Relación entre la fuente de datos y MorphSnakes
La selección de Figshare no se entiende solo en términos de disponibilidad, sino de compatibilidad con el método principal de segmentación que se desea utilizar en etapas posteriores: MorphSnakes. En términos metodológicos, MorphSnakes demanda imágenes con bordes distinguibles y una estrategia clara de inicialización y ajuste de parámetros. Contar con delimitaciones tumorales y etiquetas estructuradas en Fase 1 permite diseñar ese ajuste con mayor control.

El valor de esta relación es doble. Por un lado, habilita una calibración reproducible de los hiperparámetros de segmentación sobre un volumen de datos razonable. Por otro lado, permite establecer criterios de evaluación temprana con métricas como Dice e IoU en condiciones estables. En una fase inicial, esa estabilidad es preferible a la complejidad excesiva de un entorno multimodal 3D, donde un error de ingeniería puede quedar oculto por la magnitud del pipeline.

## Riesgos asociados a la fuente y estrategia de contención
Toda decisión de fuente implica riesgos. La metodología de Fase 1 los reconoce explícitamente para evitar conclusiones infladas o extrapolaciones no justificadas. Los riesgos más relevantes son:
- Dependencia de imágenes 2D y modalidad única, lo que limita la representación de la complejidad clínica real.
- Potencial desbalance entre clases, que puede sesgar métricas globales.
- Ausencia de casos normales en proporción comparable, lo que condiciona objetivos de clasificación diferencial.
- Riesgo de atajos de aprendizaje por artefactos del dataset.

La estrategia de contención se integra desde esta fase y no se pospone. Se establecen acciones preventivas: partición estratificada por clase, análisis descriptivo previo al entrenamiento, control de calidad visual por muestreo y documentación de supuestos de generalización. Además, queda definida una cláusula metodológica: los hallazgos de Fase 1 son válidos como evidencia de factibilidad técnica, no como validación clínica final.

## Entregables de la Fase 1
Para cerrar la fase, el equipo define entregables verificables que puedan auditarse:
- Documento de procedencia de datos con URL de fuente primaria, fecha de extracción y responsable.
- Inventario de archivos con conteos por clase y estado de integridad.
- Registro de incidencias de ingestión y decisiones de limpieza.
- Especificación de formato interno de trabajo (estructura de carpetas y convenciones de nombres).
- Informe de riesgos de datos con plan de mitigación inicial.

La existencia de estos entregables evita que la fase quede en una decisión verbal. La metodología exige que la elección de fuente se transforme en evidencia concreta y reproducible.

## Criterios de aceptación y cierre
La fase se considera aceptada cuando se cumplen simultáneamente las siguientes condiciones:
- El dataset oficial seleccionado se encuentra completamente disponible y legible.
- Existe trazabilidad documental suficiente para reproducir la extracción.
- Se dispone de un diagnóstico de calidad inicial de los datos.
- Se han definido riesgos, límites de inferencia y plan de mitigación.
- El conjunto resultante está listo para alimentar la siguiente fase de preprocesamiento.

El cierre de Fase 1 no marca el fin del análisis sobre datos, sino el inicio de una disciplina continua de control de calidad. La metodología reconoce que la calidad de un sistema de IA no mejora en etapas avanzadas si el origen de datos no fue gestionado con rigor desde el primer paso.

## Conclusión de la fase
Desde una perspectiva académica y metodológica, la decisión de extraer datos desde Figshare en Fase 1 es coherente con el estado del proyecto y con el objetivo de construir una línea base sólida para segmentación de tumores cerebrales. La fuente elegida permite desarrollar capacidades técnicas, documentar procedimientos y producir evidencia reproducible sin comprometer tiempos de avance.

La fase prioriza control, trazabilidad y claridad científica. Bajo esa lógica, el proyecto inicia sobre una base factible y defendible, donde la discusión de resultados podrá sostenerse en datos conocidos, criterios explícitos y entregables auditables. Esta estructura es la que permitirá, en fases posteriores, escalar con mayor confianza hacia datasets más complejos y contextos de validación externa sin perder continuidad metodológica.

