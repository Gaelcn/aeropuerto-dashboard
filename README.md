# Aeropuerto: ¿dónde conviene reforzar para reducir los retrasos?

Proyecto final de **Análisis y Exploración de Datos (INC-2505)**, Instituto Tecnológico de Cuautla.
Autor: Gael Contreras Najera.

**App publicada:** https://REEMPLAZAR-CON-TU-URL.streamlit.app

## Situación y pregunta de decisión
Un aeropuerto regional tiene vuelos que salen con retraso, pero no sabe qué factores pesan más
ni dónde conviene reforzar la operación.

> ¿Qué factores explican los retrasos y dónde conviene reforzar primero?

## Datos
200 vuelos **simulados** (semilla fija, reproducibles), sin datos personales. Se generaron con
datos faltantes y errores de captura a propósito para practicar la limpieza.
Los resultados validan el método, no la realidad de un aeropuerto.

## Qué incluye el análisis
| Etapa | Técnica |
|---|---|
| Estadística descriptiva | Medidas, histogramas, diagramas de caja y regla de Tukey (IQR) |
| Preparación y limpieza | Imputación con la mediana, capping de errores extremos y estandarización z-score |
| Análisis inferencial | Prueba t con IC al 95 % (con personal extra vs. sin personal extra) y regresión con correlación de Pearson |
| Técnica de exploración | K-means con k elegido por coeficiente de silueta |
| Dashboard | Streamlit, con filtros, comparador, slider de k y simulador |

## Elementos interactivos
1. **Filtros** de aerolínea, franja horaria y pasajeros.
2. **Comparador** de grupos y métricas.
3. **Slider de k** para los segmentos de K-means.
4. **Simulador** de un vuelo (retraso esperado, con y sin personal extra).

## Ética y privacidad (por unidad de la rúbrica)
| Unidad | Medida aplicada |
|---|---|
| U1 Situación y datos | Datos simulados, sin personas reales; variables clasificadas por sensibilidad; propósito académico declarado |
| U2 Descriptiva | Se ocultan los grupos con menos de 5 vuelos (privacidad y confiabilidad) |
| U3 Limpieza | Nombres y códigos enmascarados, seudónimo en lugar del nombre, bitácora de cada cambio y los valores reales extremos no se borran |
| U4 Inferencia | Se reportan supuestos que fallan, tamaño del efecto y límites; asociación no es causalidad |
| U5 K-means | Los segmentos describen vuelos, no personas; sin variables sensibles; decisiones con revisión humana |
| U6 Dashboard | Solo agregados y datos enmascarados; aviso de datos simulados; sin descarga de datos crudos |

## Archivos
- `app_aeropuerto.py`: la aplicación.
- `vuelos_limpios.csv`: datos simulados ya limpios.
- `requirements.txt`: dependencias.

## Ejecutar en local
```
python -m pip install -r requirements.txt
python -m streamlit run app_aeropuerto.py
```
