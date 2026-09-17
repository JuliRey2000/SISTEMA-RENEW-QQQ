"""Figuras y utilidades de MLflow del sistema híbrido multimodal QQQ.

El backend de matplotlib se fija aquí, antes de que cualquier módulo del paquete importe
`pyplot`, para que no dependa del orden de import: importar `mlflow_utils` sin pasar por
`plots` dejaba el backend por defecto, que en un entorno sin display puede fallar.
"""
import matplotlib

matplotlib.use("Agg")
