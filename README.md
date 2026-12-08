# Optimización e Implementación de Modelo Deep Learning (CIFAR-10)

Proyecto correspondiente a la Evaluación Sumativa 4 de la asignatura Deep Learning (TIEL26/D-ELEC-N1-IEI-C6/D), enfocado en el diagnóstico, mejora, optimización y despliegue de una Red Neuronal Convolucional (CNN) para clasificar imágenes de CIFAR-10 bajo el caso de VisionTech Solutions.

## Información Académica

* Institución: INACAP, Sede La Granja
* Carrera: Ingeniería en Informática
* Asignatura: Deep Learning (TIEL26/D-ELEC-N1-IEI-C6/D)
* Docente: Luis Díaz
* Integrantes: Joselyn Leficoy, Martina Nahuelhual y Catalina Pérez
* Año: 2026

## Descripción

El trabajo parte del modelo base ('modelo_inicial.keras') sobre el conjunto de datos CIFAR-10, compuesto por 60.000 imágenes RGB de 32 x 32 píxeles distribuidas en 10 clases y divididas 
en 40.000 muestras de entrenamiento, 10.000 de validación y 10.000 de prueba.

A partir del diagnóstico inicial se abordan etapas de mejora y optimización para fortalecer el desempeño del modelo y analizar su comportamiento en términos de capacidad predictiva, eficiencia y viabilidad de despliegue, contrastando los resultados obtenidos frente al punto de partida.

## Estructura del Repositorio

Eva4-MachineLearning/
├── .github/
│   └── workflows/
│       └── ci.yml
├── tests/
│   └── test_modelo.py
├── .gitignore
├── Evaluacion_4_DeepLearning_ipynb_.ipynb
└── README.md

## Ejecución

El desarrollo se realizó en Google Colab utilizando Python y TensorFlow / Keras. Para reproducir el trabajo, se debe abrir el notebook correspondiente, asegurar la disponibilidad de 'modelo_inicial.keras' cuando sea requerido y ejecutar las celdas de manera secuencial.

## Pruebas e Integración Continua (CI)

Las pruebas unitarias se encuentran en tests/test_modelo.py y se ejecutan localmente con el comando: pytest -v

El flujo de GitHub Actions en .github/workflows/ci.yml corre automáticamente en eventos push y pull_request sobre main. Instala las dependencias necesarias, verifica si existe un archivo .keras disponible y ejecuta pytest. Si el archivo del modelo aún no está en el repositorio, el flujo lo informa de forma controlada sin cortar la ejecución.

## Modelos y Entregables

Además de modelo_inicial.keras, el flujo del proyecto contempla versiones mejoradas y optimizadas (como modelo_mejorado.keras y modelo_optimizado.tflite). Si no están subidos directamente al repositorio, se obtienen o generan a partir del notebook y los respaldos del equipo.

