# Filtro-Promedio-Ponderado-en-Imagen
Se aplica un filtro de suavizado lamado Blur a una imagen en escala de grises utilizando un kernel de promedio ponderado usando python/colab

#Codigo 
# Paso 1: Importar las librerías necesarias
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Paso 2: Cargar una imagen en escala de grises desde una URL
url = 'https://upload.wikimedia.org/wikipedia/commons/7/7d/Dog_face.png'

# Usamos urllib para leer la imagen desde internet
import urllib.request
import matplotlib.image as mpimg

# Descargar la imagen
resp = urllib.request.urlopen(url)
image = np.asarray(bytearray(resp.read()), dtype="uint8")
img = cv2.imdecode(image, cv2.IMREAD_GRAYSCALE)

# Paso 3: Mostrar la imagen original
plt.figure(figsize=(10,4))
plt.subplot(1, 2, 1)
plt.imshow(img, cmap='gray')
plt.title('Imagen original')
plt.axis('off')

# Paso 4: Definir el kernel (matriz de pesos) - Promedio ponderado
kernel = np.array([
    [1, 2, 1],
    [2, 4, 2],
    [1, 2, 1]
], dtype=np.float32)

# Normalizar el kernel para que los pesos sumen 1
kernel = kernel / np.sum(kernel)

# Paso 5: Aplicar el filtro (convolución) con OpenCV
img_filtrada = cv2.filter2D(img, -1, kernel)

# Paso 6: Mostrar la imagen filtrada
plt.subplot(1, 2, 2)
plt.imshow(img_filtrada, cmap='gray')
plt.title('Imagen filtrada (media ponderada)')
plt.axis('off')

plt.tight_layout()
plt.show()
