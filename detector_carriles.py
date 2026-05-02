import cv2
import numpy as np
import matplotlib.pyplot as plt
import glob 

def region_of_interest(img, vertices):
    """
    Aplica una máscara a la imagen para ignorar el cielo y el entorno,
    centrándonos solo en la carretera (Mejora 1).
    """
    mask = np.zeros_like(img)
    match_mask_color = 255 # Color blanco para la máscara
    cv2.fillPoly(mask, vertices, match_mask_color)
    masked_image = cv2.bitwise_and(img, mask)
    return masked_image

def draw_lines(img, lines, color=[255, 0, 0], thickness=3):
    """
    Dibuja las líneas detectadas sobre una imagen en negro.
    """
    line_image = np.zeros_like(img)
    if lines is not None:
        for line in lines:
            for x1, y1, x2, y2 in line:
                cv2.line(line_image, (x1, y1), (x2, y2), color, thickness)
    
    # Superponemos las líneas rojas sobre la imagen original
    img_with_lines = cv2.addWeighted(img, 0.8, line_image, 1.0, 0.0)
    return img_with_lines

def process_frame(image):
    """
    Pipeline de visión espacial (Basado en Tema 3)
    """
    # 1. Escala de grises (simplifica el cálculo)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 2. Filtro Gaussiano (Elimina ruido antes del gradiente)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 3. Detección de bordes (Canny aplica Sobel internamente para calcular el gradiente)
    edges = cv2.Canny(blur, 50, 150)
    
    # 4. Región de Interés (ROI)
    height, width = edges.shape
    # Definimos un trapecio (ajustable según la cámara del dataset)
    roi_vertices = [
        (0, height),
        (width / 2 - 50, height / 2 + 50),
        (width / 2 + 50, height / 2 + 50),
        (width, height)
    ]
    cropped_edges = region_of_interest(edges, np.array([roi_vertices], np.int32))
    
    # 5. Transformada de Hough (Probabilística para ser más eficientes)
    # rho = 2, theta = pi/180 (resolución espacial y angular)
    # threshold = 50 (mínimo de votos para ser una recta)
    lines = cv2.HoughLinesP(cropped_edges, rho=2, theta=np.pi/180, threshold=50, 
                            lines=np.array([]), minLineLength=40, maxLineGap=100)
    
    # 6. Dibujar líneas detectadas
    result = draw_lines(image, lines)
    
    return result, cropped_edges # Devolvemos también los bordes recortados para depurar

# --- CÓDIGO DE PRUEBA ---
if __name__ == "__main__":
    # 1. Define la ruta a la carpeta donde tienes el dataset.
    # ¡IMPORTANTE! Cambia esto por la ruta real de tu ordenador y fíjate si son .jpg o .png
    ruta_dataset = "imagenes/2014-05-14-13-59-05/stereo/centre/*.png" 
    
    # Obtenemos una lista con todas las rutas de las imágenes
    imagenes = sorted(glob.glob(ruta_dataset)) 
    
    if len(imagenes) == 0:
        print(f"No se encontraron imágenes en: {ruta_dataset}. Revisa la ruta y la extensión.")
    else:
        print(f"Se han encontrado {len(imagenes)} imágenes. Iniciando visualización...")
        
        for ruta_img in imagenes:
            # 2. Cargar la imagen
            image = cv2.imread(ruta_img)
            
            if image is None:
                print(f"Error al cargar la imagen: {ruta_img}")
                continue
                
            # 3. Procesar el frame con tu pipeline
            resultado, bordes_roi = process_frame(image)
            
            # 4. Mostrar las ventanas
            cv2.imshow("1. Bordes y ROI (Depuracion)", bordes_roi)
            cv2.imshow("2. Resultado Final", resultado)
            
            # 5. Control de reproducción
            # cv2.waitKey(50) pausa 50 milisegundos (aprox 20 fps). 
            # Si pones cv2.waitKey(0), tendrás que pulsar una tecla para avanzar frame a frame.
            tecla = cv2.waitKey(50) & 0xFF
            
            # Si pulsas la tecla 'q' (quit), se interrumpe el bucle
            if tecla == ord('q'):
                print("Prueba interrumpida por el usuario.")
                break
                
        # Limpiar las ventanas al terminar
        cv2.destroyAllWindows()
        print("Procesamiento del dataset finalizado.")
