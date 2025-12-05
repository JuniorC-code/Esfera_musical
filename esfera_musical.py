import pygame
import numpy as np
from OpenGL.GL import *
from OpenGL.GLU import *
import librosa
import sys
import math

class EsferaMusical:
    def __init__(self, audio_file=None):
        pygame.init()
        self.width, self.height = 800, 600
        pygame.display.set_mode((self.width, self.height), pygame.DOUBLEBUF | pygame.OPENGL)
        pygame.display.set_caption("Esfera Musical - Visualización de Audio")
        
        # Configuración OpenGL
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)  # Habilitar blending para transparencia
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDisable(GL_CULL_FACE)  # Deshabilitar culling para ver ambas caras
        glClearColor(0.0, 0.0, 0.0, 1.0)  # Fondo 100% oscuro (negro)
        
        # Parámetros de la esfera
        self.radius = 1.0
        self.segments = 80  # Más segmentos = más puntos para una esfera más detallada
        self.rotation_x = 0
        self.rotation_y = 0
        
        # Análisis de audio
        self.audio_file = audio_file
        self.y = None
        self.sr = None
        self.current_frame = 0
        self.frame_size = 2048
        self.hop_length = 512
        
        # Valores de reacción
        self.bass_intensity = 0.0
        self.mid_intensity = 0.0
        self.treble_intensity = 0.0
        
        # Cargar audio si se proporciona
        if audio_file:
            self.load_audio(audio_file)
    
    def load_audio(self, audio_file):
        """Carga el archivo de audio"""
        try:
            print(f"Cargando audio: {audio_file}")
            # Cargar como mono para análisis
            self.y, self.sr = librosa.load(audio_file, sr=None, mono=True)
            print(f"Audio cargado: {len(self.y)} muestras, {self.sr} Hz")
        except Exception as e:
            print(f"Error al cargar audio: {e}")
            sys.exit(1)
    
    def analyze_audio_frame(self, frame_index):
        """Analiza un frame de audio y extrae frecuencias graves, medias y agudas"""
        if self.y is None:
            return 0.0, 0.0, 0.0
        
        start = frame_index * self.hop_length
        end = start + self.frame_size
        
        if end > len(self.y):
            return 0.0, 0.0, 0.0
        
        frame = self.y[start:end]
        
        # Calcular FFT
        fft = np.fft.fft(frame)
        magnitude = np.abs(fft)
        frequencies = np.fft.fftfreq(len(fft), 1.0/self.sr)
        
        # Rangos de frecuencia (en Hz)
        # Graves (Bajo): 20-250 Hz
        # Medios: 250-2000 Hz
        # Agudos: 2000-20000 Hz
        
        bass_mask = (frequencies >= 20) & (frequencies <= 250)
        mid_mask = (frequencies > 250) & (frequencies <= 2000)
        treble_mask = (frequencies > 2000) & (frequencies <= 20000)
        
        bass_intensity = np.mean(magnitude[bass_mask]) if np.any(bass_mask) else 0.0
        mid_intensity = np.mean(magnitude[mid_mask]) if np.any(mid_mask) else 0.0
        treble_intensity = np.mean(magnitude[treble_mask]) if np.any(treble_mask) else 0.0
        
        # Normalizar (ajustar según sea necesario)
        bass_intensity = min(bass_intensity / 100.0, 2.0)
        mid_intensity = min(mid_intensity / 50.0, 2.0)
        treble_intensity = min(treble_intensity / 30.0, 2.0)
        
        return bass_intensity, mid_intensity, treble_intensity
    
    def draw_sphere(self):
        """Dibuja una esfera 3D que reacciona al audio"""
        # Calcular radio dinámico basado en el bajo
        dynamic_radius = self.radius + self.bass_intensity * 0.5
        
        # Rotación basada en frecuencias medias
        self.rotation_y += self.mid_intensity * 2.0
        
        glPushMatrix()
        glTranslatef(0, 0, -6.5)  # Acercar un poco la esfera
        glRotatef(self.rotation_x, 1, 0, 0)
        glRotatef(self.rotation_y, 0, 1, 0)
        
        # Dibujar puntos en posición fija y líneas que se extienden hacia fuera
        # Generar desde abajo (phi=0) hacia arriba (phi=π)
        glEnable(GL_POINT_SMOOTH)
        glPointSize(2.0)
        
        for j in range(self.segments + 1):  # +1 para incluir el polo superior
            phi = j * math.pi / self.segments  # De 0 (abajo) a π (arriba)
            
            # Calcular cuántos puntos en este anillo según la latitud
            # Menos puntos cerca de los polos, más en el ecuador
            if j == 0 or j == self.segments:
                # Polos: solo un punto
                num_points = 1
            else:
                # Anillos intermedios: más puntos
                num_points = int(self.segments * math.sin(phi)) + 1
            
            for i in range(num_points):
                # Calcular theta (longitud) para distribuir puntos alrededor
                if num_points == 1:
                    theta = 0  # Polo: theta no importa
                else:
                    theta = i * 2 * math.pi / num_points
                
                # Calcular intensidad basada en frecuencias para la longitud de la línea
                # Agudos crean líneas más largas (reducido para líneas más cortas)
                treble_effect = self.treble_intensity * 0.8
                # Graves también afectan la longitud (reducido)
                bass_effect = self.bass_intensity * 0.6
                # Medios crean variaciones (reducido)
                mid_effect = self.mid_intensity * 0.5
                
                # Combinar efectos para calcular la longitud de la línea
                # Usar diferentes patrones según la posición en la esfera
                line_length = (treble_effect * math.sin(theta * 5) + 
                               bass_effect * math.cos(phi * 3) + 
                               mid_effect * math.sin((theta + phi) * 4)) * 0.8
                
                # Asegurar que la línea siempre sea positiva (hacia fuera)
                line_length = max(0, line_length)
                
                # Calcular posición base del punto (radio fijo)
                base_radius = self.radius
                x_base = base_radius * math.sin(phi) * math.cos(theta)
                y_base = base_radius * math.sin(phi) * math.sin(theta)
                z_base = base_radius * math.cos(phi)
                
                # Calcular dirección radial desde el centro
                # Normalizar el vector desde el centro al punto
                length = math.sqrt(x_base**2 + y_base**2 + z_base**2)
                if length > 0:
                    dir_x = x_base / length
                    dir_y = y_base / length
                    dir_z = z_base / length
                else:
                    dir_x = 0
                    dir_y = 0
                    dir_z = 1 if phi < math.pi/2 else -1
                
                # Calcular punto final de la línea (extendido hacia fuera)
                x_end = x_base + dir_x * line_length
                y_end = y_base + dir_y * line_length
                z_end = z_base + dir_z * line_length
                
                # Dibujar punto base en verde
                glBegin(GL_POINTS)
                glColor3f(0.0, 1.0, 0.0)  # Puntos verdes
                glVertex3f(x_base, y_base, z_base)
                glEnd()
                
                # Dibujar línea desde el punto base hacia fuera con gradiente de color
                if line_length > 0.01:  # Solo dibujar si la línea tiene longitud significativa
                    # Calcular color basado en la longitud de la línea
                    # Normalizar la longitud (ajustado para mantener el mismo rango de color)
                    # Aunque las líneas sean más cortas, el color debe cubrir el mismo rango
                    max_length = 1.5  # Reducido proporcionalmente para mantener el mismo gradiente
                    normalized_length = min(line_length / max_length, 1.0)
                    
                    # Hacer la transición mucho más rápida usando una función más agresiva
                    # Esto hace que el cambio sea mucho más rápido y el rojo aparezca antes
                    normalized_length = normalized_length ** 0.7  # Acelerar mucho más la transición
                    
                    # Gradiente de color: Verde (0.0) -> Amarillo (0.25) -> Rojo (1.0)
                    # Cambiar el punto de transición para que el rojo aparezca mucho más rápido
                    if normalized_length < 0.25:
                        # Verde a Amarillo (muy rápido)
                        t = normalized_length / 0.25  # 0 a 1
                        r = t  # 0 -> 1
                        g = 1.0  # Siempre 1
                        b = 1.0 - t  # 1 -> 0
                    else:
                        # Amarillo a Rojo (muy rápido)
                        t = (normalized_length - 0.25) / 0.75  # 0 a 1
                        r = 1.0  # Siempre 1
                        g = max(0.0, 1.0 - t * 2.0)  # 1 -> 0 mucho más rápido
                        b = 0.0  # Siempre 0
                    
                    glBegin(GL_LINES)
                    glColor3f(r, g, b)  # Color según longitud
                    glVertex3f(x_base, y_base, z_base)
                    glVertex3f(x_end, y_end, z_end)
                    glEnd()
        
        glDisable(GL_POINT_SMOOTH)
        glPopMatrix()
    
    def run(self):
        """Bucle principal de la aplicación"""
        clock = pygame.time.Clock()
        running = True
        
        if self.y is None:
            print("No se ha cargado ningún archivo de audio.")
            print("Uso: python esfera_musical.py <archivo_audio>")
            return
        
        # Calcular duración total del audio
        duration = len(self.y) / self.sr
        print(f"Duración del audio: {duration:.2f} segundos")
        
        # Intentar reproducir el audio usando pygame.mixer con el archivo directamente
        try:
            pygame.mixer.init(frequency=int(self.sr), size=-16, channels=1, buffer=512)
            # Cargar y reproducir el archivo de audio directamente
            sound = pygame.mixer.Sound(self.audio_file)
            channel = sound.play(loops=-1)
        except Exception as e:
            print(f"Advertencia: No se pudo reproducir el audio ({e})")
            print("La visualización continuará sin audio.")
            channel = None
        
        start_time = pygame.time.get_ticks()
        
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
            
            # Calcular frame actual basado en tiempo transcurrido
            elapsed_time = (pygame.time.get_ticks() - start_time) / 1000.0  # segundos
            
            # Si el audio terminó, reiniciar
            if elapsed_time >= duration:
                start_time = pygame.time.get_ticks()
                elapsed_time = 0.0
                if channel:
                    channel.play(loops=-1)
            
            frame_index = int(elapsed_time * self.sr / self.hop_length)
            
            # Analizar frame actual de audio
            self.bass_intensity, self.mid_intensity, self.treble_intensity = \
                self.analyze_audio_frame(frame_index)
            
            # Renderizar
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            
            # Configurar vista
            glMatrixMode(GL_PROJECTION)
            glLoadIdentity()
            gluPerspective(45, self.width/self.height, 0.1, 100.0)
            
            glMatrixMode(GL_MODELVIEW)
            glLoadIdentity()
            
            # Configurar para transparencia
            glDepthMask(GL_FALSE)  # Deshabilitar escritura en depth buffer para transparencia
            
            # Dibujar esfera
            self.draw_sphere()
            
            glDepthMask(GL_TRUE)  # Rehabilitar escritura en depth buffer
            
            pygame.display.flip()
            clock.tick(60)
        
        pygame.quit()
        sys.exit()

def main():
    if len(sys.argv) > 1:
        audio_file = sys.argv[1]
    else:
        print("Por favor, proporciona un archivo de audio.")
        print("Uso: python esfera_musical.py <archivo_audio>")
        return
    
    esfera = EsferaMusical(audio_file)
    esfera.run()

if __name__ == "__main__":
    main()

