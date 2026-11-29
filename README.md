# ROBX7: clasificación y reubicación de cubos por color

Proyecto final de **Programación de Robots** (Universidad de Guadalajara, Mecatrónica Inteligente).

Un brazo de 4 GDL (ROBX7) simulado en Gazebo detecta cubos rojos, verdes y azules con una
cámara virtual, los toma y los deja en la plataforma de su color, sin intervención humana.
La clasificación puede hacerse con una red neuronal (por defecto) o con un método clásico (HSV).
Al terminar, el sistema imprime las métricas de la corrida. El detalle técnico está en el
informe.

## Requisitos

- Ubuntu 22.04, **ROS 2 Humble** y **Gazebo Fortress** (`ign gazebo`).
- Paquetes de ROS: `ros_gz_sim`, `ros_gz_bridge`, `gz_ros2_control`, `ros2_control`,
  `joint_trajectory_controller`, `position_controllers`, `joint_state_broadcaster`,
  `robot_state_publisher`, `xacro`, `rviz2`, `tf2_ros`, `tf2_geometry_msgs`, `cv_bridge`.
  `rosdep` los instala (ver abajo).

## Instalación

```bash
mkdir -p ~/ros2_ws && cd ~/ros2_ws
git clone https://github.com/andres06-git/ros2_ws.git .
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build
source install/setup.bash
```

El modelo de la red neuronal (`robx7_vision/model/model.npz`) ya viene en el repositorio y se
instala con el paquete; no hay que entrenar nada.

## Ejecución

Primero carga el entorno en cada terminal nueva:

```bash
source /opt/ros/humble/setup.bash && source ~/ros2_ws/install/setup.bash
```

### Prueba rápida

**1. Solo el mundo y el brazo** (Gazebo, RViz y el robot; sin escena aleatoria ni máquina de
estados, así que el brazo se queda quieto):

```bash
ros2 launch robx7_bringup robx7_gazebo.launch.xml start_sorter:=false random_scene:=false world:=$(ros2 pkg prefix robx7_bringup)/share/robx7_bringup/worlds/robx7_sorting_world.sdf
```

**2. Sistema completo** (escena con semilla 21, clasificación con red neuronal; arranca y
trabaja solo hasta vaciar la zona de entrada):

```bash
ros2 launch robx7_bringup robx7_gazebo.launch.xml scene_seed:=21 classifier:=mlp
```

### Lanzamiento general

Un solo archivo de lanzamiento levanta Gazebo, los controladores, la percepción, la máquina de
estados y RViz2:

```bash
ros2 launch robx7_bringup robx7_gazebo.launch.xml
```

Coloca una escena aleatoria de cubos, los clasifica y los reubica hasta vaciar la zona de
entrada. La tarea termina sola (una corrida de 4 a 5 cubos dura unos 4 a 6 minutos).

Argumentos opcionales:

| Argumento | Por defecto | Descripción |
|---|---|---|
| `scene_seed` | `-1` | Semilla de la escena (`-1` = aleatoria; un número la hace repetible) |
| `classifier` | `mlp` | `mlp` (red neuronal) o `hsv` (clásico) |
| `sorter_color` | `todos` | `rojo`, `verde`, `azul` o `todos` |
| `random_scene` | `true` | Coloca una escena aleatoria al arrancar |
| `start_sorter` | `true` | Arranca la máquina de estados |

Ejemplos:

```bash
ros2 launch robx7_bringup robx7_gazebo.launch.xml scene_seed:=21                   # red neuronal
ros2 launch robx7_bringup robx7_gazebo.launch.xml scene_seed:=21 classifier:=hsv   # HSV
```

### Resultado

Al finalizar, el nodo `robx7_sorter` imprime en la terminal las métricas: cubos exitosos y
fallidos por color, cubos colocados, tiempo total, entradas a recuperación, porcentaje de éxito
a la primera y, por cubo, el tiempo del ciclo y el error de posición en el hueco.

Para guardarlas en un archivo, agrega `2>&1 | tee corrida.log` al final del comando de
lanzamiento:

```bash
ros2 launch robx7_bringup robx7_gazebo.launch.xml scene_seed:=22 2>&1 | tee corrida.log
```

Cuando la corrida termine, extrae las métricas del archivo:

```bash
grep -E "METRICA|Exitosos|Fallidos|Cubos colocados|Entradas a RECUPERACION|Ciclos de recogida|Tiempo total" corrida.log
```

## Estructura

```
src/
├── robx7_description/   URDF/Xacro del robot y la celda, RViz, controladores
├── robx7_interfaces/    mensajes y servicios propios
├── robx7_vision/        percepción (HSV e IA) y generador de escenas
├── robx7_control/       máquina de estados, cinemática inversa, verificación de colisiones
├── robx7_bringup/       launch único y mundos de Gazebo
└── evidencia/           logs de las corridas, rosbag, árbol TF, medición de tiempos
```

## Evidencia

`evidencia/` contiene los logs de las seis corridas (semillas 21, 22 y 23, con red neuronal y
con HSV), el rosbag de una corrida (`rosbag_corrida1.zip`, sin imágenes crudas; para
reproducirlo: `unzip rosbag_corrida1.zip && ros2 bag play rosbag_corrida1`), el árbol TF
(`arbol_tf.pdf`) y el script que mide el tiempo por imagen de cada método. La captura del
`rqt_graph` va con el informe.

## Pruebas (opcional)

Las pruebas unitarias no necesitan ROS ni Gazebo:

```bash
cd src/robx7_control && PYTHONPATH=.:test python3 -m pytest test \
  --ignore=test/test_copyright.py --ignore=test/test_flake8.py --ignore=test/test_pep257.py
cd ../robx7_vision && python3 -m pytest test \
  --ignore=test/test_copyright.py --ignore=test/test_flake8.py --ignore=test/test_pep257.py
```
