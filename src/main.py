from ursina import DirectionalLight, Entity, Ursina, Vec3, color, time
from ursina.shaders import lit_with_shadows_shader
app = Ursina()
Entity.default_shader = lit_with_shadows_shader

#since these two create ursina objects we create and config urinsa BEFORE importing
import simulation
import controls

sun = DirectionalLight(shadows=True)
sun.look_at(Vec3(1, -1, -1))

container_entity = Entity(
    model="cube",
    scale=2 * simulation.CONTAINER_SIZE / simulation.SCALE,
    color=color.rgba(180, 180, 180, 100),
    wireframe=True,
    double_sided=True,
)

def update():
    controls.update(time.dt)
    simulation.update(time.dt)

input = controls.handle_input

if __name__ == "__main__":
    app.run()
