#python time
from ursina import *
from ursina.shaders import lit_with_shadows_shader
from ursina.shaders.unlit_shader import unlit_shader
from panda3d.core import Point2, Point3
import numpy as np
from atom import *

app = Ursina()
rng = np.random.default_rng()

SCALE = 1e-10  # One angstrom in metres
CONTAINER_SIZE = 10 * SCALE
SIGMA = 3e-10
LJ_CUTOFF = 2.5 * SIGMA
K_b = 1.380649e-23
EPSILON = 1e-21
N_ATOMS = 10
DT = 5 * 1e-15
K = 1

paused = False

# Generate the initial atoms with enough clearance from each other and the walls.
limit = CONTAINER_SIZE - max(ELEMENT_RADIUS_M.values())
atoms = []

while len(atoms) < N_ATOMS:
    position = rng.uniform(-limit, limit, size=3)

    if all(
        np.linalg.norm(position - atom.position) >= 0.9 * SIGMA
        for atom in atoms
    ):
        atoms.append(Atom(position))

Entity.default_shader = lit_with_shadows_shader

sun = DirectionalLight(shadows=True)
sun.look_at(Vec3(1, -1, -1))


def make_atom_entity(atom):
    return Entity(
        model="sphere", color=color.red, collider="sphere",
        scale=2 * atom.radius / SCALE, position=tuple(atom.position / SCALE),
    )


atom_entities = [make_atom_entity(atom) for atom in atoms]
container_entity = Entity(
    model="cube",
    scale=2 * CONTAINER_SIZE / SCALE,
    color=color.rgba(180, 180, 180, 100),
    wireframe=True,
    double_sided=True,
)
temperature_text = Text(
    text="Temperature: 0K",
    position=window.top_left + Vec2(0.02, -0.02),
    origin=(-0.5, 0.5),
    scale=1.2,
)

orbit = EditorCamera(rotate_key="c")
half_box = CONTAINER_SIZE / SCALE
preview_radius = ELEMENT_RADIUS_M[Element.HYDROGEN] / SCALE
placement_limit = half_box - preview_radius
placement = drag_y = None

ghost = Entity(
    model="sphere", scale=2 * preview_radius, wireframe=True,
    color=color.cyan, shader=unlit_shader, always_on_top=True, enabled=False,
)
ghost.model.set_bin("fixed", 100)
ghost.model.set_render_mode_thickness(2)

guides = Entity(enabled=False)
wall_lines = [
    Entity(
        parent=guides,
        model=Mesh(vertices=[tuple(-half_box * axis), tuple(half_box * axis)], mode="line"),
        shader=unlit_shader, color=color.cyan,
    )
    for axis in np.eye(3)
]
grid = Entity(model=Grid(18, 18), scale=2 * half_box * np.sqrt(3), alpha=0.25,
              shader=unlit_shader, enabled=False)


def end_placement():
    global placement, drag_y
    placement = drag_y = None
    ghost.enabled = guides.enabled = grid.enabled = cancel_prompt.enabled = False
    orbit.ignore = False


cancel_prompt = Entity(parent=camera.ui, enabled=False)
Entity(parent=cancel_prompt, model="quad", scale=(0.4, 0.14), z=0.02,
       color=color.dark_gray, shader=unlit_shader)
Text("Discard provisional atom?", parent=cancel_prompt, y=0.035, origin=(0, 0))
Button(parent=cancel_prompt, text="Discard", position=(-0.095, -0.03), scale=(0.17, 0.04),
       on_click=end_placement)
Button(parent=cancel_prompt, text="Keep editing", position=(0.095, -0.03), scale=(0.17, 0.04),
       on_click=cancel_prompt.disable)


def sync_placement():
    ghost.position = tuple(placement)
    grid.position = tuple(plane_forward * np.dot(plane_forward, placement))
    for axis, line in enumerate(wall_lines):
        midpoint = placement.copy()
        midpoint[axis] = 0
        line.position = tuple(midpoint)


def start_placement():
    global placement, drag_y, plane_right, plane_up, plane_forward
    near, far = Point3(), Point3()
    cursor = Point2(2 * mouse.x / window.aspect_ratio, 2 * mouse.y)
    if not app.cam.node().get_lens().extrude(cursor, near, far):
        return
    origin, end = [np.array(tuple(scene.get_relative_point(app.cam, p))) for p in (near, far)]
    ray = end - origin

    forward = np.array(tuple(camera.forward))
    forward /= np.linalg.norm(forward)
    ray_depth = np.dot(forward, ray)
    if abs(ray_depth) < 1e-9:
        return
    t = -np.dot(forward, origin) / ray_depth
    point = origin + t * ray
    if not 0 <= t <= 1 or np.any(np.abs(point) > placement_limit):
        return

    placement = point
    plane_right, plane_up = np.array([tuple(camera.right), tuple(camera.up)])
    plane_forward = forward
    drag_y = mouse.y
    grid.set_quat(scene, camera.get_quat(scene))
    sync_placement()
    ghost.enabled = guides.enabled = grid.enabled = orbit.ignore = True


def move_placement(step):
    # Shorten the entire step to stop at the first wall.
    fraction = 1.0
    for coordinate, delta in zip(placement, step):
        if delta != 0:
            wall = np.copysign(placement_limit, delta)
            fraction = min(fraction, (wall - coordinate) / delta)
    placement[:] += fraction * step
    # Remove floating-point overshoot only. The fraction already stops the movement.
    np.clip(placement, -placement_limit, placement_limit, out=placement)
    sync_placement()
    return fraction


def drag_placement():
    global drag_y
    if drag_y is not None and not mouse.is_outside:
        delta_y = mouse.y - drag_y
        drag_y = mouse.y
        if delta_y:
            move_placement(plane_forward * (2 * half_box * delta_y))


def update_placement():
    if placement is None or cancel_prompt.enabled:
        return
    drag_placement()
    horizontal = held_keys["d"] - held_keys["a"]
    vertical = held_keys["w"] - held_keys["s"]
    if not (horizontal or vertical):
        return

    distance = 6 * time.dt
    across = plane_right * horizontal
    up = plane_up * vertical
    fraction = move_placement((across + up) * (distance / np.hypot(horizontal, vertical)))

    if horizontal and vertical and fraction < 1:
        # Use the leftover distance along the axis that can still move.
        remaining = distance * (1 - fraction)
        if move_placement(across * remaining) == 0:
            move_placement(up * remaining)


def calculate_forces(positions):
    forces = np.zeros((len(atoms), 3))
    for i in range(len(atoms)):
        for j in range(i + 1, len(atoms)):
            # Lennard–Jones potential U(r) = 4 eps * ((sigma/r)^12 - (sigma/r)^6)
            r_vec = positions[i] - positions[j]
            r = np.linalg.norm(r_vec)
            if r == 0 or r >= LJ_CUTOFF:
                continue
            force = 24 * EPSILON / r**2 * (2 * (SIGMA / r)**12 - (SIGMA / r)**6) * r_vec
            forces[i] += force
            forces[j] -= force

    return forces


forces = calculate_forces(np.array([atom.position for atom in atoms]))


def update():
    global forces

    update_placement()
    if paused:
        return

    masses = np.array([atom.mass for atom in atoms])
    positions = np.array([atom.position for atom in atoms])
    velocities = np.array([atom.velocity for atom in atoms])

    # Velocity-Verlet integration.
    old_accelerations = forces / masses[:, np.newaxis]
    positions += velocities * DT + 0.5 * old_accelerations * DT**2

    # Wall collisions.
    for i, atom in enumerate(atoms):
        limit = CONTAINER_SIZE - atom.radius
        outside = np.abs(positions[i]) > limit

        velocities[i, outside] *= -1
        positions[i] = np.clip(positions[i], -limit, limit)

    forces = calculate_forces(positions)

    new_accelerations = forces / masses[:, np.newaxis]
    velocities += 0.5 * (old_accelerations + new_accelerations) * DT

    for atom, entity, position, velocity in zip(atoms, atom_entities, positions, velocities):
        atom.position = position.copy()
        atom.velocity = velocity.copy()
        entity.position = tuple(position / SCALE)

    kinetic_energy = sum(
        0.5 * atom.mass * np.linalg.norm(atom.velocity)**2
        for atom in atoms
    )
    temperature = 2 * kinetic_energy / (3 * len(atoms) * K_b)
    temperature_text.text = f"Temperature: {temperature:.1f}K"


def input(key):
    global paused, forces, drag_y

    if key == "space":
        paused = not paused
    elif cancel_prompt.enabled:
        return
    elif key == "r":
        hovered = mouse.hovered_entity

        if hovered in atom_entities:
            index = atom_entities.index(hovered)

            destroy(atom_entities.pop(index))
            atoms.pop(index)

            forces = calculate_forces(
                np.array([atom.position for atom in atoms])
            )
    elif key == "right mouse up":
        drag_placement()
        drag_y = None
    elif key in ("left mouse down", "right mouse down"):
        hovered = mouse.hovered_entity
        if mouse.is_outside or (hovered and hovered.has_ancestor(camera.ui)):
            return
        if key == "left mouse down":
            if placement is not None:
                drag_placement()
                drag_y = None
                cancel_prompt.enable()
        elif placement is None:
            start_placement()
        elif drag_y is None:
            position = placement * SCALE
            if np.any(np.abs(placement) > placement_limit) or any(
                np.linalg.norm(position - atom.position) < 0.9 * SIGMA for atom in atoms
            ):
                return
            atom = Atom(position)
            atom_entities.append(make_atom_entity(atom))
            atoms.append(atom)
            forces = calculate_forces(np.array([atom.position for atom in atoms]))
            end_placement()


if __name__ == "__main__":
    app.run()