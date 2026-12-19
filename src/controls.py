from time import monotonic

import numpy as np
from panda3d.core import Point2, Point3
from ursina import (
    Button,
    EditorCamera,
    Entity,
    Grid,
    Mesh,
    application,
    camera,
    color,
    held_keys,
    mouse,
    scene,
    window,
    Func,
    Text
)
from ursina.shaders.unlit_shader import unlit_shader
from ursina.prefabs.dropdown_menu import DropdownMenu, DropdownMenuButton

import simulation
from atom import ELEMENT_RADIUS_M, Element, ELEMENTS, SCALE


placement_mode = False
selected_element = Element.HYDROGEN
placement = None
drag_y = None
click_start = None
plane_right = None
plane_up = None
plane_forward = None

orbit = EditorCamera(rotate_key="right mouse")
half_box = simulation.CONTAINER_SIZE / simulation.SCALE
preview_radius = ELEMENT_RADIUS_M[Element.HYDROGEN] / simulation.SCALE
placement_limit = half_box - preview_radius

ghost = Entity(
    model="sphere",
    scale=2 * preview_radius,
    wireframe=True,
    color=color.cyan,
    shader=unlit_shader,
    always_on_top=True,
    enabled=False,
)
ghost.model.set_bin("fixed", 100)
ghost.model.set_render_mode_thickness(2)

guides = Entity(enabled=False)
wall_lines = [
    Entity(
        parent=guides,
        model=Mesh(
            vertices=[tuple(-half_box * axis), tuple(half_box * axis)],
            mode="line",
        ),
        shader=unlit_shader,
        color=color.cyan,
    )
    for axis in np.eye(3)
]
grid = Entity(
    model=Grid(18, 18),
    scale=2 * half_box * np.sqrt(3),
    alpha=0.25,
    shader=unlit_shader,
    enabled=False,
)


def cursor_in_scene():
    hovered = mouse.hovered_entity
    return not mouse.is_outside and not (
        hovered and hovered.has_ancestor(camera.ui)
    )


def clear_placement():
    global placement, drag_y, click_start
    placement = None
    drag_y = click_start = None
    ghost.enabled = guides.enabled = grid.enabled = False


def sync_placement():
    ghost.position = tuple(placement)
    grid.position = tuple(plane_forward * np.dot(plane_forward, placement))
    for axis, line in enumerate(wall_lines):
        midpoint = placement.copy()
        midpoint[axis] = 0
        line.position = tuple(midpoint)


def start_placement():
    global placement, plane_right, plane_up, plane_forward

    near, far = Point3(), Point3()
    cursor = Point2(2 * mouse.x / window.aspect_ratio, 2 * mouse.y)
    panda_camera = application.base.cam
    if not panda_camera.node().get_lens().extrude(cursor, near, far):
        return
    origin, end = [
        np.array(tuple(scene.get_relative_point(panda_camera, point)))
        for point in (near, far)
    ]
    ray = end - origin

    forward = np.array(tuple(camera.forward))
    forward /= np.linalg.norm(forward)
    ray_depth = np.dot(forward, ray)
    if abs(ray_depth) < 1e-9:
        return
    distance = -np.dot(forward, origin) / ray_depth
    point = origin + distance * ray
    if not 0 <= distance <= 1 or np.any(np.abs(point) > placement_limit):
        return

    placement = point
    plane_right, plane_up = np.array([tuple(camera.right), tuple(camera.up)])
    plane_forward = forward
    grid.set_quat(scene, camera.get_quat(scene))
    sync_placement()
    ghost.enabled = guides.enabled = grid.enabled = True


def move_placement(step):
    fraction = 1.0
    for coordinate, delta in zip(placement, step):
        if delta != 0:
            wall = np.copysign(placement_limit, delta)
            fraction = min(fraction, (wall - coordinate) / delta)
    placement[:] += fraction * step
    np.clip(placement, -placement_limit, placement_limit, out=placement)
    sync_placement()
    return fraction


def move_depth(delta_y):
    move_placement(plane_forward * (2 * half_box * delta_y))


def move_in_plane(horizontal, vertical, dt):
    distance = 6 * dt
    across = plane_right * horizontal
    up = plane_up * vertical
    fraction = move_placement(
        (across + up) * (distance / np.hypot(horizontal, vertical))
    )

    if horizontal and vertical and fraction < 1:
        remaining = distance * (1 - fraction)
        if move_placement(across * remaining) == 0:
            move_placement(up * remaining)


def confirm_placement():
    position = placement * simulation.SCALE
    if np.any(np.abs(placement) > placement_limit) or any(
        np.linalg.norm(position - atom.position) < atom.radius
        for atom in simulation.atoms
    ):
        return False
    simulation.add_atom(position,selected_element)
    return True


def drag():
    global click_start, drag_y
    if drag_y is None:
        return
    if mouse.is_outside:
        click_start = None
        return
    if click_start is not None:
        x, y, pressed_at = click_start
        if (
            max(abs(mouse.x - x), abs(mouse.y - y)) < 0.004
            and monotonic() - pressed_at < 0.3
        ):
            return
        click_start = None

    delta_y = mouse.y - drag_y
    drag_y = mouse.y
    if delta_y:
        move_depth(delta_y)


def update(dt):
    global click_start
    if placement is None:
        return
    drag()
    horizontal = held_keys["d"] - held_keys["a"]
    vertical = held_keys["w"] - held_keys["s"]
    if horizontal or vertical:
        move_in_plane(horizontal, vertical, dt)


def handle_input(key):
    global placement_mode, drag_y, click_start

    if key == "space":
        simulation.toggle_pause()
    if key == "c":
        orbit.ignore = not orbit.ignore
    if key == "e":
        placement_mode = not placement_mode
        if not placement_mode:
            clear_placement()
        elif cursor_in_scene():
            start_placement()
    if key == "r":
        simulation.remove_atom(mouse.hovered_entity)
    if not placement_mode:
        return
    if key == "left mouse down" and drag_y is None and cursor_in_scene():
        if placement is not None:
            click_start = (mouse.x, mouse.y, monotonic())
        else:
            start_placement()
        if placement is not None:
            drag_y = mouse.y
    if key == "left mouse up" and drag_y is not None:
        drag()
        drag_y = None
        confirm = click_start is not None and cursor_in_scene()
        click_start = None
        if confirm:
            confirm_placement()


button_x = simulation.temperature_text.x + 0.0175
button_y = simulation.temperature_text.y - 0.05

down_button = Button(
    icon="arrow_down",
    position=(button_x, button_y),
    scale=(0.035, 0.03),
    on_click=lambda: simulation.scale_velocities(0.8),
)
down_button.icon.scale = 0.6

up_button = Button(
    icon="arrow_down",
    position=(button_x + 0.035, button_y),
    scale=(0.035, 0.03),
    on_click=lambda: simulation.scale_velocities(1.25),
)
up_button.icon.scale = 0.6
up_button.icon.rotation_z = 180

Button(
    text="0 K",
    position=(button_x + 0.07, button_y),
    scale=(0.035, 0.03),
    text_size=0.8,
    on_click=lambda: simulation.scale_velocities(0),
)



element_buttons = {}
columns = 4
btn_size = 0.035
spacing = 0.04

#Element selector UI
def select_element(elm: Element):
    global selected_element, preview_radius, placement_limit

    selected_element = elm
    preview_radius = ELEMENT_RADIUS_M[elm] / simulation.SCALE
    placement_limit = half_box - preview_radius
    ghost.scale = 2 * preview_radius

    if placement is not None:
        np.clip(placement, -placement_limit, placement_limit, out=placement)
        sync_placement()

    data = ELEMENTS[elm.name]
    element_dropdown.text = f"{elm.name.title()} ({data['symbol']})"
    element_dropdown.color = color.hsv(2 * (data["vdw_radius_pm"] - 100), 0.85, 1)
    element_dropdown.close()


initial_data = ELEMENTS[selected_element.name]

element_dropdown = DropdownMenu(
    text=f"{selected_element.name.title()} ({initial_data['symbol']})",
    text_color=color.black,
    buttons=[
        DropdownMenuButton(
            text=f"{elm.name.title()} ({ELEMENTS[elm.name]['symbol']})",
            color=color.dark_gray,
            text_color=color.white,
            on_click=Func(select_element, elm),
        )
        for elm in Element
    ],
    position=(button_x - 0.0175, button_y - 0.04),
)

#To avoid auto closing when moving mouse away from the menu(was causing glitches)
element_dropdown.on_mouse_enter = lambda: None
element_dropdown.update = lambda: None


def toggle_dropdown():
    if element_dropdown.buttons and element_dropdown.buttons[0].enabled:
        element_dropdown.close()
    else:
        element_dropdown.open()


element_dropdown.on_click = toggle_dropdown

select_element(selected_element)

