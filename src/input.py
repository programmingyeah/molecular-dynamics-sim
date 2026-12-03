from time import monotonic

from ursina import EditorCamera, camera, held_keys, mouse


class PlacementInput:
    def __init__(
        self, *, toggle_pause, remove_atom, has_preview, start_preview,
        clear_preview, confirm_preview, move_depth, move_in_plane,
    ):
        self.orbit = EditorCamera(rotate_key="right mouse")
        self.toggle_pause = toggle_pause
        self.remove_atom = remove_atom
        self.has_preview = has_preview
        self.start_preview = start_preview
        self.clear_preview = clear_preview
        self.confirm_preview = confirm_preview
        self.move_depth = move_depth
        self.move_in_plane = move_in_plane
        self.placement_mode = False
        self.drag_y = self.click_start = None

    @staticmethod
    def cursor_in_scene():
        hovered = mouse.hovered_entity
        return not mouse.is_outside and not (hovered and hovered.has_ancestor(camera.ui))

    def clear_placement(self):
        self.drag_y = self.click_start = None
        self.clear_preview()

    def drag(self):
        if self.drag_y is None:
            return
        if mouse.is_outside:
            self.click_start = None
            return
        if self.click_start is not None:
            x, y, pressed_at = self.click_start
            # A short press with little pointer movement can confirm on release.
            if max(abs(mouse.x - x), abs(mouse.y - y)) < 0.004 and monotonic() - pressed_at < 0.3:
                return
            self.click_start = None

        delta_y = mouse.y - self.drag_y
        self.drag_y = mouse.y
        if delta_y:
            self.move_depth(delta_y)

    def update(self, dt):
        if not self.has_preview():
            return
        self.drag()
        horizontal = held_keys["d"] - held_keys["a"]
        vertical = held_keys["w"] - held_keys["s"]
        if horizontal or vertical:
            self.click_start = None
            self.move_in_plane(horizontal, vertical, dt)

    def handle_input(self, key):
        if key == "space":
            self.toggle_pause()
        elif key == "c":
            self.orbit.ignore = not self.orbit.ignore
        elif key == "r":
            self.placement_mode = not self.placement_mode
            if not self.placement_mode:
                self.clear_placement()
            elif self.cursor_in_scene():
                self.start_preview()
        elif key == "delete":
            self.remove_atom(mouse.hovered_entity)
        elif not self.placement_mode:
            return
        elif key == "left mouse down" and self.drag_y is None and self.cursor_in_scene():
            if self.has_preview():
                self.click_start = (mouse.x, mouse.y, monotonic())
            else:
                self.start_preview()
            if self.has_preview():
                self.drag_y = mouse.y
        elif key == "left mouse up" and self.drag_y is not None:
            self.drag()
            self.drag_y = None
            confirm = self.click_start is not None and self.cursor_in_scene()
            self.click_start = None
            if confirm and self.confirm_preview():
                self.clear_placement()
