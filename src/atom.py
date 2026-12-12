import json
import numpy as np
from enum import Enum
from pathlib import Path
from ursina import Entity, color, destroy

SCALE = 1e-10
#bwaaa why doenst pytohn have const
U_TO_KG = 1.66053906660e-27

with (Path(__file__).resolve().parents[1] / "data" / "elements.json").open(
    encoding="utf-8"
) as elements_file:
    ELEMENTS = json.load(elements_file)["elements"]

#value should be atomic number, useful later
Element = Enum(
    "Element", {name: data["atomic_number"] for name, data in ELEMENTS.items()}
)

#in atomic mass units for readability, convert later
ELEMENT_MASS_U = {
    element: ELEMENTS[element.name]["mass_u"] for element in Element
}

ELEMENT_RADIUS_M = {
    element: ELEMENTS[element.name]["vdw_radius_pm"] * 1e-12 for element in Element
}

class Atom:
    #hydrogen default element
    def __init__(self, position, element: Element = Element.HYDROGEN):
        self._position = np.array(position, dtype=float)
        self.element = element
        data = ELEMENTS[element.name]
        self.symbol = data["symbol"]
        self.atomic_number = element.value
        self.electronegativity = data["electronegativity_pauling"]
        self._mass = ELEMENT_MASS_U[element] * U_TO_KG
        self._radius = ELEMENT_RADIUS_M[element]
        self.velocity = np.zeros(3)
        self.entity = Entity(
            model="sphere",
            color=color.hsv(2 * (data["vdw_radius_pm"] - 100), 0.85, 1),
            collider="sphere",
            scale=2 * self.radius / SCALE,
            position=self.position / SCALE,
        )

    #i thought this would be cool but it MAY be too silly
    #if the position array has an element modified it wont update the entity automatically
    #always do atom.position = new_position
    @property
    def position(self):
        return self._position

    @position.setter
    def position(self, value):
        """Never modify elements directly, always do atom.positoin = new_position"""
        self._position = np.array(value, dtype=float)
        self.entity.position = tuple(self._position / SCALE)

    @property
    def mass(self):
        return self._mass

    @property
    def radius(self):
        return self._radius

    def destroy(self):
        destroy(self.entity)
