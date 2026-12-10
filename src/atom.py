import numpy as np
from enum import Enum
from ursina import Entity, color, destroy

SCALE = 1e-10
#bwaaa why doenst pytohn have const
U_TO_KG = 1.66053906660e-27

#value should be atomic number, useful later
class Element(Enum):
    HYDROGEN = 1

#in atomic mass units for readability, convert later
ELEMENT_MASS_U = {
    Element.HYDROGEN: 1.008,
}

ELEMENT_RADIUS_M = {
    Element.HYDROGEN: 120e-12,
}

class Atom:
    #hydrogen default element
    def __init__(self, position, element: Element = Element.HYDROGEN):
        self._position = np.array(position, dtype=float)
        self.element = element
        self.velocity = np.zeros(3)
        self.entity = Entity(
            model="sphere",
            color=color.red,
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
        return ELEMENT_MASS_U[self.element] * U_TO_KG

    @property
    def radius(self):
        return ELEMENT_RADIUS_M[self.element]

    def destroy(self):
        destroy(self.entity)
