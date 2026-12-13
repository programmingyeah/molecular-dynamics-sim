import numpy as np
from ursina import Text, Vec2, window

from atom import Atom, SCALE, Element

CONTAINER_SIZE = 10 * SCALE
SIGMA = 2.55e-10
LJ_CUTOFF = 2.5 * SIGMA
K_B = 1.380649e-23
EPSILON = 1.411e-22
SCALE_T = 20e-15 #time scale, 5 femtoseconds per real life second

paused = False
atoms = []

def calculate_forces(positions):
    forces = np.zeros((len(positions), 3))

    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            r_vec = positions[i] - positions[j]
            r = np.linalg.norm(r_vec)
            if r == 0 or r >= LJ_CUTOFF:
                continue
            force = (
                24
                * EPSILON
                / r**2
                * (2 * (SIGMA / r) ** 12 - (SIGMA / r) ** 6)
                * r_vec
            )
            forces[i] += force
            forces[j] -= force

    return forces

def atom_positions():
    return np.array([atom.position for atom in atoms]).reshape(-1, 3)

def refresh_forces():
    global forces
    forces = calculate_forces(atom_positions())

def toggle_pause():
    global paused
    paused = not paused

def add_atom(position):
    atom = Atom(position, Element.HELIUM)
    atoms.append(atom)
    refresh_forces()

def remove_atom(entity):
    for atom in atoms:
        if atom.entity == entity:
            atom.destroy()
            atoms.remove(atom)
            refresh_forces()
            return

def update(dt):
    global forces

    if paused:
        return
    if not atoms:
        temperature_text.text = "0 K"
        return

    #including a factor of dt to adjust against framerate
    DT = SCALE_T * dt * 60

    masses = np.array([atom.mass for atom in atoms])
    positions = atom_positions()
    velocities = np.array([atom.velocity for atom in atoms])

    old_accelerations = forces / masses[:, np.newaxis]
    positions += velocities * DT + 0.5 * old_accelerations * DT**2

    for i, atom in enumerate(atoms):
        limit = CONTAINER_SIZE - atom.radius
        outside = np.abs(positions[i]) > limit
        velocities[i, outside] *= -1
        positions[i] = np.clip(positions[i], -limit, limit)

    forces = calculate_forces(positions)
    new_accelerations = forces / masses[:, np.newaxis]
    velocities += 0.5 * (old_accelerations + new_accelerations) * DT

    for atom, position, velocity in zip(
        atoms, positions, velocities
    ):
        atom.position = position.copy()
        atom.velocity = velocity.copy()

    kinetic_energy = sum(
        0.5 * atom.mass * np.linalg.norm(atom.velocity) ** 2 for atom in atoms
    )
    temperature = 2 * kinetic_energy / (3 * len(atoms) * K_B)
    show_temperature(temperature)

temperature_text = Text(
    text="0 K",
    position=window.top_left + Vec2(0.02, -0.02),
    origin=(-0.5, 0.5),
    scale=1.2,
)


def show_temperature(temperature):
    value = f"{temperature:.2f}".rstrip("0").rstrip(".")
    temperature_text.text = f"{value} K"


def scale_velocities(factor):
    for atom in atoms:
        atom.velocity *= factor
