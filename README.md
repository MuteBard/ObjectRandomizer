# Object Randomizer

Blender add-on: place **randomized copies** of a mesh in a row with a **margin** so they do not overlap. Works in a straight line along a world axis, or optionally **along a curve**.

## Install

1. **Edit → Preferences → Add-ons → Install…**
2. Choose the `ObjectRandomizer` folder (or zip it first).
3. Enable **Object Randomizer**.

## Use

1. Select a **mesh** to use as the template (e.g. a book).
2. Open the sidebar (**N**) in the 3D View → **Shelf Array**.
3. Set **Count**, **Seed**, size ranges, **Tilt**, **Margin**, and **Direction** (+/- X / Y / Z).
4. Click **Generate shelf array**.

Copies go into the collection **`OR_ShelfArray`**. In axis mode, the row starts **after** the active object along **Direction**, with **Margin** between items.

## Curve mode (optional)

- Set **Path curve** to a **curve object** (Bezier / Poly work best). Leave it empty to keep axis mode.
- **Align to tangent** rotates copies so a chosen **local axis** follows the path; use **Flip**, **Roll**, and **Up hint** if the orientation is wrong.
- **Direction** is ignored when a path is set.

Spacing still uses each object’s **bounding box** projected on the path tangent; very tight curves may need a larger **Margin** or simpler geometry.

## Requirements

- Blender **3.6+** (see `bl_info` in `__init__.py`).
