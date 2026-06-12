"""Conway's Game of Life: simulation core, pattern library, and GIF renderer.

Usage:
    python life.py --pattern glider-gun --steps 200 --out gun.gif
    python life.py --random --size 80 --steps 300 --out soup.gif
"""

from __future__ import annotations

import argparse

import numpy as np


# --- simulation core ----------------------------------------------------------

def step(grid: np.ndarray) -> np.ndarray:
    """Advance the board one generation (toroidal wrap-around edges).

    Rules: a live cell survives with 2-3 neighbors; a dead cell is born with
    exactly 3 neighbors.
    """
    neighbors = sum(
        np.roll(np.roll(grid, dy, axis=0), dx, axis=1)
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if (dy, dx) != (0, 0)
    )
    return ((neighbors == 3) | (grid & (neighbors == 2))).astype(np.uint8)


def simulate(grid: np.ndarray, steps: int) -> list[np.ndarray]:
    """Run the simulation, returning every generation including the start."""
    frames = [grid.copy()]
    for _ in range(steps):
        grid = step(grid)
        frames.append(grid.copy())
    return frames


# --- patterns ------------------------------------------------------------------

def _from_strings(rows: list[str]) -> np.ndarray:
    return np.array([[1 if ch == "#" else 0 for ch in row] for row in rows],
                    dtype=np.uint8)


PATTERNS: dict[str, np.ndarray] = {
    "glider": _from_strings([
        ".#.",
        "..#",
        "###",
    ]),
    "blinker": _from_strings([
        "###",
    ]),
    "toad": _from_strings([
        ".###",
        "###.",
    ]),
    "beacon": _from_strings([
        "##..",
        "##..",
        "..##",
        "..##",
    ]),
    "pulsar": _from_strings([
        "..###...###..",
        ".............",
        "#....#.#....#",
        "#....#.#....#",
        "#....#.#....#",
        "..###...###..",
        ".............",
        "..###...###..",
        "#....#.#....#",
        "#....#.#....#",
        "#....#.#....#",
        ".............",
        "..###...###..",
    ]),
    "glider-gun": _from_strings([
        "........................#...........",
        "......................#.#...........",
        "............##......##............##",
        "...........#...#....##............##",
        "##........#.....#...##..............",
        "##........#...#.##....#.#...........",
        "..........#.....#.......#...........",
        "...........#...#....................",
        "............##......................",
    ]),
}


def place(board: np.ndarray, pattern: np.ndarray, top: int, left: int) -> None:
    """Stamp a pattern onto the board in place."""
    h, w = pattern.shape
    board[top:top + h, left:left + w] = pattern


def make_board(size: int, pattern_name: str | None = None,
               random: bool = False, density: float = 0.25,
               seed: int | None = None) -> np.ndarray:
    """Build a square board with either a named pattern or a random soup."""
    board = np.zeros((size, size), dtype=np.uint8)
    if random:
        rng = np.random.default_rng(seed)
        board = (rng.random((size, size)) < density).astype(np.uint8)
    elif pattern_name:
        pattern = PATTERNS[pattern_name]
        h, w = pattern.shape
        if h > size or w > size:
            raise ValueError(f"board size {size} too small for '{pattern_name}' ({h}x{w})")
        # Glider gun shoots down-right; anchor it near the top-left corner.
        if pattern_name in ("glider", "glider-gun"):
            place(board, pattern, 2, 2)
        else:
            place(board, pattern, (size - h) // 2, (size - w) // 2)
    return board


# --- rendering -------------------------------------------------------------------

def render_gif(frames: list[np.ndarray], path: str, fps: int = 15,
               cell_px: int = 8) -> None:
    """Render generations to an animated GIF with matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    size = frames[0].shape[0]
    fig_inches = max(3, size * cell_px / 100)
    fig, ax = plt.subplots(figsize=(fig_inches, fig_inches), dpi=100)
    fig.patch.set_facecolor("#0f1220")
    ax.set_axis_off()
    image = ax.imshow(frames[0], cmap="cividis", interpolation="nearest",
                      vmin=0, vmax=1)

    def update(i):
        image.set_data(frames[i])
        return (image,)

    anim = FuncAnimation(fig, update, frames=len(frames), blit=True)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)


# --- CLI ----------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pattern", choices=sorted(PATTERNS),
                        help="start from a classic pattern")
    source.add_argument("--random", action="store_true",
                        help="start from a random soup")
    parser.add_argument("--size", type=int, default=60, help="board side length (default 60)")
    parser.add_argument("--steps", type=int, default=200, help="generations to simulate")
    parser.add_argument("--density", type=float, default=0.25,
                        help="live-cell fraction for --random (default 0.25)")
    parser.add_argument("--seed", type=int, default=None, help="RNG seed for --random")
    parser.add_argument("--fps", type=int, default=15, help="GIF frames per second")
    parser.add_argument("--out", default="life.gif", help="output GIF path")
    args = parser.parse_args(argv)

    board = make_board(args.size, pattern_name=args.pattern,
                       random=args.random, density=args.density, seed=args.seed)
    frames = simulate(board, args.steps)
    render_gif(frames, args.out, fps=args.fps)
    alive = int(frames[-1].sum())
    print(f"Wrote {args.out}: {len(frames)} frames, {alive} cells alive at the end.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
