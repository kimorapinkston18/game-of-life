# game-of-life

Conway's Game of Life in Python (NumPy), with a pattern library and an animated **GIF renderer**.

![Gosper glider gun firing gliders](demo.gif)

*A Gosper glider gun, 150 generations.*

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Render a classic pattern:

```bash
python life.py --pattern glider-gun --steps 200 --out gun.gif
```

Or start from a random soup:

```bash
python life.py --random --size 80 --density 0.3 --seed 42 --steps 300 --out soup.gif
```

### Patterns

`glider` · `blinker` · `toad` · `beacon` · `pulsar` · `glider-gun`

### Options

| Flag | Description |
|------|-------------|
| `--pattern NAME` | start from a classic pattern |
| `--random` | start from a random soup |
| `--size N` | board side length (default 60) |
| `--steps N` | generations to simulate (default 200) |
| `--density F` | live-cell fraction for `--random` (default 0.25) |
| `--seed N` | RNG seed, for reproducible soups |
| `--fps N` | GIF speed (default 15) |
| `--out PATH` | output file (default `life.gif`) |

## How it works

The whole simulation step is three lines of NumPy: neighbor counts are computed by summing eight `np.roll` shifts of the grid (which also gives free toroidal wrap-around), then the birth/survival rules are applied as a single boolean expression:

```python
neighbors = sum(np.roll(np.roll(grid, dy, 0), dx, 1)
                for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0))
return ((neighbors == 3) | (grid & (neighbors == 2))).astype(np.uint8)
```

No Python loops over cells — a 200×200 board simulates thousands of generations per second.

## Tests

The test suite checks the engine against known mathematical behavior of the patterns — a blinker must oscillate with period 2, a pulsar with period 3, a glider must translate by (+1, +1) every 4 generations, and a glider gun's population must grow:

```bash
python -m unittest -v
```

## License

MIT
