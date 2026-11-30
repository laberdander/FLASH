# FLASH plotting tools

Small Python helpers for reading and plotting output of the
[FLASH](https://flash.rochester.edu/) code (FLASH 4.x HDF5 plot files,
`*_hdf5_plt_cnt_NNNN`). They wrap [yt](https://yt-project.org/) so that a
plot file, or the time step closest to a given time, can be turned into
NumPy arrays or matplotlib plots in physical units (µm, eV, g/cm³, Mbar, ...).

The tools were written for laser–plasma simulations (LaserSlab-type setups
with a target and a chamber material, 3T, laser ray tracing), run on the GSI
cluster. The setup files for such runs can be generated with the sibling
project [flash_gui](https://github.com/laberdander/flash_gui).

## Contents

| File | What it contains |
| --- | --- |
| `FLASH_PLOT.py` | Core module. `FlashPlot2D` (2D cartesian or cylindrical runs) and `FlashPlot1D` (1D runs): load plot files, extract 1D lineouts and 2D maps, plot them. |
| `FLASH_PLOT_functions.py` | Analysis on top of `FLASH_PLOT`. `FLASHPLOT2d_analyse` finds the critical density, maximum temperature, shock position and maximum pressure on a lineout and annotates plots. `FLASHPLOT2d_raytrace` reads laser ray data written by FLASH's ray tracer. |

## Installation

Python 3.9 or newer. Install the dependencies:

```bash
pip install -r requirements.txt
```

There is no package to install. Put this folder on your `PYTHONPATH`, or
work from inside it, and `import FLASH_PLOT`.

Note: `FLASH_PLOT_functions.py` adds `/lustre/phx/lwegert/Data_Analysis` to
`sys.path` before importing `FLASH_PLOT`. On the cluster that is where this
repository is checked out. Elsewhere, make sure `FLASH_PLOT.py` is
importable (for example by running from this folder).

## Quick start

### 2D simulation: lineout and colour map

```python
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import FLASH_PLOT

# Load every plot file of the run and pick the one closest to t = 1.5 ns.
# A path to a single file (..._plt_cnt_0012) works too; then leave out time.
plotter2d = FLASH_PLOT.FlashPlot2D('lasslab_hdf5_plt_cnt_????', time=1.5,
                                   scale=1, grid='cartesian')
print(plotter2d.t)          # time of the loaded file, in ns

# 1D lineout along the second axis (y in cartesian, z in cylindrical)
# at r (or x) = 0 µm. The ray holds every variable, so load it once
# and plot as many variables from it as you like.
ray = plotter2d.data_1d(r_slice=0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
plotter2d.plot_1d(ray, 'dens', ax1, label='density')
plotter2d.plot_1d(ray, 'tele', ax2, color='C1')

# 2D map, resampled on a uniform grid
frb = plotter2d.data_2d()
fig2, ax3 = plt.subplots()
plotter2d.plot_2d(frb, 'nele', ax3, norm=colors.LogNorm(), cmap='inferno')

FLASH_PLOT.FlashPlot2D.save_plot(fig2, 'nele_map.png')
```

For cylindrical (r–z) runs pass `grid='cylindrical'`. `plot_2d(...,
extended=True)` then mirrors the data at r = 0 to show the full cross
section.

### Getting the numbers instead of a plot

```python
x, tele = plotter2d.data_numpy_1d(ray, 'tele')   # x in µm, tele in eV
dens_map = plotter2d.data_numpy_2d(frb, 'dens')  # 2D array in g/cm^3
```

### 1D simulation

```python
plotter1d = FLASH_PLOT.FlashPlot1D('laser1d_hdf5_plt_cnt_????', time=0.5)
ray = plotter1d.data_1d()
fig, ax = plt.subplots()
plotter1d.plot_1d(ray, 'tele', ax)
```

### Analysing a lineout

```python
import FLASH_PLOT_functions as fpf

plot_dict = {   # axis limits used to place the annotations
    'dens_xmin': 0, 'dens_xmax': 100, 'dens_ymin': 0, 'dens_ymax': 10,
    'nele_xmin': 0, 'nele_ymin': 1e19,
}
ana = fpf.FLASHPLOT2d_analyse(plotter2d, ray, plot_dict)

x_crit, n_crit = ana.find_critical_density(bracket=[500, 1000], wavelength=527e-9)
x_tmax, t_max = ana.find_max_temp()
x_shock, rho_shock, x_rho_max, rho_max = ana.find_shock_wave_pos()

# The analyse_* methods draw lines and labels onto an existing axis
plotter2d.plot_1d(ray, 'dens', ax1)
ana.analyse_shock_pos(ax1)
```

## Variables

The `variable` argument of the data and plot methods is a FLASH variable
name. Labels and unit conversions come from `FlashPlot2D.var_dict`:

| Name | Meaning | Unit after conversion |
| --- | --- | --- |
| `dens` | mass density | g/cm³ |
| `tele` | electron temperature | eV (from K) |
| `tion` | ion temperature | eV (from K) |
| `nele` | electron number density, `dens * ye * N_A` | 1/cm³ |
| `nion` | ion number density, `dens * sumy * N_A` | 1/cm³ |
| `zavg` | mean ionisation, `ye / sumy` (2D only) | – |
| `ye` | electrons per baryon (FLASH `ye`) | – |
| `depo` | deposited laser energy | erg/g |
| `pres` | pressure | Mbar (from Ba) |
| `targ`, `cham` | mass fractions of the target and chamber species | – |

Any other variable must be added to `var_dict` as `<name>_label` and
`<name>_scale` before it can be used. When a simulation uses other species
names than `targ` and `cham` (for example the `mata`, `matb`, ... names that
flash_gui generates), add those too.

## How it works

- Loading: `yt.load` reads the file. A path with `????` loads a time series;
  the constructor then reads the time of every file and keeps the one closest
  to `time` (in ns).
- 1D lineouts (`data_1d`) are yt rays through the whole domain. They keep
  the simulation's own resolution and contain all variables. The
  `data_numpy_1d` method sorts the ray along its length and applies the unit
  conversion.
- 2D maps (`data_2d`) are yt fixed-resolution buffers on a uniform grid. The
  number of points is either `scale` points per µm in each direction, or
  `n_x` × `n_r` points if those are given. Positions for `pcolormesh` are kept
  in `plotter.grid` (and `plotter.grid_extended` for the mirrored
  cylindrical view).
- All plot methods draw onto a matplotlib axis that you pass in, so several
  quantities or times can share one figure.

## Known issues

These are in the code today and are not fixed by this documentation:

- `tion_label` reads "electron temperature" although it is the ion temperature.
- `FlashPlot1D.data_numpy_1d` does not handle `zavg`.
- `FLASHPLOT2d_raytrace` uses `tables` (PyTables) without importing it, and
  `plot_rays` calls `self.ray_data(self.file)`, which raises a `TypeError`.
  The class does not work as is.
- `FlashPlot2D.__init__` prints the grid style on every load.
