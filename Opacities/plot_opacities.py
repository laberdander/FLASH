"""
Quick-look plots for checking opacity tables, before and after the group
conversion. Collected from the plot methods of the old readHELIOS.py and
convertHELIOS.py.

All functions draw into a new figure and return (fig, ax); call
``plt.show()`` or ``fig.savefig(...)`` yourself.

Example::

    import propaceos_opacities as po
    import plot_opacities as pl
    from matplotlib import pyplot as plt

    table = po.read_ppd('alu_opacities.ppd')
    pl.plot_spectrum(table, 'Rosseland', table.temperatures()[10], table.densities()[5])

    groups = po.GroupOpacityTable.from_json('al_converted.txt', po.log_group_edges(-1, 5, 7))
    pl.plot_group_map(groups, 'Planck Absorption', group=2)
    plt.show()
"""

import numpy as np
from matplotlib import pyplot as plt

# Opacities below this are clipped before taking the logarithm.
OPACITY_FLOOR = 1e-25

DENSITY_LABEL = 'Ion number density (1/cc)'
TEMPERATURE_LABEL = 'Temperature (eV)'
OPACITY_LABEL = 'Opacity (cm$^2$/g)'


def _log_map(ax, densities, temperatures, values, key, title):
    """Filled contour plot of log10(opacity), density on x, temperature on y.

    :param values: array of shape (n_temperatures, n_densities)
    """
    z = np.log10(np.maximum(values, OPACITY_FLOOR))
    contour = ax.contourf(densities, temperatures, z, 512, cmap='gnuplot2')
    colorbar = ax.figure.colorbar(contour, ax=ax)
    colorbar.set_label('log10(' + OPACITY_LABEL + ') ' + key)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(DENSITY_LABEL)
    ax.set_ylabel(TEMPERATURE_LABEL)
    ax.set_title(title)
    ax.grid(True)


# -- spectral data (PpdTable) -----------------------------------------------

def plot_spectrum(table, key, temperature, density):
    """Spectral opacity at one (T, n) point, log-log and linear."""
    energies, opacities = table.spectrum(key, temperature, density)
    fig, (ax_log, ax_lin) = plt.subplots(2, 1, sharex=False)
    ax_log.loglog(energies, opacities)
    ax_lin.plot(energies, opacities)
    for ax in (ax_log, ax_lin):
        ax.set_ylabel(key + ' ' + OPACITY_LABEL)
    ax_lin.set_xlabel('Photon energy (eV)')
    ax_log.set_title('T = {:g} eV, n = {:g} /cc'.format(temperature, density))
    return fig, (ax_log, ax_lin)


def plot_spectral_map(table, key, energy_index):
    """Opacity at one photon-energy row of the spectrum over the (n, T) grid."""
    temperatures = table.temperatures()
    densities = table.densities()
    values = np.zeros((len(temperatures), len(densities)))
    energy = None
    for i, temperature in enumerate(temperatures):
        for j, density in enumerate(densities):
            energies, opacities = table.spectrum(key, temperature, density)
            values[i, j] = opacities[energy_index]
            energy = energies[energy_index]
    fig, ax = plt.subplots()
    _log_map(ax, densities, temperatures, values, key,
             'Photon energy {:g} eV'.format(energy))
    return fig, ax


# -- group data (GroupOpacityTable) -----------------------------------------

def plot_group_map(group_table, key, group):
    """Group opacity of one group over the (n, T) grid."""
    edges = group_table.group_edges
    values = group_table.opacities[key][:, :, group].T   # -> (n_temp, n_dens)
    fig, ax = plt.subplots()
    _log_map(ax, group_table.densities, group_table.temperatures, values, key,
             'Group {}: {:g} - {:g} eV'.format(group, edges[group], edges[group + 1]))
    return fig, ax


def plot_group_vs_temperature(group_table, key, group, density_index):
    """Group opacity over temperature at a fixed density."""
    fig, ax = plt.subplots()
    ax.loglog(group_table.temperatures,
              group_table.opacities[key][density_index, :, group], 'o')
    ax.set_title('{} group {}, n = {:g} /cc'.format(
        key, group, group_table.densities[density_index]))
    ax.set_xlabel(TEMPERATURE_LABEL)
    ax.set_ylabel(OPACITY_LABEL)
    return fig, ax


def plot_group_vs_density(group_table, key, group, temperature_index):
    """Group opacity over density at a fixed temperature."""
    fig, ax = plt.subplots()
    ax.loglog(group_table.densities,
              group_table.opacities[key][:, temperature_index, group], 'o')
    ax.set_title('{} group {}, T = {:g} eV'.format(
        key, group, group_table.temperatures[temperature_index]))
    ax.set_xlabel(DENSITY_LABEL)
    ax.set_ylabel(OPACITY_LABEL)
    return fig, ax
