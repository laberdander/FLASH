"""
Convert PROPACEOS / HELIOS spectral opacities (.ppd) into multigroup
opacities and write them as an IONMIX4 (.cn4) table for FLASH.

The conversion happens in two steps:

1. ``read_ppd`` + ``convert_to_groups``
   Read the spectral opacities from the .ppd file and average them over the
   photon-energy groups FLASH will use. The result is a plain dictionary that
   can be stored as JSON (``save_group_json``). This is the slow step, so the
   JSON file is kept as an intermediate product.

2. ``GroupOpacityTable`` + ``write_ionmix``
   Load the group opacities (from the dictionary or the JSON file), put them on
   a (density, temperature, group) grid and write an IONMIX4 file with
   ``opacplot2.writeIonmixFile``.

``ppd_to_cn4.py`` runs both steps from the command line, see the README.

Units, as they appear in the .ppd file and are passed on to IONMIX4:
temperature in eV, ion number density in 1/cm^3, photon energy in eV,
opacity in cm^2/g.

The JSON intermediate format is the same as the one written by the original
``readHELIOS.HeliosToRadiationGroups.write_to_file``, so converted files made
with the old scripts can still be read::

    {"Rosseland":         [[T, n, [kappa_group0, kappa_group1, ...]], ...],
     "Planck Absorption": [...],
     "Planck Emission":   [...]}
"""

import json
import math
import sys
from collections import OrderedDict

import numpy as np

# The three opacity types contained in a .ppd file, in the order used for the
# JSON file and the IONMIX4 table.
OPACITY_KEYS = ('Rosseland', 'Planck Absorption', 'Planck Emission')

# The last character of a .ppd header line tells which opacity type the
# following block of data belongs to.
_HEADER_TYPE_CHARS = {'R': 'Rosseland', 'A': 'Planck Absorption', 'E': 'Planck Emission'}

# np.trapz was renamed to np.trapezoid in numpy 2.0.
_trapezoid = getattr(np, 'trapezoid', None) or np.trapz


# ---------------------------------------------------------------------------
# Group boundaries
# ---------------------------------------------------------------------------

def log_group_edges(log10_min, log10_max, n_edges):
    """Logarithmically spaced group boundaries in eV.

    ``log_group_edges(-1, 5, 7)`` gives 0.1, 1, 10, ..., 1e5 eV, i.e. six
    groups. This is what the original convert_ALU.py / convert_Ti.py used.
    """
    return np.logspace(log10_min, log10_max, n_edges)


def edges_to_groups(edges):
    """Turn boundaries [e0, e1, e2, ...] into groups [[e0, e1], [e1, e2], ...]."""
    return [[edges[i], edges[i + 1]] for i in range(len(edges) - 1)]


# ---------------------------------------------------------------------------
# Step 1a: reading the .ppd file
# ---------------------------------------------------------------------------

class PpdTable:
    """Spectral opacities read from a PROPACEOS/HELIOS .ppd file.

    The file consists of blocks. Each block starts with a header line
    (beginning with '#') that gives the temperature, the density and, as the
    last character, the opacity type (R = Rosseland, A = Planck absorption,
    E = Planck emission). The following lines hold two columns: photon energy
    (eV) and opacity (cm^2/g). Other comment lines are ignored.

    The parsing rules below are taken over unchanged from the original
    readHELIOS.py:

    * temperature = 5th whitespace separated token of the header line
    * density     = last token without its last 2 (Rosseland) or
                    3 (Planck) characters, which hold the type label
    """

    def __init__(self, file_path):
        # self.spectra[key][(T, n)] = list of (photon energy, opacity) rows
        # in file order.
        self.spectra = {key: OrderedDict() for key in OPACITY_KEYS}
        self._parse(file_path)

    # -- parsing -------------------------------------------------------------

    def _parse(self, file_path):
        current_key = None
        current_point = None
        with open(file_path, 'r') as ppd_file:
            for line_number, line in enumerate(ppd_file, start=1):
                # rstrip also removes Windows line endings ('\r\n').
                stripped = line.rstrip()
                if not stripped:
                    continue
                if stripped[0] == '#':
                    header = self._parse_header(stripped)
                    if header is not None:
                        current_key, current_point = header
                    continue
                if current_key is None:
                    raise ValueError('{}:{}: data line before the first header line'
                                     .format(file_path, line_number))
                columns = stripped.split()
                self.spectra[current_key].setdefault(current_point, []).append(
                    (float(columns[0]), float(columns[1])))

    @staticmethod
    def _parse_header(line):
        """Return (opacity key, (T, n)) for a block header, None for other comments."""
        key = _HEADER_TYPE_CHARS.get(line[-1])
        if key is None:
            return None
        parts = line.split()
        temperature = float(parts[4])
        n_label_chars = 2 if key == 'Rosseland' else 3
        density = float(parts[-1][:-n_label_chars])
        return key, (temperature, density)

    # -- access --------------------------------------------------------------

    def temperatures(self):
        """Sorted unique temperatures (eV), taken from the Rosseland data.

        The temperature/density grid is assumed to be the same for all
        three opacity types.
        """
        return sorted({t for (t, _) in self.spectra['Rosseland']})

    def densities(self):
        """Sorted unique densities (1/cm^3), taken from the Rosseland data."""
        return sorted({n for (_, n) in self.spectra['Rosseland']})

    def spectrum(self, key, temperature, density):
        """Photon energies and opacities of one (T, n) point as two arrays.

        The first and the last row of every block are dropped (as in the
        original code). What remains is a step function: rows come in pairs
        (E_lo, kappa), (E_hi, kappa) that describe one energy bin
        [E_lo, E_hi] with constant opacity kappa.
        """
        rows = self.spectra[key].get((temperature, density), [])
        if len(rows) < 2:
            return np.array([]), np.array([])
        rows = np.array(rows[1:-1])
        return rows[:, 0], rows[:, 1]


def read_ppd(file_path):
    """Read a .ppd file, see :class:`PpdTable`."""
    return PpdTable(file_path)


# ---------------------------------------------------------------------------
# Step 1b: averaging the spectrum over one photon-energy group
# ---------------------------------------------------------------------------

def _report_coverage_mismatch(group, covered, density, temperature):
    """Warn when the spectrum does not cover the full group.

    This happens when the group reaches beyond the energy range of the .ppd
    spectrum. The group opacity is then undefined and None is returned, which
    makes the IONMIX step stop with an error.
    """
    sys.stderr.write(
        'Warning: spectrum covers {:g} eV of the group [{:g}, {:g}] eV '
        '(width {:g} eV) at T = {:g} eV, n = {:g} /cc\n'.format(
            covered, group[0], group[1], group[1] - group[0], temperature, density))


def _bin_overlaps(group, energies):
    """Yield (value index, overlap start, overlap end) for every spectral bin
    that overlaps the group. ``value index`` is the row of ``opacities`` that
    holds the bin's opacity (both rows of a bin hold the same value; which one
    is used is kept as in the original code).

    ``energies`` holds the bin boundaries in pairs, see PpdTable.spectrum.
    The bins are assumed to be sorted by energy. The four cases are:

    * bin lies completely inside the group
    * bin starts inside the group and ends above it (last bin -> stop)
    * bin starts below the group and ends inside it (first bin)
    * bin starts below and ends above the group, i.e. the group is narrower
      than one bin. The original code had no branch for this case and
      returned None for such groups.
    """
    g_lo, g_hi = group
    for i in range(len(energies) // 2):
        e_lo = energies[2 * i]
        e_hi = energies[2 * i + 1]
        if e_lo >= g_lo and e_hi <= g_hi:
            yield 2 * i, e_lo, e_hi
        elif g_lo <= e_lo <= g_hi:
            yield 2 * i, e_lo, g_hi
            return
        elif g_lo <= e_hi <= g_hi:
            yield 2 * i + 1, g_lo, e_hi
        elif e_lo < g_lo and e_hi > g_hi:
            yield 2 * i, g_lo, g_hi
            return


def group_mean_arithmetic(group, energies, opacities, density, temperature):
    """Unweighted mean of the opacity over the photon energies of the group.

        kappa_group = integral(kappa dE) / (E_hi - E_lo)

    The spectrum is a step function (constant opacity per bin), so the
    integral is a sum of kappa * bin width. Bins cut by a group boundary
    contribute only their overlap.

    This is the method of the original readHELIOS.py and is used for all
    three opacity types. Note that it is not Planck or Rosseland weighted,
    see group_mean_rosseland for a weighted Rosseland mean.

    :param group: [lower, upper] group boundary in eV
    :param energies, opacities: spectrum from PpdTable.spectrum
    :param density, temperature: only used for the warning message
    :return: group opacity in cm^2/g, or None if the spectrum does not cover
             the whole group
    """
    opacity_integral = 0
    covered = 0
    for value_index, lo, hi in _bin_overlaps(group, energies):
        opacity_integral += opacities[value_index] * (hi - lo)
        covered += hi - lo

    if math.isclose(group[1] - group[0], covered):
        return opacity_integral / covered
    _report_coverage_mismatch(group, covered, density, temperature)
    return None


def _rosseland_weight(energy, temperature, reference_x):
    """Rosseland weight dB/dT as a function of photon energy, up to a constant.

    With x = E / T (both in eV):

        dB/dT  ~  E^4 * exp(x) / (exp(x) - 1)^2
               =  E^4 * exp(-x) / (1 - exp(-x))^2

    The constant factor 2 h^2 / (c^2 k T^2) and the unit conversion
    E -> frequency cancel in the ratio of the Rosseland mean and are left
    out. exp(-(x - reference_x)) is used instead of exp(-x) so that the
    weight does not underflow to zero for groups far in the Wien tail; the
    extra constant factor cancels as well.
    """
    x = energy / temperature
    return energy ** 4 * np.exp(-(x - reference_x)) / np.expm1(-x) ** 2


def group_mean_rosseland(group, energies, opacities, density, temperature,
                         points_per_bin=100):
    """Rosseland mean of the opacity over one group (dB/dT weighted
    harmonic mean):

        1 / kappa_R = integral(1/kappa dB/dT dE) / integral(dB/dT dE)

    Both integrals run over the group. dB/dT is integrated numerically with
    the trapezoidal rule on ``points_per_bin`` points per spectral bin, and
    1/kappa is constant per bin.

    This is the method that was being developed in readHELIOS2.py. It is
    only used for the Rosseland opacity and only when asked for
    (``rosseland_mean='weighted'``).

    Differences to readHELIOS2.py:

    * the weight is computed in photon energy with a numerically stable
      formula (see _rosseland_weight); the physical constants cancel, so the
      result is the same up to discretisation
    * numerator and denominator are integrated on the same points, so a
      constant opacity gives back exactly that opacity (readHELIOS2.py used
      10000 points for the denominator and 100 per bin for the numerator)

    A bin with zero opacity makes 1/kappa infinite, and the group mean
    becomes 0.

    :return: group opacity in cm^2/g, or None if the spectrum does not cover
             the whole group
    """
    reference_x = group[0] / temperature
    weight_integral = 0.0
    inverse_integral = 0.0
    covered = 0
    for value_index, lo, hi in _bin_overlaps(group, energies):
        kappa = opacities[value_index]
        grid = np.linspace(lo, hi, points_per_bin)
        bin_weight = _trapezoid(_rosseland_weight(grid, temperature, reference_x), x=grid)
        weight_integral += bin_weight
        with np.errstate(divide='ignore'):
            inverse_integral += bin_weight / kappa
        covered += hi - lo

    if not math.isclose(group[1] - group[0], covered):
        _report_coverage_mismatch(group, covered, density, temperature)
        return None
    if inverse_integral == 0:
        # Only possible if the weight is zero everywhere in the group.
        return 0.0
    return float(weight_integral / inverse_integral)


GROUP_MEAN_METHODS = {
    'arithmetic': group_mean_arithmetic,
    'weighted': group_mean_rosseland,
}


def convert_to_groups(table, group_edges, rosseland_mean='arithmetic', verbose=True):
    """Average every spectrum of ``table`` over the given groups.

    :param table: PpdTable
    :param group_edges: group boundaries in eV, e.g. log_group_edges(-1, 5, 7)
    :param rosseland_mean: 'arithmetic' (default, original behaviour) or
        'weighted' (dB/dT weighted, see group_mean_rosseland). The Planck
        opacities always use the arithmetic mean.
    :return: dictionary in the JSON intermediate format (see module docstring)
    """
    groups = edges_to_groups(group_edges)
    rosseland_method = GROUP_MEAN_METHODS[rosseland_mean]
    temperatures = table.temperatures()
    densities = table.densities()

    converted = {key: [] for key in OPACITY_KEYS}
    for key in OPACITY_KEYS:
        method = rosseland_method if key == 'Rosseland' else group_mean_arithmetic
        for temperature in temperatures:
            for density in densities:
                energies, opacities = table.spectrum(key, temperature, density)
                group_opacities = [method(group, energies, opacities, density, temperature)
                                   for group in groups]
                group_opacities = [None if k is None else float(k) for k in group_opacities]
                converted[key].append([float(temperature), float(density), group_opacities])
        if verbose:
            print('completed ' + key)
    return converted


def save_group_json(converted, file_path):
    """Write the output of convert_to_groups as JSON."""
    with open(file_path, 'w') as json_file:
        json.dump(converted, json_file)


def load_group_json(file_path):
    """Read a JSON file written by save_group_json (or the old readHELIOS)."""
    with open(file_path, 'r') as json_file:
        return json.load(json_file)


# ---------------------------------------------------------------------------
# Step 2: IONMIX4 output
# ---------------------------------------------------------------------------

class GroupOpacityTable:
    """Group opacities on a regular (density, temperature, group) grid.

    Attributes:
        temperatures: sorted temperatures in eV
        densities:    sorted ion number densities in 1/cm^3
        group_edges:  group boundaries in eV
        opacities:    {key: array of shape (n_dens, n_temp, n_groups)}

    (T, n) points missing in the input stay 0, as in the original
    convertHELIOS.py; a warning is printed if that happens.
    """

    def __init__(self, converted, group_edges):
        self.group_edges = np.asarray(group_edges, dtype=float)
        n_groups = len(self.group_edges) - 1
        rosseland = converted['Rosseland']
        self.temperatures = np.array(sorted({entry[0] for entry in rosseland}))
        self.densities = np.array(sorted({entry[1] for entry in rosseland}))
        t_index = {t: j for j, t in enumerate(self.temperatures)}
        n_index = {n: i for i, n in enumerate(self.densities)}

        self.opacities = {}
        for key in OPACITY_KEYS:
            values = np.zeros((len(self.densities), len(self.temperatures), n_groups))
            filled = np.zeros(values.shape[:2], dtype=bool)
            undefined = 0
            for temperature, density, group_opacities in converted[key]:
                if temperature not in t_index or density not in n_index:
                    continue
                i, j = n_index[density], t_index[temperature]
                for group in range(n_groups):
                    if group_opacities[group] is None:
                        undefined += 1
                    else:
                        values[i, j, group] = group_opacities[group]
                filled[i, j] = True
            if undefined:
                raise ValueError(
                    '{} {} group opacities are undefined (the spectrum does not cover '
                    'the group). Check the group boundaries against the energy range '
                    'of the .ppd file.'.format(undefined, key))
            if not filled.all():
                sys.stderr.write('Warning: {} of {} (T, n) points missing for {}; set to 0\n'
                                 .format((~filled).sum(), filled.size, key))
            self.opacities[key] = values

    @classmethod
    def from_json(cls, file_path, group_edges):
        return cls(load_group_json(file_path), group_edges)

    def write_ionmix(self, file_path, z_values, fractions, zero_temperature=False):
        """Write an IONMIX4 (.cn4) file with opacplot2.

        Only the opacities are filled in; all EOS quantities in the file are 0
        (opacplot2 default), so use it with an opacity-only IONMIX4 setup.

        :param z_values: atomic numbers, e.g. (13,) for aluminium
        :param fractions: element fractions, e.g. (1.0,)
        :param zero_temperature: if True, an extra temperature T = 0 with
            zero opacity is put in front of the table (the original default
            of convertHELIOS.write_to_IONMIX; the run scripts used False).
        """
        import opacplot2 as op2

        temperatures = self.temperatures
        opacities = self.opacities
        if zero_temperature:
            temperatures = np.concatenate(([0.0], temperatures))
            opacities = {}
            for key, values in self.opacities.items():
                padded = np.zeros((values.shape[0], values.shape[1] + 1, values.shape[2]))
                padded[:, 1:, :] = values
                opacities[key] = padded

        op2.writeIonmixFile(file_path, tuple(z_values), tuple(fractions),
                            numDens=self.densities,
                            temps=temperatures,
                            ngroups=len(self.group_edges) - 1,
                            opac_bounds=self.group_edges,
                            planck_absorb=opacities['Planck Absorption'],
                            rosseland=opacities['Rosseland'],
                            planck_emiss=opacities['Planck Emission'])
