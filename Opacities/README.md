# Opacities: PROPACEOS `.ppd` to IONMIX4 `.cn4`

Tools to turn spectral opacities from PROPACEOS (HELIOS `.ppd` format) into
multigroup opacity tables that FLASH can read (IONMIX4, `.cn4`).

| File | What it does |
| --- | --- |
| `ppd_to_cn4.py` | Command line script that runs the whole conversion |
| `propaceos_opacities.py` | Reading `.ppd`, group averaging, JSON intermediate, IONMIX4 writing |
| `plot_opacities.py` | Quick-look plots of spectral and group opacities |

## Requirements

`numpy`, [`opacplot2`](https://github.com/flash-center/opacplot2) (for writing
`.cn4`) and `matplotlib` (only for the plots).

## Workflow

```
 .ppd (spectral opacities)
   │  step 1: read + average over photon-energy groups   (slow)
   ▼
 .json / .txt (group opacities)
   │  step 2: put on (n, T, group) grid + write IONMIX4  (fast)
   ▼
 .cn4  ──►  FLASH (op_<species>FileType = "ionmix4", op_<species>FileName = "<file>.cn4")
```

**Step 1.** For every opacity type (Rosseland, Planck absorption, Planck
emission), temperature and density, the spectrum is averaged over each
photon-energy group. The spectrum in the `.ppd` file is a step function
(constant opacity in each energy bin), so the average is a sum over bins;
bins cut by a group boundary only count with their overlap. The result is
stored as JSON, so step 1 has to run only once per group structure.

**Step 2.** The JSON data is put on a regular (density, temperature, group)
grid and written with `opacplot2.writeIonmixFile`. Only the opacities are
filled in, all EOS columns of the `.cn4` file are 0.

The group boundaries must be the same in both steps. The default is
`numpy.logspace(-1, 5, 7)`, i.e. 0.1 eV to 100 keV in 6 groups, and FLASH's
`rt_mgdBounds_*` / number of groups have to match.

## Usage

```bash
# Aluminium, both steps
python ppd_to_cn4.py --ppd alu_opacities.ppd \
    --json al_opacities_prop_converted.txt --cn4 al_opacities_prop.cn4 --z 13

# Titanium, only step 2 (JSON from an earlier run)
python ppd_to_cn4.py --json ti_opacities_prop_converted.txt \
    --cn4 ti_opacities_prop.cn4 --z 22

# Only step 1, other group structure (8 groups, 1 eV to 10 keV)
python ppd_to_cn4.py --ppd alu_opacities.ppd --json al_8groups.json --log-groups 0 4 9

# Explicit group boundaries, mixture
python ppd_to_cn4.py --ppd ch.ppd --json ch.json --cn4 ch.cn4 \
    --group-edges 0.1 10 100 1000 1e4 1e5 --z 6 1 --fractions 0.5 0.5
```

`python ppd_to_cn4.py --help` lists all options. The most relevant:

* `--rosseland-mean arithmetic|weighted` – how the Rosseland group mean is
  formed (see below). Default `arithmetic`.
* `--zero-temperature` – add a T = 0 row with zero opacity to the table.

From Python:

```python
import propaceos_opacities as po

edges = po.log_group_edges(-1, 5, 7)
table = po.read_ppd('alu_opacities.ppd')
converted = po.convert_to_groups(table, edges)
po.save_group_json(converted, 'al.json')

po.GroupOpacityTable(converted, edges).write_ionmix('al.cn4', (13,), (1.0,))
```

## How the group means are formed

* **Planck absorption / emission, and Rosseland by default:** plain average
  over photon energy, `κ_g = ∫ κ dE / (E_hi − E_lo)`. This is not weighted
  with the Planck function (or its derivative), so it is only a good
  approximation if the groups are narrow compared to the variation of the
  weight.
* **Rosseland with `--rosseland-mean weighted` (experimental):**
  `1/κ_R = ∫ (1/κ) ∂B/∂T dE / ∫ ∂B/∂T dE` over the group, with T the table
  temperature. Bins with κ = 0 give κ_R = 0.

## `.ppd` format assumptions

Taken over from the original parser:

* header lines start with `#`; a header that ends in `R`, `A` or `E` starts
  a block of Rosseland, Planck absorption or Planck emission data;
  other `#` lines are ignored
* temperature = 5th whitespace-separated token of the header, density =
  last token without the trailing 2 (`R`) or 3 (`A`/`E`) characters
* data lines: photon energy (eV), opacity (cm²/g); the first and last line
  of each block are dropped and the rest are pairs `(E_lo, κ), (E_hi, κ)`
  describing one energy bin
* the density is passed to IONMIX4 as ion number density (1/cc)

## History

This replaces the older scripts `readHELIOS.py`, `readHELIOS2.py`,
`convertHELIOS.py`, `convert_ALU.py` and `convert_Ti.py`. With the default
options the output is byte-identical to theirs (checked on a synthetic
`.ppd` file). Differences:

* `readHELIOS2.py`'s weighted Rosseland mean is available as
  `--rosseland-mean weighted`; it uses a numerically stable form of ∂B/∂T
  (the old one gave NaN at high photon energy / low temperature because
  `exp` overflowed) and the same integration points for numerator and
  denominator.
* A group that lies entirely inside one spectral bin used to give an
  undefined value; it now gets that bin's opacity.
* Undefined group values (spectrum does not cover the group) now stop the
  `.cn4` step with a clear message, and missing (T, n) points are reported.
* Step 2 works with numpy ≥ 1.24 (the old `convertHELIOS.py` failed there).
* Reading is a single pass with a dictionary lookup instead of a scan of the
  whole file per (T, n) point.
* Plot axis labels fixed (some had temperature and density swapped).
