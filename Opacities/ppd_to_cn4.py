#!/usr/bin/env python
"""
Convert a PROPACEOS/HELIOS .ppd opacity file into an IONMIX4 .cn4 file for FLASH.

Replaces the old convert_ALU.py / convert_Ti.py scripts, which only differed
in the atomic number and the file paths. Examples (old scripts in brackets):

    # aluminium (convert_ALU.py), full conversion
    python ppd_to_cn4.py --ppd alu_opacities.ppd \\
        --json al_opacities_prop_converted.txt --cn4 al_opacities_prop.cn4 --z 13

    # titanium (convert_Ti.py), re-using an existing group-averaged JSON file
    python ppd_to_cn4.py --json ti_opacities_prop_converted.txt \\
        --cn4 ti_opacities_prop.cn4 --z 22

The group boundaries must be the same in both steps. Default: 7 boundaries
from 0.1 eV to 100 keV (6 groups), as in the old scripts.
"""

import argparse

import numpy as np

import propaceos_opacities as po


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    files = parser.add_argument_group('files')
    files.add_argument('--ppd', help='input .ppd file. If omitted, the group '
                       'opacities are read from --json instead (skips step 1).')
    files.add_argument('--json', required=True,
                       help='group-averaged opacities (JSON). Written if --ppd is '
                       'given, read otherwise.')
    files.add_argument('--cn4', help='IONMIX4 output file. If omitted, only step 1 runs.')

    groups = parser.add_argument_group('photon energy groups (eV)')
    group_choice = groups.add_mutually_exclusive_group()
    group_choice.add_argument('--log-groups', nargs=3, type=float,
                              metavar=('LOG10_MIN', 'LOG10_MAX', 'N_EDGES'),
                              default=(-1, 5, 7),
                              help='log-spaced boundaries, numpy.logspace(MIN, MAX, N). '
                              'Default: -1 5 7')
    group_choice.add_argument('--group-edges', nargs='+', type=float, metavar='E',
                              help='explicit, increasing group boundaries in eV')

    material = parser.add_argument_group('material (written into the .cn4 header)')
    material.add_argument('--z', nargs='+', type=float, default=None,
                          help='atomic number(s), e.g. 13 for Al, 22 for Ti')
    material.add_argument('--fractions', nargs='+', type=float, default=None,
                          help='element fractions (default: 1.0 for a single element)')

    options = parser.add_argument_group('options')
    options.add_argument('--rosseland-mean', choices=sorted(po.GROUP_MEAN_METHODS),
                         default='arithmetic',
                         help='how the Rosseland group mean is formed in step 1. '
                         '"arithmetic" (default) = plain average over photon energy, '
                         'as in the old scripts; "weighted" = dB/dT weighted harmonic '
                         'mean (from readHELIOS2.py, experimental).')
    options.add_argument('--zero-temperature', action='store_true',
                         help='add a T = 0 row with zero opacity to the .cn4 table '
                         '(the old scripts used zero_temperature=False)')

    args = parser.parse_args(argv)

    if args.cn4 and args.z is None:
        parser.error('--z is required when writing a .cn4 file')
    if args.z is not None:
        if args.fractions is None:
            if len(args.z) != 1:
                parser.error('give --fractions for more than one element')
            args.fractions = [1.0]
        if len(args.fractions) != len(args.z):
            parser.error('--z and --fractions need the same number of values')
    if not args.ppd and not args.cn4:
        parser.error('nothing to do: give --ppd and/or --cn4')
    return args


def main(argv=None):
    args = parse_args(argv)

    if args.group_edges:
        edges = np.array(args.group_edges)
    else:
        log_min, log_max, n_edges = args.log_groups
        edges = po.log_group_edges(log_min, log_max, int(n_edges))
    print('group boundaries (eV): ' + ', '.join('{:g}'.format(e) for e in edges))

    # Step 1: spectral -> group opacities (slow), stored as JSON.
    if args.ppd:
        table = po.read_ppd(args.ppd)
        converted = po.convert_to_groups(table, edges, rosseland_mean=args.rosseland_mean)
        po.save_group_json(converted, args.json)
        print('wrote ' + args.json)
    else:
        converted = po.load_group_json(args.json)

    # Step 2: group opacities -> IONMIX4.
    if args.cn4:
        group_table = po.GroupOpacityTable(converted, edges)
        group_table.write_ionmix(args.cn4, args.z, args.fractions,
                                 zero_temperature=args.zero_temperature)
        print('wrote ' + args.cn4)


if __name__ == '__main__':
    main()
