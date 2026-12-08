"""Run with: python3 test/test_sampling_and_energy.py [path/to/trento-3]."""

import math
import os
from pathlib import Path
import subprocess
import sys
import unittest


EXE = Path(sys.argv.pop(1) if len(sys.argv) > 1 else 'build/src/trento-3').resolve()
ENERGY = 5020.


def events(a, b, count, **options):
    settings = {'sqrts': ENERGY, 'random-seed': 123, **options}
    args = [arg for key, value in settings.items() for arg in ('--' + key, str(value))]
    result = subprocess.run([EXE, *args, a, b, str(count)], check=True,
                            capture_output=True, text=True, timeout=60,
                            env={**os.environ, 'OMP_NUM_THREADS': '2'})
    return [list(map(float, line.split())) for line in result.stdout.splitlines()]


class SamplingAndEnergy(unittest.TestCase):
    def test_deposition_width_does_not_remove_nn_collisions(self):
        rows = events('p', 'p', 1000, **{'form-width': 1., 'nucleon-width': .4,
                                          'grid-max': 4., 'grid-step': .4, 'b-max': 6.,
                                          'nsteps-etas': 3})
        # About 26.5% of the 68.1 mb sits outside the old 2.4 fm cutoff.
        tail = sum(row[1] > 2.4 for row in rows) / len(rows)
        self.assertAlmostEqual(tail, .265, delta=.06)

    def check_budget(self, b, participants, mid_norm, constituents=1.):
        n_eta, eta_max = 801, 20.
        rows = events('p', b, 2, **{'b-max': 1e-5, 'npart-min': participants - 1,
                                    'npart-max': participants, 'fluctuation': 1e-7,
                                    'overall-norm': 1., 'mid-power': 0., 'mid-norm': mid_norm,
                                    'constit-number': constituents,
                                    'grid-max': 8., 'grid-step': .2, 'nsteps-etas': n_eta,
                                    'etasgrid-max': eta_max})
        deta = 2 * eta_max / n_eta
        eta = [-eta_max + i * deta for i in range(n_eta)]
        for row in rows:
            # Each rapidity bin stores dET/deta and four (eccentricity, angle) pairs.
            profile = row[-9 * n_eta::9]
            self.assertEqual(len(profile), n_eta)
            incoming_e = row[2] * ENERGY / 2
            incoming_pz = (row[3] - row[4]) * math.sqrt((ENERGY / 2)**2 - .938272**2)
            energy = deta * sum(d * math.cosh(y) for d, y in zip(profile, eta))
            momentum = deta * sum(d * math.sinh(y) for d, y in zip(profile, eta))
            # The existing high-energy fragment prescription and finite grid are approximate.
            self.assertAlmostEqual(energy / incoming_e, 1., delta=.005)
            self.assertAlmostEqual(momentum / incoming_e, incoming_pz / incoming_e, delta=.005)

    def test_symmetric_participant_energy(self):
        for mid_norm in (15., 35.):
            with self.subTest(mid_norm=mid_norm):
                self.check_budget('p', 2, mid_norm)

    def test_asymmetric_participant_energy_and_momentum(self):
        self.check_budget('d', 3, 35.)

    def test_fractional_constituent_count_does_not_change_participant_energy(self):
        self.check_budget('d', 3, 35., constituents=2.4)


if __name__ == '__main__':
    unittest.main()
