"""Independent numerical checks for the Lab 8 reconstruction. No ROOT required."""
import math
import unittest

from biot_savart import MU_0, circular_loop_field, magnetic_field, straight_wire_field


class TestFields(unittest.TestCase):
    def test_loop_axis(self):
        for i in range(-50, 51):
            z = i / 100
            bx, by, bz = circular_loop_field((0., 0., z), .1, 1.)
            exact = MU_0 * .1**2 / (2 * (.1**2 + z*z)**1.5)
            self.assertLess(abs(bz / exact - 1), 1e-11)
            self.assertLess(math.hypot(bx, by), 1e-18)

    def test_wire_lengths(self):
        for length in (.05, .1, .5, 1.):
            n = max(1000, 2 * math.ceil(length / .0002))
            for i in range(80):
                z = .01 + .49 * i / 79
                by = straight_wire_field(z, length, 1., n)[1]
                exact = MU_0 * length / (2 * math.pi * z * math.hypot(z, length))
                self.assertLess(abs(by / exact - 1), 1e-6)

    def test_rotation(self):
        field = magnetic_field((0., 0., .05), 1., lambda u: (u, 0., 0.),
                               lambda u: (1., 0., 0.), -.1, .1)
        by = straight_wire_field(.05, .1, 1.)[1]
        self.assertLess(abs(field[1] / by + 1), 1e-12)

    def test_off_axis_and_reversal(self):
        point = (.08, 0., .02)
        ref = circular_loop_field(point, .1, 1., 8192)
        fine = circular_loop_field(point, .1, 1., 16384)
        reverse = circular_loop_field(point, .1, -1.)
        self.assertLess(math.dist(ref, fine) / math.hypot(*fine), 1e-11)
        self.assertLess(math.dist(ref, [-x for x in reverse]) / math.hypot(*ref), 1e-11)

    def test_report_table_page_9(self):
        point = (.08, 0., .02)
        ref = circular_loop_field(point, .1, 1., 8192)
        # Rounded relative differences reported for 8 through 128 intervals.
        for n, wire_err, loop_err in [(8, .004684, .01940), (16, 1.848e-5, .06463),
                                      (32, 4.205e-7, .009690), (64, 2.641e-8, 8.771e-5),
                                      (128, 1.652e-9, 5.104e-9)]:
            exact = MU_0 * .1 / (2 * math.pi * .05 * math.hypot(.05, .1))
            wire = straight_wire_field(.05, .1, 1., n)[1]
            off = circular_loop_field(point, .1, 1., n)
            self.assertTrue(math.isclose(abs(wire / exact - 1), wire_err, rel_tol=5e-4))
            self.assertTrue(math.isclose(math.dist(off, ref) / math.hypot(*ref),
                                         loop_err, rel_tol=5e-4))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            circular_loop_field((.1, 0., 0.), .1, 1.)
        with self.assertRaises(ValueError):
            straight_wire_field(.05, .1, 1., 9)


if __name__ == "__main__":
    unittest.main()
