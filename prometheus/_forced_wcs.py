"""Validated approximations to an exposure's celestial WCS."""
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.wcs.utils import wcs_to_celestial_frame
from numpy.polynomial.polynomial import polyvander2d

try:
    from ._models_cpp import project_forced_coordinates
except ImportError:
    project_forced_coordinates = None


class ExposureProjection:
    def __init__(self, wcs, shape):
        self.wcs = wcs
        self.limit = np.asarray(shape[::-1], dtype=float) - 1
        center = wcs.pixel_to_world(*(self.limit / 2))
        self.ra = center.ra.deg
        self.dec = center.dec.deg
        self.cosdec = np.cos(center.dec.rad)

    def sky(self, ra, dec):
        return np.column_stack((((ra - self.ra + 180) % 360 - 180) * self.cosdec,
                                dec - self.dec))

    def radec(self, sky):
        return np.column_stack(((self.ra + sky[:, 0] / self.cosdec) % 360,
                                self.dec + sky[:, 1]))

    def exact_sky(self, pixels):
        world = self.wcs.pixel_to_world(*pixels.T)
        return self.sky(world.ra.deg, world.dec.deg)

    def select(self, rows):
        """Return the projection for a subset of the anchored sources.

        Detector-wide projections do not depend on the source list.
        """
        return self

    def to_pixels(self, ra, dec):
        sky = self.sky(ra, dec)
        pixels, valid = self.approximate_pixels(sky)
        if not valid.all():
            pixels[~valid] = np.column_stack(self.wcs.world_to_pixel(
                SkyCoord(ra[~valid], dec[~valid], unit='deg')))
        return pixels

    def to_world(self, pixels):
        sky, valid = self.approximate_sky(pixels)
        if not valid.all():
            sky[~valid] = self.exact_sky(pixels[~valid])
        return self.radec(sky)


class AffineProjection(ExposureProjection):
    radius = 0.5

    def __init__(self, wcs, shape, anchors, tolerance):
        super().__init__(wcs, shape)
        sky = self.exact_sky(anchors)
        x = (self.exact_sky(anchors + [0.1, 0]) - self.exact_sky(anchors - [0.1, 0])) / 0.2
        y = (self.exact_sky(anchors + [0, 0.1]) - self.exact_sky(anchors - [0, 0.1])) / 0.2
        jac = np.stack((x, y), axis=-1)
        valid = np.isfinite(jac).all(axis=(1, 2))
        jac[~valid] = np.eye(2)
        valid &= np.abs(np.linalg.det(jac)) > 1e-20
        jac[~valid] = np.eye(2)
        inverse = np.linalg.inv(jac)
        self.forward = np.column_stack((anchors, sky, jac.reshape(-1, 4)))
        self.inverse = np.column_stack((sky, anchors, inverse.reshape(-1, 4)))
        self.valid = valid & np.isfinite(sky).all(axis=1)
        for dx, dy in ((-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)):
            step = np.array([dx, dy]) * (self.radius * 1.1)
            exact = self.exact_sky(anchors + step)
            predicted = sky + jac @ step
            self.valid &= np.linalg.norm(exact - predicted, axis=1) <= tolerance

    def select(self, rows):
        """Restrict the per-source linearizations to ``rows``.

        The affine coefficients are anchored to the sources supplied when
        the projection was built, in that order. Later sweeps that fit
        only the unfrozen sources must use the matching subset.
        """
        if rows is None:
            return self
        subset = object.__new__(type(self))
        subset.__dict__.update(self.__dict__)
        subset.forward = np.ascontiguousarray(self.forward[rows])
        subset.inverse = np.ascontiguousarray(self.inverse[rows])
        subset.valid = self.valid[rows]
        return subset

    def inside(self, pixels):
        return self.valid & (np.abs(pixels - self.forward[:, :2]) <= self.radius).all(axis=1)

    def approximate_pixels(self, sky):
        pixels = project_forced_coordinates(sky, self.inverse)
        return pixels, self.inside(pixels)

    def approximate_sky(self, pixels):
        return project_forced_coordinates(pixels, self.forward), self.inside(pixels)


class PolynomialProjection(ExposureProjection):
    def __init__(self, wcs, shape, tolerance):
        super().__init__(wcs, shape)
        fit = self.grid(19)
        check = self.grid(34)
        sky = self.exact_sky(fit)
        check_sky = self.exact_sky(check)
        self.scale = np.max(np.abs(sky), axis=0)
        self.valid = False
        if not np.isfinite(sky).all() or not np.isfinite(check_sky).all() or np.any(self.scale <= 0):
            return
        for degree in (3, 5, 7):
            self.forward = self.fit(2 * fit / self.limit - 1, sky, degree)
            self.inverse = self.fit(sky / self.scale, fit, degree)
            forward, _ = self.approximate_sky(check)
            inverse, _ = self.approximate_pixels(check_sky)
            inverse_sky = self.exact_sky(inverse)
            worst = max(np.linalg.norm(forward - check_sky, axis=1).max(),
                        np.linalg.norm(inverse_sky - check_sky, axis=1).max())
            if worst <= tolerance:
                self.valid = True
                break

    def grid(self, n):
        grid = np.linspace(0, 1, n)
        return np.column_stack([a.ravel() for a in np.meshgrid(grid, grid)]) * self.limit

    @staticmethod
    def fit(points, target, degree):
        design = polyvander2d(*points.T, [degree, degree])
        coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
        return np.ascontiguousarray(coefficients.T.reshape(2, degree + 1, degree + 1))

    def inside(self, pixels):
        return self.valid & ((pixels >= 0) & (pixels <= self.limit)).all(axis=1)

    def approximate_pixels(self, sky):
        pixels = project_forced_coordinates(sky / self.scale, self.inverse)
        return pixels, self.inside(pixels) & (np.abs(sky) <= self.scale).all(axis=1)

    def approximate_sky(self, pixels):
        return project_forced_coordinates(2 * pixels / self.limit - 1, self.forward), self.inside(pixels)


def build_projection(mode, wcs, shape, anchors, tolerance_mas):
    if (project_forced_coordinates is None or min(shape) < 2
            or wcs_to_celestial_frame(wcs).name != 'icrs'):
        return None
    tolerance = tolerance_mas / 3_600_000
    if mode == 'affine':
        return AffineProjection(wcs, shape, anchors, tolerance)
    projection = PolynomialProjection(wcs, shape, tolerance)
    return projection if projection.valid else None
