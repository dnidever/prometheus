#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

void bind_extraction(py::module_& module);
using FloatImage = py::array_t<float, py::array::c_style | py::array::forcecast>;
using ImageMask = py::array_t<bool, py::array::c_style | py::array::forcecast>;
FloatImage estimate_sequential_background(const FloatImage&, const ImageMask&,
                                          py::ssize_t, py::ssize_t);

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

struct GaussianParameters {
    double amplitude;
    double x0;
    double y0;
    double xsigma;
    double ysigma;
    double theta;
};

struct Ellipse {
    double cxx;
    double cyy;
    double cxy;
};

Ellipse ellipse_coefficients(double xsigma, double ysigma, double theta) {
    const double cost = std::cos(theta);
    const double sint = std::sin(theta);
    const double xsig2 = xsigma * xsigma;
    const double ysig2 = ysigma * ysigma;
    return {
        cost * cost / xsig2 + sint * sint / ysig2,
        sint * sint / xsig2 + cost * cost / ysig2,
        2.0 * cost * sint * (1.0 / xsig2 - 1.0 / ysig2),
    };
}

GaussianParameters parse_gaussian_parameters(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars) {
    if (pars.ndim() != 1 || pars.shape(0) < 6) {
        throw py::value_error(
            "Gaussian parameters must be a one-dimensional array with at least "
            "six values: amplitude, x0, y0, xsigma, ysigma, theta");
    }
    const auto p = pars.unchecked<1>();
    if (!(p(3) > 0.0) || !(p(4) > 0.0)) {
        throw py::value_error("Gaussian xsigma and ysigma must be positive");
    }
    return {p(0), p(1), p(2), p(3), p(4), p(5)};
}

void evaluate_gaussian_sample(
    double x,
    double y,
    const GaussianParameters& p,
    int nderiv,
    double* output) {
    const double cost = std::cos(p.theta);
    const double sint = std::sin(p.theta);
    const double cost2 = cost * cost;
    const double sint2 = sint * sint;
    const double sin2t = std::sin(2.0 * p.theta);
    const double cos2t = std::cos(2.0 * p.theta);
    const double xsig2 = p.xsigma * p.xsigma;
    const double ysig2 = p.ysigma * p.ysigma;
    const double xsig3 = xsig2 * p.xsigma;
    const double ysig3 = ysig2 * p.ysigma;

    const double a = 0.5 * (cost2 / xsig2 + sint2 / ysig2);
    const double b = 0.5 * (sin2t / xsig2 - sin2t / ysig2);
    const double c = 0.5 * (sint2 / xsig2 + cost2 / ysig2);
    const double u = x - p.x0;
    const double v = y - p.y0;
    const double u2 = u * u;
    const double v2 = v * v;
    const double model =
        p.amplitude * std::exp(-(a * u2 + b * u * v + c * v2));

    output[0] += model;
    if (nderiv >= 1) {
        output[1] += model / p.amplitude;
    }
    if (nderiv >= 2) {
        output[2] += model * (2.0 * a * u + b * v);
    }
    if (nderiv >= 3) {
        output[3] += model * (b * u + 2.0 * c * v);
    }
    if (nderiv >= 4) {
        const double da = -cost2 / xsig3;
        const double db = -sin2t / xsig3;
        const double dc = -sint2 / xsig3;
        output[4] += -model * (da * u2 + db * u * v + dc * v2);
    }
    if (nderiv >= 5) {
        const double da = -sint2 / ysig3;
        const double db = sin2t / ysig3;
        const double dc = -cost2 / ysig3;
        output[5] += -model * (da * u2 + db * u * v + dc * v2);
    }
    if (nderiv >= 6) {
        const double da =
            sint * cost * (1.0 / ysig2 - 1.0 / xsig2);
        const double db = cos2t / xsig2 - cos2t / ysig2;
        const double dc = -da;
        output[6] += -model * (da * u2 + db * u * v + dc * v2);
    }
}

py::tuple gaussian2d(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& x,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& y,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars,
    int nderiv,
    int osamp) {
    if (x.size() != y.size()) {
        throw py::value_error("x and y must contain the same number of values");
    }
    if (nderiv < 0 || nderiv > 6) {
        throw py::value_error("nderiv must be between 0 and 6");
    }
    if (osamp < 1) {
        throw py::value_error("osamp must be at least 1");
    }

    const auto p = parse_gaussian_parameters(pars);
    const auto x_values = x.unchecked<1>();
    const auto y_values = y.unchecked<1>();
    const py::ssize_t npix = x.size();

    py::array_t<double> model(npix);
    py::array_t<double> jacobian({npix, static_cast<py::ssize_t>(nderiv)});
    auto model_out = model.mutable_unchecked<1>();
    auto jac_out = jacobian.mutable_unchecked<2>();

    const double inverse_sample_count = 1.0 / static_cast<double>(osamp * osamp);
    for (py::ssize_t pixel = 0; pixel < npix; ++pixel) {
        std::array<double, 7> values{};
        for (int iy = 0; iy < osamp; ++iy) {
            const double dy =
                (static_cast<double>(iy) + 0.5) / osamp - 0.5;
            for (int ix = 0; ix < osamp; ++ix) {
                const double dx =
                    (static_cast<double>(ix) + 0.5) / osamp - 0.5;
                evaluate_gaussian_sample(
                    x_values(pixel) + dx,
                    y_values(pixel) + dy,
                    p,
                    nderiv,
                    values.data());
            }
        }
        model_out(pixel) = values[0] * inverse_sample_count;
        for (int derivative = 0; derivative < nderiv; ++derivative) {
            jac_out(pixel, derivative) =
                values[derivative + 1] * inverse_sample_count;
        }
    }
    return py::make_tuple(std::move(model), std::move(jacobian));
}

double gaussian2d_flux(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars) {
    const auto p = parse_gaussian_parameters(pars);
    return 2.0 * kPi * p.amplitude * p.xsigma * p.ysigma;
}

double gaussian2d_fwhm(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars) {
    const auto p = parse_gaussian_parameters(pars);
    const double major = std::max(p.xsigma, p.ysigma);
    const double minor = std::min(p.xsigma, p.ysigma);
    return ((2.0 * major + minor) / 3.0) * 2.35482;
}

struct MoffatParameters {
    double amplitude;
    double x0;
    double y0;
    double xsigma;
    double ysigma;
    double theta;
    double beta;
    Ellipse ellipse;
};

MoffatParameters parse_moffat_parameters(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars) {
    if (pars.ndim() != 1 || pars.shape(0) < 7) {
        throw py::value_error(
            "Moffat parameters must contain amplitude, x0, y0, xsigma, "
            "ysigma, theta, beta");
    }
    const auto p = pars.unchecked<1>();
    if (!(p(3) > 0.0) || !(p(4) > 0.0) || !(p(6) > 1.0)) {
        throw py::value_error(
            "Moffat sigmas must be positive and beta must be greater than 1");
    }
    return {
        p(0), p(1), p(2), p(3), p(4), p(5), p(6),
        ellipse_coefficients(p(3), p(4), p(5)),
    };
}

void evaluate_moffat_sample(
    double x,
    double y,
    const MoffatParameters& p,
    int nderiv,
    double* output) {
    const double u = x - p.x0;
    const double v = y - p.y0;
    const double u2 = u * u;
    const double v2 = v * v;
    const double radius2 =
        p.ellipse.cxx * u2 + p.ellipse.cyy * v2 +
        p.ellipse.cxy * u * v;
    const double denominator = 1.0 + radius2;
    const double model = p.amplitude / std::pow(denominator, p.beta);
    output[0] += model;
    if (nderiv >= 1) {
        output[1] += model / p.amplitude;
    }
    if (nderiv >= 2) {
        output[2] += p.beta * model / denominator *
                     (2.0 * p.ellipse.cxx * u + p.ellipse.cxy * v);
    }
    if (nderiv >= 3) {
        output[3] += p.beta * model / denominator *
                     (p.ellipse.cxy * u + 2.0 * p.ellipse.cyy * v);
    }

    const double cost = std::cos(p.theta);
    const double sint = std::sin(p.theta);
    const double cost2 = cost * cost;
    const double sint2 = sint * sint;
    const double sin2t = std::sin(2.0 * p.theta);
    const double common = -2.0 * p.beta * model / denominator;
    if (nderiv >= 4) {
        const double xsig3 = p.xsigma * p.xsigma * p.xsigma;
        output[4] += common *
                     (-cost2 / xsig3 * u2 -
                      sin2t / xsig3 * u * v -
                      sint2 / xsig3 * v2);
    }
    if (nderiv >= 5) {
        const double ysig3 = p.ysigma * p.ysigma * p.ysigma;
        output[5] += common *
                     (-sint2 / ysig3 * u2 +
                      sin2t / ysig3 * u * v -
                      cost2 / ysig3 * v2);
    }
    if (nderiv >= 6 && p.xsigma != p.ysigma) {
        const double xsig2 = p.xsigma * p.xsigma;
        const double ysig2 = p.ysigma * p.ysigma;
        const double da =
            sint * cost * (1.0 / ysig2 - 1.0 / xsig2);
        const double db =
            std::cos(2.0 * p.theta) / xsig2 -
            std::cos(2.0 * p.theta) / ysig2;
        output[6] += common * (da * u2 + db * u * v - da * v2);
    }
    if (nderiv >= 7) {
        output[7] += -model * std::log(denominator);
    }
}

template <std::size_t N, typename Parameters, typename Evaluator>
py::tuple evaluate_pixels(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& x,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& y,
    const Parameters& parameters,
    int nderiv,
    int osamp,
    int max_derivatives,
    Evaluator evaluator) {
    if (x.ndim() != 1 || y.ndim() != 1 || x.size() != y.size()) {
        throw py::value_error(
            "x and y must be one-dimensional arrays with equal lengths");
    }
    if (nderiv < 0 || nderiv > max_derivatives) {
        throw py::value_error("invalid number of derivatives requested");
    }
    if (osamp < 1) {
        throw py::value_error("osamp must be at least 1");
    }
    const auto xv = x.unchecked<1>();
    const auto yv = y.unchecked<1>();
    const py::ssize_t npix = x.size();
    py::array_t<double> model(npix);
    py::array_t<double> jacobian(
        {npix, static_cast<py::ssize_t>(nderiv)});
    auto model_out = model.mutable_unchecked<1>();
    auto jac_out = jacobian.mutable_unchecked<2>();
    const double norm = 1.0 / static_cast<double>(osamp * osamp);
    for (py::ssize_t pixel = 0; pixel < npix; ++pixel) {
        std::array<double, N> values{};
        for (int iy = 0; iy < osamp; ++iy) {
            const double dy = (static_cast<double>(iy) + 0.5) / osamp - 0.5;
            for (int ix = 0; ix < osamp; ++ix) {
                const double dx =
                    (static_cast<double>(ix) + 0.5) / osamp - 0.5;
                evaluator(
                    xv(pixel) + dx,
                    yv(pixel) + dy,
                    parameters,
                    nderiv,
                    values.data());
            }
        }
        model_out(pixel) = values[0] * norm;
        for (int derivative = 0; derivative < nderiv; ++derivative) {
            jac_out(pixel, derivative) = values[derivative + 1] * norm;
        }
    }
    return py::make_tuple(std::move(model), std::move(jacobian));
}

py::tuple moffat2d(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& x,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& y,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars,
    int nderiv,
    int osamp) {
    return evaluate_pixels<8>(
        x, y, parse_moffat_parameters(pars), nderiv, osamp, 7,
        evaluate_moffat_sample);
}

double moffat2d_flux(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars) {
    const auto p = parse_moffat_parameters(pars);
    return p.amplitude * p.xsigma * p.ysigma * kPi / (p.beta - 1.0);
}

double moffat2d_fwhm(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars) {
    const auto p = parse_moffat_parameters(pars);
    const double major = std::max(p.xsigma, p.ysigma);
    const double minor = std::min(p.xsigma, p.ysigma);
    const double mean_sigma = (2.0 * major + minor) / 3.0;
    return 2.0 * std::abs(mean_sigma) *
           std::sqrt(std::pow(2.0, 1.0 / p.beta) - 1.0);
}

struct PennyParameters {
    double amplitude;
    double x0;
    double y0;
    double xsigma;
    double ysigma;
    double theta;
    double relative_amplitude;
    double wing_sigma;
    Ellipse ellipse;
};

PennyParameters parse_penny_parameters(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars) {
    if (pars.ndim() != 1 || pars.shape(0) < 8) {
        throw py::value_error(
            "Penny parameters must contain amplitude, x0, y0, xsigma, "
            "ysigma, theta, relative_amplitude, wing_sigma");
    }
    const auto p = pars.unchecked<1>();
    if (!(p(3) > 0.0) || !(p(4) > 0.0) || !(p(7) > 0.0) ||
        p(6) < 0.0 || p(6) > 1.0) {
        throw py::value_error(
            "Penny sigmas must be positive and relative_amplitude must be "
            "between 0 and 1");
    }
    return {
        p(0), p(1), p(2), p(3), p(4), p(5), p(6), p(7),
        ellipse_coefficients(p(3), p(4), p(5)),
    };
}

void evaluate_penny_sample(
    double x,
    double y,
    const PennyParameters& p,
    int nderiv,
    double* output) {
    constexpr double beta = 1.2;
    const double u = x - p.x0;
    const double v = y - p.y0;
    const double u2 = u * u;
    const double v2 = v * v;
    const double gaussian_exponent =
        -0.5 * (p.ellipse.cxx * u2 + p.ellipse.cxy * u * v +
                p.ellipse.cyy * v2);
    const double core =
        p.amplitude * (1.0 - p.relative_amplitude) *
        std::exp(gaussian_exponent);
    const double sigma2 = p.wing_sigma * p.wing_sigma;
    const double radius2 = (u2 + v2) / sigma2;
    const double wing =
        p.amplitude * p.relative_amplitude /
        std::pow(1.0 + radius2, beta);
    const double model = core + wing;
    output[0] += model;
    if (nderiv >= 1) {
        output[1] += model / p.amplitude;
    }
    if (nderiv >= 2) {
        output[2] +=
            0.5 * core *
                (2.0 * p.ellipse.cxx * u + p.ellipse.cxy * v) +
            2.0 * beta * wing * u / (sigma2 * (1.0 + radius2));
    }
    if (nderiv >= 3) {
        output[3] +=
            0.5 * core *
                (2.0 * p.ellipse.cyy * v + p.ellipse.cxy * u) +
            2.0 * beta * wing * v / (sigma2 * (1.0 + radius2));
    }

    const double cost = std::cos(p.theta);
    const double sint = std::sin(p.theta);
    const double cost2 = cost * cost;
    const double sint2 = sint * sint;
    const double sin2t = std::sin(2.0 * p.theta);
    if (nderiv >= 4) {
        const double xsig3 = p.xsigma * p.xsigma * p.xsigma;
        output[4] +=
            -core * (-cost2 / xsig3 * u2 -
                     sin2t / xsig3 * u * v -
                     sint2 / xsig3 * v2);
    }
    if (nderiv >= 5) {
        const double ysig3 = p.ysigma * p.ysigma * p.ysigma;
        output[5] +=
            -core * (-sint2 / ysig3 * u2 +
                     sin2t / ysig3 * u * v -
                     cost2 / ysig3 * v2);
    }
    if (nderiv >= 6 && p.xsigma != p.ysigma) {
        const double xsig2 = p.xsigma * p.xsigma;
        const double ysig2 = p.ysigma * p.ysigma;
        const double da =
            sint * cost * (1.0 / ysig2 - 1.0 / xsig2);
        const double db =
            std::cos(2.0 * p.theta) / xsig2 -
            std::cos(2.0 * p.theta) / ysig2;
        output[6] += -core * (da * u2 + db * u * v - da * v2);
    }
    if (nderiv >= 7) {
        output[7] +=
            -core / (1.0 - p.relative_amplitude) +
            wing / p.relative_amplitude;
    }
    if (nderiv >= 8) {
        output[8] +=
            2.0 * beta * wing * (u2 + v2) /
            (std::pow(p.wing_sigma, 3) * (1.0 + radius2));
    }
}

py::tuple penny2d(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& x,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& y,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars,
    int nderiv,
    int osamp) {
    return evaluate_pixels<9>(
        x, y, parse_penny_parameters(pars), nderiv, osamp, 8,
        evaluate_penny_sample);
}

double penny2d_flux(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars) {
    constexpr double beta = 1.2;
    const auto p = parse_penny_parameters(pars);
    const double core =
        2.0 * kPi * p.amplitude * (1.0 - p.relative_amplitude) *
        p.xsigma * p.ysigma;
    const double wing =
        p.amplitude * p.relative_amplitude * p.wing_sigma * p.wing_sigma *
        kPi / (beta - 1.0);
    return core + wing;
}

double penny2d_fwhm(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars) {
    const auto p = parse_penny_parameters(pars);
    const double major = std::max(p.xsigma, p.ysigma);
    const double minor = std::min(p.xsigma, p.ysigma);
    const double mean_sigma = (2.0 * major + minor) / 3.0;
    if (p.relative_amplitude == 0.0) {
        return mean_sigma * 2.35482;
    }
    const auto profile = [&p, mean_sigma](double radius) {
        constexpr double beta = 1.2;
        const double core =
            (1.0 - p.relative_amplitude) *
            std::exp(-0.5 * radius * radius /
                     (mean_sigma * mean_sigma));
        const double wing =
            p.relative_amplitude /
            std::pow(
                1.0 + radius * radius /
                          (p.wing_sigma * p.wing_sigma),
                beta);
        return core + wing;
    };
    double lower = 0.0;
    double upper = std::max(mean_sigma * 2.35482, p.wing_sigma * 4.0);
    while (profile(upper) > 0.5) {
        upper *= 2.0;
    }
    for (int iteration = 0; iteration < 80; ++iteration) {
        const double midpoint = 0.5 * (lower + upper);
        if (profile(midpoint) > 0.5) {
            lower = midpoint;
        } else {
            upper = midpoint;
        }
    }
    return lower + upper;
}

struct GaussPowerParameters {
    double amplitude;
    double x0;
    double y0;
    double xsigma;
    double ysigma;
    double theta;
    double beta4;
    double beta6;
    Ellipse ellipse;
};

GaussPowerParameters parse_gausspow_parameters(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars) {
    if (pars.ndim() != 1 || pars.shape(0) < 8) {
        throw py::value_error(
            "Gauss-power parameters must contain amplitude, x0, y0, xsigma, "
            "ysigma, theta, beta4, beta6");
    }
    const auto p = pars.unchecked<1>();
    if (!(p(3) > 0.0) || !(p(4) > 0.0) || p(6) < 0.0 || p(7) < 0.0) {
        throw py::value_error(
            "Gauss-power sigmas must be positive and beta terms non-negative");
    }
    return {
        p(0), p(1), p(2), p(3), p(4), p(5), p(6), p(7),
        ellipse_coefficients(p(3), p(4), p(5)),
    };
}

void evaluate_gausspow_sample(
    double x,
    double y,
    const GaussPowerParameters& p,
    int nderiv,
    double* output) {
    const double u = x - p.x0;
    const double v = y - p.y0;
    const double u2 = u * u;
    const double v2 = v * v;
    const double z2 =
        0.5 * (p.ellipse.cxx * u2 + p.ellipse.cxy * u * v +
               p.ellipse.cyy * v2);
    const double z22 = z2 * z2;
    const double z23 = z22 * z2;
    const double denominator =
        1.0 + z2 + 0.5 * p.beta4 * z22 +
        (1.0 / 6.0) * p.beta6 * z23;
    const double model = p.amplitude / denominator;
    const double derivative_denominator =
        1.0 + p.beta4 * z2 + 0.5 * p.beta6 * z22;
    const double common = model / denominator * derivative_denominator;
    output[0] += model;
    if (nderiv >= 1) {
        output[1] += model / p.amplitude;
    }
    if (nderiv >= 2) {
        output[2] +=
            common * 0.5 *
            (2.0 * p.ellipse.cxx * u + p.ellipse.cxy * v);
    }
    if (nderiv >= 3) {
        output[3] +=
            common * 0.5 *
            (2.0 * p.ellipse.cyy * v + p.ellipse.cxy * u);
    }
    const double cost = std::cos(p.theta);
    const double sint = std::sin(p.theta);
    const double cost2 = cost * cost;
    const double sint2 = sint * sint;
    const double sin2t = std::sin(2.0 * p.theta);
    if (nderiv >= 4) {
        const double xsig3 = p.xsigma * p.xsigma * p.xsigma;
        output[4] +=
            -common * (-cost2 / xsig3 * u2 -
                       sin2t / xsig3 * u * v -
                       sint2 / xsig3 * v2);
    }
    if (nderiv >= 5) {
        const double ysig3 = p.ysigma * p.ysigma * p.ysigma;
        output[5] +=
            -common * (-sint2 / ysig3 * u2 +
                       sin2t / ysig3 * u * v -
                       cost2 / ysig3 * v2);
    }
    if (nderiv >= 6 && p.xsigma != p.ysigma) {
        const double xsig2 = p.xsigma * p.xsigma;
        const double ysig2 = p.ysigma * p.ysigma;
        const double da =
            sint * cost * (1.0 / ysig2 - 1.0 / xsig2);
        const double db =
            std::cos(2.0 * p.theta) / xsig2 -
            std::cos(2.0 * p.theta) / ysig2;
        output[6] += -common * (da * u2 + db * u * v - da * v2);
    }
    if (nderiv >= 7) {
        output[7] += -(model / denominator) * 0.5 * z22;
    }
    if (nderiv >= 8) {
        output[8] += -(model / denominator) * (1.0 / 6.0) * z23;
    }
}

py::tuple gausspow2d(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& x,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& y,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars,
    int nderiv,
    int osamp) {
    return evaluate_pixels<9>(
        x, y, parse_gausspow_parameters(pars), nderiv, osamp, 8,
        evaluate_gausspow_sample);
}

double gausspow2d_flux(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars) {
    const auto p = parse_gausspow_parameters(pars);
    const double integral =
        0.20326739 /
        (0.019689948 + 0.023564239 * std::pow(p.beta4, 0.63367201) +
         0.044905046 * std::pow(p.beta6, 0.28862448));
    return kPi * p.amplitude * p.xsigma * p.ysigma * integral;
}

double gausspow2d_fwhm(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars) {
    const auto p = parse_gausspow_parameters(pars);
    const double major = std::max(p.xsigma, p.ysigma);
    const double minor = std::min(p.xsigma, p.ysigma);
    const double mean_sigma = (2.0 * major + minor) / 3.0;
    const auto profile = [&p, mean_sigma](double radius) {
        const double z2 =
            0.5 * radius * radius / (mean_sigma * mean_sigma);
        return 1.0 /
               (1.0 + z2 + 0.5 * p.beta4 * z2 * z2 +
                (1.0 / 6.0) * p.beta6 * z2 * z2 * z2);
    };
    double lower = 0.0;
    double upper = mean_sigma * 2.35482;
    while (profile(upper) > 0.5) {
        upper *= 2.0;
    }
    for (int iteration = 0; iteration < 80; ++iteration) {
        const double midpoint = 0.5 * (lower + upper);
        if (profile(midpoint) > 0.5) {
            lower = midpoint;
        } else {
            upper = midpoint;
        }
    }
    return lower + upper;
}

struct SersicParameters {
    double amplitude;
    double x0;
    double y0;
    double k;
    double alpha;
    double axis_ratio;
    double theta;
    Ellipse ellipse;
};

SersicParameters parse_sersic_parameters(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars) {
    if (pars.ndim() != 1 || pars.shape(0) < 7) {
        throw py::value_error(
            "Sersic parameters must contain amplitude, x0, y0, k, alpha, "
            "axis_ratio, theta");
    }
    const auto p = pars.unchecked<1>();
    for (py::ssize_t index = 0; index < 7; ++index) {
        if (!std::isfinite(p(index))) {
            throw py::value_error("Sersic parameters must be finite");
        }
    }
    if (!(p(3) > 0.0) || !(p(4) > 0.0) ||
        !(p(5) > 0.0) || p(5) > 1.0) {
        throw py::value_error(
            "Sersic k and alpha must be positive and axis_ratio must be "
            "in (0, 1]");
    }
    return {
        p(0), p(1), p(2), p(3), p(4), p(5), p(6),
        ellipse_coefficients(1.0, p(5), p(6)),
    };
}

void evaluate_sersic_sample(
    double x,
    double y,
    const SersicParameters& p,
    int nderiv,
    double* output) {
    const double u = x - p.x0;
    const double v = y - p.y0;
    const double u2 = u * u;
    const double v2 = v * v;
    const double radius_squared =
        std::max(
            0.0,
            p.ellipse.cxx * u2 + p.ellipse.cxy * u * v +
                p.ellipse.cyy * v2);
    const double radius = std::sqrt(radius_squared);
    const double radius_alpha =
        radius == 0.0 ? 0.0 : std::pow(radius, p.alpha);
    const double model = p.amplitude * std::exp(-p.k * radius_alpha);
    output[0] += model;
    if (nderiv >= 1) {
        output[1] += model / p.amplitude;
    }
    if (radius == 0.0) {
        return;
    }

    const double radial_factor =
        p.k * p.alpha * std::pow(radius, p.alpha - 2.0);
    if (nderiv >= 2) {
        output[2] +=
            0.5 * model * radial_factor *
            (2.0 * p.ellipse.cxx * u + p.ellipse.cxy * v);
    }
    if (nderiv >= 3) {
        output[3] +=
            0.5 * model * radial_factor *
            (2.0 * p.ellipse.cyy * v + p.ellipse.cxy * u);
    }
    if (nderiv >= 4) {
        output[4] += -model * radius_alpha;
    }
    if (nderiv >= 5) {
        output[5] += -model * p.k * std::log(radius) * radius_alpha;
    }

    const double cost = std::cos(p.theta);
    const double sint = std::sin(p.theta);
    const double cost2 = cost * cost;
    const double sint2 = sint * sint;
    const double sin2t = std::sin(2.0 * p.theta);
    if (nderiv >= 6) {
        const double ratio3 =
            p.axis_ratio * p.axis_ratio * p.axis_ratio;
        const double da = -2.0 * sint2 / ratio3;
        const double db = 2.0 * sin2t / ratio3;
        const double dc = -2.0 * cost2 / ratio3;
        output[6] +=
            -0.5 * model * radial_factor *
            (da * u2 + db * u * v + dc * v2);
    }
    if (nderiv >= 7 && p.axis_ratio != 1.0) {
        const double ratio2 = p.axis_ratio * p.axis_ratio;
        const double da = sint * cost * (1.0 / ratio2 - 1.0);
        const double db =
            std::cos(2.0 * p.theta) *
            (1.0 - 1.0 / ratio2);
        output[7] +=
            -model * radial_factor *
            (da * u2 + db * u * v - da * v2);
    }
}

py::tuple sersic2d(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& x,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& y,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars,
    int nderiv,
    int osamp) {
    return evaluate_pixels<8>(
        x, y, parse_sersic_parameters(pars), nderiv, osamp, 7,
        evaluate_sersic_sample);
}

double sersic2d_flux(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars) {
    const auto p = parse_sersic_parameters(pars);
    const double exponent = 2.0 / p.alpha;
    return
        2.0 * kPi * p.axis_ratio * p.amplitude *
        std::tgamma(exponent) /
        (p.alpha * std::pow(p.k, exponent));
}

double sersic2d_fwhm(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars) {
    const auto p = parse_sersic_parameters(pars);
    const double half_radius =
        std::pow(std::log(2.0) / p.k, 1.0 / p.alpha);
    const double mean_radius =
        (2.0 * half_radius + half_radius * p.axis_ratio) / 3.0;
    return mean_radius * 2.35482;
}

py::tuple gaussian2d_sigtheta2abc(double xsigma, double ysigma, double theta) {
    if (!(xsigma > 0.0) || !(ysigma > 0.0)) {
        throw py::value_error("xsigma and ysigma must be positive");
    }
    const auto ellipse = ellipse_coefficients(xsigma, ysigma, theta);
    return py::make_tuple(ellipse.cxx, ellipse.cxy, ellipse.cyy);
}

py::tuple gaussian2d_abc2sigtheta(double a, double b, double c) {
    if (!(a > 0.0) || !(c > 0.0) || !(4.0 * a * c > b * b)) {
        throw py::value_error(
            "a, b, c must describe a positive-definite ellipse");
    }
    double theta = 0.0;
    if (a != c && b != 0.0) {
        theta = 0.5 * std::atan2(b, a - c);
    }
    if (theta == 0.0) {
        return py::make_tuple(
            1.0 / std::sqrt(a), 1.0 / std::sqrt(c), theta);
    }
    const double sin2t = std::sin(2.0 * theta);
    const double xsigma =
        std::sqrt(2.0 / (b / sin2t + a + c));
    const double ysigma =
        std::sqrt(1.0 / (a + c - 1.0 / (xsigma * xsigma)));
    return py::make_tuple(xsigma, ysigma, theta);
}

py::tuple model2d(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& x,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& y,
    int psf_type,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars,
    int nderiv,
    int osamp) {
    switch (psf_type) {
        case 1:
            return gaussian2d(x, y, pars, nderiv, osamp);
        case 2:
            return moffat2d(x, y, pars, nderiv, osamp);
        case 3:
            return penny2d(x, y, pars, nderiv, osamp);
        case 4:
            return gausspow2d(x, y, pars, nderiv, osamp);
        case 5:
            return sersic2d(x, y, pars, nderiv, osamp);
        default:
            throw py::value_error("psf_type must be between 1 and 5");
    }
}

using DoubleArray = py::array_t<double, py::array::c_style | py::array::forcecast>;
using BoolArray = py::array_t<bool, py::array::c_style | py::array::forcecast>;
using IndexArray = py::array_t<py::ssize_t, py::array::c_style | py::array::forcecast>;

struct CentroidSample {
    py::ssize_t pixel;
    double dx;
    double dy;
};

py::object centroid_positions(
    const DoubleArray& parameters,
    const IndexArray& stars,
    const BoolArray& free_parameters,
    const std::vector<std::vector<CentroidSample>>& samples,
    const std::vector<double>& residual) {
    DoubleArray positions({stars.size(), py::ssize_t{2}});
    auto out = positions.mutable_unchecked<2>();
    for (py::ssize_t i = 0; i < stars.size(); ++i) {
        const auto column = 3 * *stars.data(i);
        out(i, 0) = *parameters.data(column + 1);
        out(i, 1) = *parameters.data(column + 2);
        const bool fit_x = *free_parameters.data(column + 1);
        const bool fit_y = *free_parameters.data(column + 2);
        if (!fit_x && !fit_y) {
            continue;
        }

        double xx = 0.0, xy = 0.0, yy = 0.0, rx = 0.0, ry = 0.0;
        for (const auto& sample : samples[i]) {
            const double value = residual[sample.pixel];
            xx += sample.dx * sample.dx;
            xy += sample.dx * sample.dy;
            yy += sample.dy * sample.dy;
            rx += sample.dx * value;
            ry += sample.dy * value;
        }

        double dx = 0.0, dy = 0.0;
        if (fit_x && fit_y) {
            // Cholesky elimination for the two-position normal equations.
            const double factor = xy / xx;
            const double pivot = yy - factor * xy;
            if (!(pivot > 64 * std::numeric_limits<double>::epsilon() * yy)) {
                return py::none();
            }
            dy = (ry - factor * rx) / pivot;
            dx = (rx - xy * dy) / xx;
        } else if (fit_x) {
            dx = rx / xx;
        } else {
            dy = ry / yy;
        }
        // Preserve the existing solver's behavior on singular or invalid inputs.
        if (!std::isfinite(dx) || !std::isfinite(dy)) {
            return py::none();
        }
        out(i, 0) += dx;
        out(i, 1) += dy;
    }
    return positions;
}

py::object group_model_jacobian(
    const DoubleArray& x,
    const DoubleArray& y,
    const py::sequence& star_pixels,
    const IndexArray& stars,
    const DoubleArray& parameters,
    int psf_type,
    const DoubleArray& shape,
    double radius,
    int osamp,
    bool return_model,
    bool return_jacobian,
    bool amplitude_design,
    const py::object& centroid_residual,
    const py::object& centroid_free) {
    const auto nstars = static_cast<py::ssize_t>(star_pixels.size());
    const auto npars = 3 * nstars + 1;
    const auto npix = x.size();
    if (x.ndim() != 1 || y.ndim() != 1 || y.size() != npix ||
        stars.ndim() != 1 || parameters.ndim() != 1 ||
        parameters.size() != npars || shape.ndim() != 1 ||
        psf_type < 1 || psf_type > 5 || (osamp != 1 && osamp != 4)) {
        throw py::value_error("Invalid native group model arguments");
    }
    const bool centroid = !centroid_residual.is_none();
    std::vector<double> residual;
    std::vector<std::vector<CentroidSample>> samples;
    BoolArray free_parameters;
    if (centroid) {
        const auto input = py::cast<DoubleArray>(centroid_residual);
        free_parameters = centroid_free.cast<decltype(free_parameters)>();
        if (input.ndim() != 1 || input.size() != npix ||
            free_parameters.ndim() != 1 || free_parameters.size() != npars ||
            return_model || return_jacobian || amplitude_design) {
            throw py::value_error("Invalid centroid fitting arguments");
        }
        residual.assign(input.data(), input.data() + input.size());
        samples.resize(stars.size());
    }

    const auto xv = x.unchecked<1>();
    const auto yv = y.unchecked<1>();
    const auto pars = parameters.unchecked<1>();
    const auto active = stars.unchecked<1>();
    DoubleArray model(return_model ? npix : 0);
    DoubleArray jacobian({return_jacobian ? npix : 0, npars});
    py::array_t<bool> used(npix);
    std::fill_n(model.mutable_data(), model.size(), 0.0);
    std::fill_n(jacobian.mutable_data(), jacobian.size(), 0.0);
    std::fill_n(used.mutable_data(), npix, false);
    auto mv = model.mutable_unchecked<1>();
    auto jv = jacobian.mutable_unchecked<2>();
    auto uv = used.mutable_unchecked<1>();
    DoubleArray star_parameters(3 + shape.size());
    std::copy_n(shape.data(), shape.size(), star_parameters.mutable_data() + 3);
    std::vector<double> design_values;
    std::vector<py::ssize_t> design_rows;
    IndexArray design_offsets(amplitude_design ? stars.size() + 1 : 0);
    const int nderiv = (return_jacobian || centroid) ? 3 : 0;
    const double norm = 1.0 / (osamp * osamp);
    for (py::ssize_t index = 0; index < stars.size(); ++index) {
        const auto star = active(index);
        if (star < 0 || star >= nstars) {
            throw py::value_error("Group star index is out of range");
        }
        const auto column = star * 3;
        std::copy_n(parameters.data() + column, 3, star_parameters.mutable_data());
        if (amplitude_design) {
            *design_offsets.mutable_data(index) = design_values.size();
            *star_parameters.mutable_data() = 1.0;
        }
        const auto pixels = py::cast<IndexArray>(star_pixels[star]);
        const auto pv = pixels.unchecked<1>();
        if (centroid) {
            samples[index].reserve(pixels.size());
        }
        const auto accumulate_star = [&](const auto& profile, auto evaluate) {
            for (py::ssize_t i = 0; i < pixels.size(); ++i) {
                const auto pixel = pv(i);
                if (pixel < 0 || pixel >= npix) {
                    throw py::value_error("Group pixel index is out of range");
                }
                const double px = xv(pixel);
                const double py = yv(pixel);
                std::array<double, 4> values{};
                for (int iy = 0; iy < osamp; ++iy) {
                    const double dy = (iy + 0.5) / osamp - 0.5;
                    for (int ix = 0; ix < osamp; ++ix) {
                        const double dx = (ix + 0.5) / osamp - 0.5;
                        evaluate(px + dx, py + dy, profile, nderiv, values.data());
                    }
                }
                const double dx = px - pars(column + 1);
                const double dy = py - pars(column + 2);
                // PSFBase masks the model at its footprint, but leaves derivatives intact.
                if ((return_model || amplitude_design || centroid) &&
                    !(std::sqrt(dx * dx + dy * dy) > radius)) {
                    const double value = values[0] * norm;
                    if (amplitude_design) {
                        if (value != 0.0) {
                            design_values.push_back(value);
                            design_rows.push_back(pixel);
                        }
                    } else if (centroid) {
                        residual[pixel] -= value;
                    } else {
                        mv(pixel) += value;
                    }
                }
                if (centroid) {
                    samples[index].push_back({pixel, values[2] * norm, values[3] * norm});
                } else {
                    for (int derivative = 0; derivative < nderiv; ++derivative) {
                        jv(pixel, column + derivative) = values[derivative + 1] * norm;
                    }
                }
                uv(pixel) = true;
            }
        };
        switch (psf_type) {
            case 1:
                accumulate_star(parse_gaussian_parameters(star_parameters),
                                evaluate_gaussian_sample);
                break;
            case 2:
                accumulate_star(parse_moffat_parameters(star_parameters),
                                evaluate_moffat_sample);
                break;
            case 3:
                accumulate_star(parse_penny_parameters(star_parameters),
                                evaluate_penny_sample);
                break;
            case 4:
                accumulate_star(parse_gausspow_parameters(star_parameters),
                                evaluate_gausspow_sample);
                break;
            case 5:
                accumulate_star(parse_sersic_parameters(star_parameters),
                                evaluate_sersic_sample);
                break;
        }
    }
    if (centroid) {
        return centroid_positions(parameters, stars, free_parameters, samples, residual);
    }
    if (amplitude_design) {
        *design_offsets.mutable_data(stars.size()) = design_values.size();
        return py::make_tuple(DoubleArray(design_values.size(), design_values.data()),
                              IndexArray(design_rows.size(), design_rows.data()),
                              std::move(design_offsets), std::move(used));
    }
    return py::make_tuple(std::move(model), std::move(jacobian), std::move(used));
}

using StarVector = std::array<double, 3>;
using StarMatrix = std::array<StarVector, 3>;

template <std::size_t N>
bool solve_star_step(std::array<std::array<double, N>, N> normal,
                     std::array<double, N> rhs, int count, std::array<double, N>& step) {
    // Cholesky factorization of the small weighted normal matrix. Fall back
    // to the Python SVD solve when the local Jacobian is poorly conditioned.
    //
    // The parameters have very different scales (an amplitude and pixel
    // offsets whose derivatives grow with the amplitude), so the diagonal
    // can span more than 1e10 for bright stars. Scale the system to unit
    // diagonal first (Jacobi scaling): the conditioning test below then
    // measures real degeneracy (correlated parameters), not units. Without
    // it, the native forced fit took no centroid step at all for stars with
    // amplitudes above about 1e5.
    std::array<double, N> unit_scale{};
    for (int i = 0; i < count; ++i) {
        if (!(normal[i][i] > 0) || !std::isfinite(normal[i][i])) {
            return false;
        }
        unit_scale[i] = 1.0 / std::sqrt(normal[i][i]);
    }
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j <= i; ++j) {
            normal[i][j] *= unit_scale[i] * unit_scale[j];
        }
        rhs[i] *= unit_scale[i];
    }
    const double scale = 1.0;
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j <= i; ++j) {
            for (int k = 0; k < j; ++k) {
                normal[i][j] -= normal[i][k] * normal[j][k];
            }
            if (i == j) {
                if (!(normal[i][i] > 1e-10 * scale)) {
                    return false;
                }
                normal[i][i] = std::sqrt(normal[i][i]);
            } else {
                normal[i][j] /= normal[j][j];
            }
        }
        for (int j = 0; j < i; ++j) {
            rhs[i] -= normal[i][j] * rhs[j];
        }
        rhs[i] /= normal[i][i];
    }
    for (int i = count - 1; i >= 0; --i) {
        for (int j = i + 1; j < count; ++j) {
            rhs[i] -= normal[j][i] * step[j];
        }
        step[i] = rhs[i] / normal[i][i];
        if (!std::isfinite(step[i])) {
            return false;
        }
    }
    // Undo the scaling: the solution of the original system.
    for (int i = 0; i < count; ++i) {
        step[i] *= unit_scale[i];
    }
    return true;
}

using LocalVector = std::array<double, 4>;

py::tuple profile_psf_stars(
    const DoubleArray& x, const DoubleArray& y, const DoubleArray& flux,
    const DoubleArray& error, const IndexArray& offsets, const DoubleArray& seeds,
    int psf_type, const DoubleArray& shape, double radius, int osamp, double clip, bool derivatives) {
    const auto count = x.size(), stars = seeds.ndim() == 2 ? seeds.shape(0) : 0;
    if (x.ndim() != 1 || y.ndim() != 1 || flux.ndim() != 1 || error.ndim() != 1 ||
        y.size() != count || flux.size() != count || error.size() != count ||
        seeds.ndim() != 2 || seeds.shape(1) != 3 || offsets.ndim() != 1 ||
        offsets.size() != stars + 1 || *offsets.data(0) != 0 ||
        *offsets.data(stars) != count || shape.ndim() != 1 ||
        psf_type < 1 || psf_type > 5 || (osamp != 1 && osamp != 4) ||
        !std::isfinite(clip) || clip <= 0) {
        throw py::value_error("Invalid PSF star profiling arguments");
    }
    const auto nshape = shape.size();
    constexpr std::array<int, 5> shape_sizes{3, 4, 5, 5, 4};
    if (nshape != shape_sizes[psf_type - 1]) {
        throw py::value_error("Incorrect number of PSF shape parameters");
    }
    DoubleArray jacobian({derivatives ? count : py::ssize_t{0}, nshape});
    auto jac_out = jacobian.mutable_unchecked<2>();
    DoubleArray residual(count);
    DoubleArray fitted({stars, py::ssize_t{4}});
    auto* out = residual.mutable_data();
    auto diagnostics = fitted.mutable_unchecked<2>();
    const auto initial = seeds.unchecked<2>();
    DoubleArray parameters(3 + shape.size());
    std::copy_n(shape.data(), shape.size(), parameters.mutable_data() + 3);
    const double norm = 1.0 / (osamp * osamp);
    for (py::ssize_t i = 0; i < stars; ++i) {
        const auto begin = *offsets.data(i), end = *offsets.data(i + 1);
        if (begin < 0 || end < begin || end > count) {
            throw py::value_error("Invalid PSF star pixel offsets");
        }
        LocalVector current{std::max(initial(i, 0), 1.0), initial(i, 1), initial(i, 2), 0.0};
        const auto profile = [&](auto parse, auto evaluate) {
            const auto evaluate_pixels = [&](const LocalVector& star, int nderiv,
                                             auto accumulate) {
                std::copy_n(star.begin(), 3, parameters.mutable_data());
                const auto p = parse(parameters);
                for (auto j = begin; j < end; ++j) {
                    const double px = *x.data(j), py = *y.data(j);
                    std::array<double, 9> values{};
                    for (int iy = 0; iy < osamp; ++iy) {
                        for (int ix = 0; ix < osamp; ++ix) {
                            evaluate(px + (ix + 0.5) / osamp - 0.5,
                                     py + (iy + 0.5) / osamp - 0.5,
                                     p, nderiv, values.data());
                        }
                    }
                    if (std::hypot(px - star[1], py - star[2]) > radius) {
                        values.fill(0.0);
                    }
                    const double err = *error.data(j);
                    const double z = (*flux.data(j) - values[0] * norm - star[3]) / err;
                    accumulate(j, z, LocalVector{values[1] * norm / err, values[2] * norm / err,
                                                 values[3] * norm / err, 1.0 / err}, values, norm / err);
                }
            };
            const auto loss = [clip](double z) {
                const double distance = std::abs(z);
                return distance <= clip ? 0.5 * z * z : clip * (distance - 0.5 * clip);
            };
            for (int iter = 0; iter < 12 && end - begin > 4; ++iter) {
                std::array<LocalVector, 4> normal{};
                LocalVector rhs{}, step{};
                double cost = 0.0;
                evaluate_pixels(current, 3, [&](auto, double z, const LocalVector& jac, const auto&, double) {
                    cost += loss(z);
                    const double weight = std::abs(z) <= clip ? 1.0 : clip / std::abs(z);
                    for (int a = 0; a < 4; ++a) {
                        const double weighted = jac[a] * weight;
                        rhs[a] += weighted * z;
                        for (int b = 0; b <= a; ++b) {
                            normal[a][b] += weighted * jac[b];
                        }
                    }
                });
                if (!solve_star_step(normal, rhs, 4, step)) {
                    break;
                }
                bool improved = false;
                double relative_change = 0.0;
                for (double fraction : {1.0, 0.5, 0.25, 0.125}) {
                    LocalVector trial = current;
                    for (int k = 0; k < 4; ++k) {
                        trial[k] += fraction * step[k];
                    }
                    trial[0] = std::max(trial[0], 1e-8);
                    for (int k = 1; k < 3; ++k) {
                        trial[k] = std::clamp(trial[k], initial(i, k) - 2, initial(i, k) + 2);
                    }
                    double trial_cost = 0.0;
                    evaluate_pixels(trial, 0, [&](auto, double z, const auto&, const auto&, double) { trial_cost += loss(z); });
                    if (trial_cost < cost) {
                        for (int k = 0; k < 4; ++k) {
                            const double scale = (k == 1 || k == 2) ? 1.0 : std::max(std::abs(current[k]), 1.0);
                            relative_change = std::max(relative_change, std::abs(trial[k] - current[k]) / scale);
                        }
                        current = trial;
                        improved = true;
                        break;
                    }
                }
                if (!improved || relative_change < 1e-6) {
                    break;
                }
            }
            if (!derivatives || end - begin <= 4) {
                evaluate_pixels(current, 0, [&](auto j, double z, const auto&, const auto&, double) {
                    out[j] = z;
                    if (derivatives) {
                        for (py::ssize_t col = 0; col < nshape; ++col) {
                            jac_out(j, col) = 0.0;
                        }
                    }
                });
                return;
            }

            // Eliminate the fitted amplitude, centroid and sky in the local
            // Huber-weighted linearization. Columns are returned unweighted
            // so the outer least-squares solver can apply its own Huber loss.
            std::array<int, 4> active{};
            int nactive = 0;
            if (current[0] > 1e-8) {
                active[nactive++] = 0;
            }
            for (int k = 1; k < 3; ++k) {
                if (std::abs(current[k] - initial(i, k)) < 2.0 - 1e-8) {
                    active[nactive++] = k;
                }
            }
            active[nactive++] = 3;
            std::array<LocalVector, 4> normal{};
            std::array<LocalVector, 5> cross{};
            std::vector<LocalVector> local_rows(end - begin);
            evaluate_pixels(current, 3 + static_cast<int>(nshape),
                            [&](auto j, double z, const LocalVector& local, const auto& values, double scale) {
                out[j] = z;
                local_rows[j - begin] = local;
                const double weight = std::abs(z) <= clip ? 1.0 : clip / std::abs(z);
                for (int a = 0; a < nactive; ++a) {
                    const double weighted = local[active[a]] * weight;
                    for (int b = 0; b <= a; ++b) {
                        normal[a][b] += weighted * local[active[b]];
                    }
                    for (py::ssize_t col = 0; col < nshape; ++col) {
                        cross[col][a] += weighted * values[4 + col] * scale;
                    }
                }
                for (py::ssize_t col = 0; col < nshape; ++col) {
                    jac_out(j, col) = -values[4 + col] * scale;
                }
            });
            for (py::ssize_t col = 0; col < nshape; ++col) {
                LocalVector coefficients{};
                if (solve_star_step(normal, cross[col], nactive, coefficients)) {
                    for (auto j = begin; j < end; ++j) {
                        for (int a = 0; a < nactive; ++a) {
                            jac_out(j, col) += local_rows[j - begin][active[a]] * coefficients[a];
                        }
                    }
                }
            }
        };
        switch (psf_type) {
            case 1: profile(parse_gaussian_parameters, evaluate_gaussian_sample); break;
            case 2: profile(parse_moffat_parameters, evaluate_moffat_sample); break;
            case 3: profile(parse_penny_parameters, evaluate_penny_sample); break;
            case 4: profile(parse_gausspow_parameters, evaluate_gausspow_sample); break;
            case 5: profile(parse_sersic_parameters, evaluate_sersic_sample); break;
        }
        for (int k = 0; k < 4; ++k) {
            diagnostics(i, k) = current[k];
        }
    }
    if (derivatives) {
        return py::make_tuple(std::move(residual), std::move(fitted), std::move(jacobian));
    }
    return py::make_tuple(std::move(residual), std::move(fitted));
}

double bilinear_sample(const double* data, py::ssize_t ny, py::ssize_t nx,
                       py::ssize_t nterms, py::ssize_t term, double x, double y);

struct BilinearPsf {
    const double* data;
    py::ssize_t ny, nx, terms, image_ny, image_nx;
    double radius;
    bool correction;
    const double* fine = nullptr;
    py::ssize_t fine_ny = 0, fine_nx = 0;
    double core_full = 0., core_outer = 0.;

    std::array<double, 4> coefficients(const double* star) const {
        std::array<double, 4> coeff{1., 0., 0., 0.};
        if (terms == 4) {
            const double rx = 2. * (star[1] - image_nx / 2) / image_nx;
            const double ry = 2. * (star[2] - image_ny / 2) / image_ny;
            coeff = {1., rx, ry, rx * ry};
        }
        return coeff;
    }

    double sample(double sx, double sy, const std::array<double, 4>& coeff) const {
        // Match the linear spline's boundary behavior.
        const double ux = std::clamp(sx + nx / 2, 0., nx - 1.);
        const double uy = std::clamp(sy + ny / 2, 0., ny - 1.);
        double sum = 0.;
        for (py::ssize_t term = 0; term < terms; ++term) {
            sum += coeff[term] * bilinear_sample(data, ny, nx, terms, term, ux, uy);
        }
        if (fine && sx*sx + sy*sy < core_outer*core_outer) {
            const double distance = std::hypot(sx, sy);
            const double t = std::clamp((distance - core_full) / (core_outer - core_full), 0., 1.);
            const double taper = 1. - t*t*(3. - 2.*t);
            const double fx = std::clamp(2.*sx + fine_nx/2, 0., fine_nx - 1.);
            const double fy = std::clamp(2.*sy + fine_ny/2, 0., fine_ny - 1.);
            sum += taper * bilinear_sample(fine, fine_ny, fine_nx, 1, 0, fx, fy);
        }
        return sum;
    }

    void add(double x, double y, const double* star, int derivatives, double* result) const {
        const double dx = x - star[1], dy = y - star[2];
        if (dx * dx + dy * dy > radius * radius) {
            return;
        }
        const auto coeff = coefficients(star);
        const double value = sample(dx, dy, coeff);
        result[0] += star[0] * value;
        if (correction) {
            result[0] = std::max(0., result[0]);
        }
        if (derivatives > 0) {
            constexpr double step = .01;
            result[1] += value;
            result[2] += star[0] * (sample(dx - step, dy, coeff) - value) / step;
            result[3] += star[0] * (sample(dx, dy - step, coeff) - value) / step;
        }
    }
};

BilinearPsf bilinear_psf(const DoubleArray& data, py::ssize_t image_ny,
                         py::ssize_t image_nx, double radius, bool correction,
                         const DoubleArray& fine, double core_full, double core_outer) {
    if (!data.size() && correction && !fine.size()) {
        return {};
    }
    const auto dims = data.ndim();
    if ((dims != 2 && dims != 3) || data.shape(0) < 3 || data.shape(1) < 3 ||
        data.shape(0) % 2 == 0 || data.shape(1) % 2 == 0 ||
        (dims == 3 && (data.shape(2) != 4 || image_ny <= 0 || image_nx <= 0)) ||
        !std::isfinite(radius) || radius < 0) {
        throw py::value_error("Invalid bilinear PSF table");
    }
    BilinearPsf table{data.data(), data.shape(0), data.shape(1), dims == 2 ? 1 : data.shape(2),
                      image_ny, image_nx, radius, correction};
    if (fine.size()) {
        if (!correction || dims != 2 || fine.ndim() != 2 || fine.shape(0) < 3 ||
            fine.shape(1) < 3 || fine.shape(0) % 2 == 0 || fine.shape(1) % 2 == 0 ||
            !(0 < core_full && core_full < core_outer && core_outer <= radius) ||
            core_outer > .5 * (std::min(fine.shape(0), fine.shape(1)) / 2)) {
            throw py::value_error("Invalid fine-core lookup table");
        }
        table.fine = fine.data();
        table.fine_ny = fine.shape(0);
        table.fine_nx = fine.shape(1);
        table.core_full = core_full;
        table.core_outer = core_outer;
    }
    return table;
}

// A fully empirical PSF gets its entire profile from the bilinear table.
int parse_empirical_base(const DoubleArray&) { return 0; }
void evaluate_empirical_base(double, double, int, int, double*) {}

template <class Visit>
void visit_analytic_psf(int psf_type, Visit visit) {
    switch (psf_type) {
        case 1: visit(parse_gaussian_parameters, evaluate_gaussian_sample); break;
        case 2: visit(parse_moffat_parameters, evaluate_moffat_sample); break;
        case 3: visit(parse_penny_parameters, evaluate_penny_sample); break;
        case 4: visit(parse_gausspow_parameters, evaluate_gausspow_sample); break;
        case 5: visit(parse_sersic_parameters, evaluate_sersic_sample); break;
    }
}

template <class Visit>
void visit_psf(int psf_type, Visit visit) {
    if (psf_type == 6) {
        visit(parse_empirical_base, evaluate_empirical_base);
    } else {
        visit_analytic_psf(psf_type, visit);
    }
}

DoubleArray lookup_flux_scale(
    const DoubleArray& x, const DoubleArray& y, double analytic_flux, int psf_type,
    const DoubleArray& shape, double radius, int osamp, const DoubleArray& lookup_data,
    py::ssize_t lookup_image_ny, py::ssize_t lookup_image_nx, double lookup_radius,
    const DoubleArray& lookup_fine, double core_full, double core_outer) {
    if (x.ndim() != 1 || y.ndim() != 1 || x.size() != y.size() ||
        psf_type < 1 || psf_type > 5 || (osamp != 1 && osamp != 4) ||
        !std::isfinite(radius) || radius < 0 || !lookup_data.size()) {
        throw py::value_error("Invalid lookup flux scale arguments");
    }

    const auto lookup = bilinear_psf(lookup_data, lookup_image_ny, lookup_image_nx,
                                     lookup_radius, true, lookup_fine, core_full, core_outer);
    const double support = std::min(radius, lookup.radius);
    const auto extent = static_cast<py::ssize_t>(std::ceil(support));
    DoubleArray unit(3 + shape.size()), output(x.size());
    unit.mutable_data()[0] = 1.0;
    unit.mutable_data()[1] = unit.mutable_data()[2] = 0.0;
    std::copy_n(shape.data(), shape.size(), unit.mutable_data() + 3);
    visit_analytic_psf(psf_type, [&](auto parse, auto evaluate) {
        auto profile = parse(unit);
        for (py::ssize_t star = 0; star < x.size(); ++star) {
            double scale = analytic_flux;
            const double xc = x.data()[star], yc = y.data()[star];
            if (std::isfinite(xc) && std::isfinite(yc)) {
                profile.x0 = xc;
                profile.y0 = yc;
                const double star_pars[] = {1., xc, yc};
                const auto coeff = lookup.coefficients(star_pars);
                const double xbase = std::floor(xc), ybase = std::floor(yc);
                double correction = 0.0;
                for (py::ssize_t iy = -extent; iy <= extent + 1; ++iy) {
                    for (py::ssize_t ix = -extent; ix <= extent + 1; ++ix) {
                        const double px = xbase + ix, py = ybase + iy;
                        const double dx = px - xc, dy = py - yc;
                        if (dx * dx + dy * dy > support * support) {
                            continue;
                        }
                        double value = lookup.sample(dx, dy, coeff);
                        // A positive correction cannot trigger clipping.
                        if (value < 0.0) {
                            double base = 0.0;
                            for (int sy = 0; sy < osamp; ++sy) {
                                for (int sx = 0; sx < osamp; ++sx) {
                                    evaluate(px + (sx + 0.5) / osamp - 0.5,
                                             py + (sy + 0.5) / osamp - 0.5, profile, 0, &base);
                                }
                            }
                            value = std::max(value, -base / (osamp * osamp));
                        }
                        correction += value;
                    }
                }
                scale += correction;
            }
            output.mutable_data()[star] = scale;
        }
    });
    return output;
}

// The analytic shape is fixed throughout a sequential fit. Tabulate its
// pixel-integrated unit profile once, in coordinates relative to the star.
struct IntegratedProfile {
    static constexpr int samples_per_pixel = 32;
    int origin = 0;
    int side = 0;
    bool exact_core = false;
    std::vector<double> grid;

    IntegratedProfile(int type, const DoubleArray& shape, double radius)
        : exact_core(type == 3 && shape.data()[4] < .65) {
        origin = static_cast<int>(std::ceil(radius * samples_per_pixel)) + 3;
        side = 2 * origin + 1;
        grid.resize(side * side);
        DoubleArray unit(3 + shape.size());
        std::fill_n(unit.mutable_data(), 3, 0.0);
        unit.mutable_data()[0] = 1.0;
        std::copy_n(shape.data(), shape.size(), unit.mutable_data() + 3);
        visit_psf(type, [&](auto parse, auto evaluate) {
            const auto profile = parse(unit);
            for (int row = 0; row < side; ++row) {
                for (int col = 0; col < side; ++col) {
                    const double x = double(col - origin) / samples_per_pixel;
                    const double y = double(row - origin) / samples_per_pixel;
                    double value = 0.0;
                    for (int iy = 0; iy < 4; ++iy) {
                        for (int ix = 0; ix < 4; ++ix) {
                            evaluate(x + (ix - 1.5) * .25, y + (iy - 1.5) * .25,
                                     profile, 0, &value);
                        }
                    }
                    grid[row * side + col] = value / 16;
                }
            }
        });
    }

    struct Cubic {
        double a, b, c, d;

        Cubic(double before, double left, double right, double after)
            : a(1.5 * (left - right) + .5 * (after - before)),
              b(2 * right - 2.5 * left + before - .5 * after),
              c(.5 * (right - before)), d(left) {}

        double value(double t) const { return ((a * t + b) * t + c) * t + d; }
        double slope(double t) const { return (3 * a * t + 2 * b) * t + c; }
    };

    void add(double x, double y, const StarVector& star, int derivatives, double* output) const {
        const double u = (x - star[1]) * samples_per_pixel + origin;
        const double v = (y - star[2]) * samples_per_pixel + origin;
        const int col = static_cast<int>(u), row = static_cast<int>(v);
        const double tx = u - col, ty = v - row;
        double values[4], slopes[4];
        const double* cell = grid.data() + (row - 1) * side + col - 1;
        for (int i = 0; i < 4; ++i, cell += side) {
            const Cubic across(cell[0], cell[1], cell[2], cell[3]);
            values[i] = across.value(tx);
            if (derivatives >= 2) {
                slopes[i] = across.slope(tx);
            }
        }
        const Cubic down(values[0], values[1], values[2], values[3]);
        const double value = down.value(ty);
        output[0] += star[0] * value;
        if (derivatives >= 1) {
            output[1] += value;
        }
        if (derivatives >= 2) {
            const Cubic dx(slopes[0], slopes[1], slopes[2], slopes[3]);
            output[2] -= star[0] * samples_per_pixel * dx.value(ty);
        }
        if (derivatives >= 3) {
            output[3] -= star[0] * samples_per_pixel * down.slope(ty);
        }
    }
};

template <class Visit>
void visit_sequential_profile(int type, const IntegratedProfile* integrated, Visit visit) {
    if (!integrated) {
        visit_psf(type, visit);
        return;
    }

    if (integrated->exact_core) {
        // A narrow Penny wing can be sharper than the grid near one of the
        // sixteen quadrature nodes. Integrate those few core pixels directly.
        visit(parse_penny_parameters, [integrated](double x, double y, const PennyParameters& p,
                                                    int derivatives, double* output) {
            if (std::abs(x - p.x0) <= .75 && std::abs(y - p.y0) <= .75) {
                std::array<double, 4> exact{};
                for (int iy = 0; iy < 4; ++iy) {
                    for (int ix = 0; ix < 4; ++ix) {
                        evaluate_penny_sample(x + (ix - 1.5) * .25, y + (iy - 1.5) * .25,
                                              p, derivatives, exact.data());
                    }
                }
                for (int k = 0; k <= derivatives; ++k) {
                    output[k] += exact[k] / 16;
                }
            } else {
                integrated->add(x, y, {p.amplitude, p.x0, p.y0}, derivatives, output);
            }
        });
        return;
    }

    const auto parse = [](const DoubleArray& pars) {
        return StarVector{pars.data()[0], pars.data()[1], pars.data()[2]};
    };
    visit(parse, [integrated](double x, double y, const StarVector& star, int derivatives, double* output) {
        integrated->add(x, y, star, derivatives, output);
    });
}

py::object sequential_sweep_impl(
    const DoubleArray& x, const DoubleArray& y,
    const std::vector<IndexArray>& footprints, const std::vector<IndexArray>& fit_pixels,
    const IndexArray& order, const DoubleArray& parameters,
    const DoubleArray& residual, const DoubleArray& weights,
    const BoolArray& free, const DoubleArray& lower, const DoubleArray& upper,
    int psf_type, const DoubleArray& shape, double radius, int osamp,
    bool recover_local, int centroid_steps, double centroid_tolerance,
    const double* sky_offsets = nullptr, py::ssize_t width = 0,
    double* model = nullptr, const BilinearPsf* lookup = nullptr,
    const IntegratedProfile* integrated = nullptr) {
    const auto nstars = static_cast<py::ssize_t>(footprints.size());
    const auto npars = 3 * nstars + 1;
    const auto npix = residual.size();
    const auto vector_size = [](const auto& array, py::ssize_t size) {
        return array.ndim() == 1 && array.size() == size;
    };
    if ((!width && (!vector_size(x, npix) || !vector_size(y, npix))) ||
        !vector_size(residual, npix) || !vector_size(weights, npix) ||
        !vector_size(parameters, npars) || !vector_size(free, npars) ||
        !vector_size(lower, npars) || !vector_size(upper, npars) ||
        !vector_size(order, nstars) || fit_pixels.size() != footprints.size() ||
        shape.ndim() != 1 || psf_type < 1 || psf_type > (lookup ? 6 : 5) ||
        (osamp != 1 && osamp != 4)) {
        throw py::value_error("Invalid sequential fitting arguments");
    }

    // The standalone sweep can fail back to Python and needs untouched inputs.
    // The full solver owns its arrays and recovers a bad local solve in place.
    DoubleArray next_parameters = recover_local ? parameters : DoubleArray(npars, parameters.data());
    DoubleArray next_residual = recover_local ? residual : DoubleArray(npix, residual.data());
    auto* pars = next_parameters.mutable_data();
    auto* resid = next_residual.mutable_data();
    const double norm = 1.0 / (osamp * osamp);
    DoubleArray star_parameters(3 + shape.size());
    std::copy_n(shape.data(), shape.size(), star_parameters.mutable_data() + 3);
    double largest_change = 0.0;
    for (py::ssize_t i = 0; i < nstars; ++i) {
        const auto star = *order.data(i);
        if (star < 0 || star >= nstars) {
            throw py::value_error("Sequential star index is out of range");
        }
        const auto column = 3 * star;
        const double sky_offset = sky_offsets ? sky_offsets[star] : 0.0;
        std::array<int, 3> active{};
        int count = 0;
        for (int j = 0; j < 3; ++j) {
            if (*free.data(column + j)) {
                active[count++] = j;
            }
        }
        if (count == 0) {
            continue;
        }
        const auto& pixels = fit_pixels[star];
        const auto& footprint = footprints[star];
        if (pixels.ndim() != 1 || footprint.ndim() != 1) {
            throw py::value_error("Sequential pixel indices must be one-dimensional");
        }
        if (pixels.size() == 0) {
            continue;
        }

        const StarVector old{pars[column], pars[column + 1], pars[column + 2]};
        const auto update = [&](auto parse, auto evaluate) {
            const auto profile = [&](const StarVector& trial) {
                std::copy(trial.begin(), trial.end(), star_parameters.mutable_data());
                return parse(star_parameters);
            };
            const auto sample = [&](py::ssize_t pixel, const auto& p,
                                    const StarVector& trial, int derivatives) {
                if (pixel < 0 || pixel >= npix) {
                    throw py::value_error("Sequential pixel index is out of range");
                }
                const double px = width ? pixel % width : x.data()[pixel];
                const double py = width ? pixel / width : y.data()[pixel];
                const double dx = px - trial[1], dy = py - trial[2];
                if (dx * dx + dy * dy > radius * radius) {
                    return std::array<double, 4>{};
                }
                std::array<double, 4> values{};
                for (int iy = 0; iy < osamp; ++iy) {
                    const double dy = (iy + 0.5) / osamp - 0.5;
                    for (int ix = 0; ix < osamp; ++ix) {
                        const double dx = (ix + 0.5) / osamp - 0.5;
                        evaluate(px + dx, py + dy, p, derivatives, values.data());
                    }
                }
                for (auto& value : values) {
                    value *= norm;
                }
                if (lookup) {
                    lookup->add(px, py, trial.data(), derivatives, values.data());
                }
                return values;
            };
            const auto previous = profile(old);
            const bool fit_amplitude = free.data()[column];
            const double lower_amp = lower.data()[column];
            const double upper_amp = upper.data()[column];
            std::vector<double> target(pixels.size()), unit(pixels.size());
            std::vector<StarVector> derivatives(pixels.size());
            double old_cost = 0.0;
            const auto fit_at = [&](StarVector trial, bool differentiate, bool initialize = false) {
                trial[0] = 1.0;
                const auto proposed = profile(trial);
                double numerator = 0.0, denominator = 0.0;
                for (py::ssize_t j = 0; j < pixels.size(); ++j) {
                    const auto pixel = pixels.data()[j];
                    const auto values = sample(pixel, proposed, trial, differentiate ? 3 : 0);
                    unit[j] = values[0];
                    if (differentiate) {
                        derivatives[j] = {0.0, values[2], values[3]};
                    }
                    const double weighted = weights.data()[pixel] * unit[j];
                    if (initialize) {
                        const double error = resid[pixel] - sky_offset;
                        target[j] = error + old[0] * unit[j];
                        old_cost += weights.data()[pixel] * error * error;
                    }
                    numerator += weighted * target[j];
                    denominator += weighted * unit[j];
                }
                const double unconstrained = denominator > 0.0 ? numerator / denominator : old[0];
                trial[0] = fit_amplitude ? std::clamp(unconstrained, lower_amp, upper_amp) : old[0];
                StarVector amplitude_derivative{};
                double cost = 0.0;
                for (py::ssize_t j = 0; j < pixels.size(); ++j) {
                    const double weight = weights.data()[pixels.data()[j]];
                    const double error = target[j] - trial[0] * unit[j];
                    cost += weight * error * error;
                    if (differentiate && fit_amplitude && denominator > 0.0 &&
                        unconstrained > lower_amp && unconstrained < upper_amp) {
                        for (int k = 1; k < 3; ++k) {
                            // Differentiate the conditional amplitude A = (P^T W target)/(P^T W P).
                            amplitude_derivative[k] += weight * derivatives[j][k] *
                                (error - trial[0] * unit[j]) / denominator;
                        }
                    }
                }
                return std::make_tuple(cost, trial, amplitude_derivative);
            };

            const int first_position = fit_amplitude ? 1 : 0;
            const int positions = count - first_position;
            StarVector best = old;
            double best_cost = std::numeric_limits<double>::infinity();
            double step_limit = 1.0;
            for (int correction = 0; correction < centroid_steps; ++correction) {
                const auto centered_fit = fit_at(best, positions > 0, correction == 0);
                const double center_cost = std::get<0>(centered_fit);
                const auto& center = std::get<1>(centered_fit);
                const auto& amplitude_derivative = std::get<2>(centered_fit);
                if (correction == 0) {
                    best = center_cost <= old_cost ? center : old;
                    best_cost = std::min(center_cost, old_cost);
                }
                if (positions == 0 || center[0] == 0.0) {
                    break;
                }
                StarMatrix normal{};
                StarVector rhs{}, step{};
                for (py::ssize_t j = 0; j < pixels.size(); ++j) {
                    const double weight = weights.data()[pixels.data()[j]];
                    const double error = target[j] - center[0] * unit[j];
                    StarVector jac{};
                    for (int a = 0; a < positions; ++a) {
                        const int k = active[first_position + a];
                        jac[a] = center[0] * derivatives[j][k] + unit[j] * amplitude_derivative[k];
                        rhs[a] += weight * jac[a] * error;
                        for (int b = 0; b <= a; ++b) {
                            normal[a][b] += weight * jac[a] * jac[b];
                        }
                    }
                }
                bool solved = solve_star_step(normal, rhs, positions, step);
                if (!solved && !recover_local) {
                    return false;
                }
                if (!solved) {
                    double scale = 0.0;
                    for (int j = 0; j < positions; ++j) {
                        scale = std::max(scale, normal[j][j]);
                    }
                    for (int j = 0; j < positions; ++j) {
                        normal[j][j] += 1e-9 * scale;
                    }
                    solved = solve_star_step(normal, rhs, positions, step);
                }
                if (!solved) {
                    break;
                }
                double largest_step = 0.0;
                for (int a = 0; a < positions; ++a) {
                    const int k = active[first_position + a];
                    step[a] = std::clamp(step[a], -step_limit, step_limit);
                    const double bounded = std::clamp(center[k] + step[a],
                                                       lower.data()[column + k],
                                                       upper.data()[column + k]);
                    largest_step = std::max(largest_step, std::abs(bounded - center[k]));
                }
                if (correction > 0 && largest_step <= centroid_tolerance) {
                    break;
                }
                const auto try_step = [&](double fraction) {
                    StarVector trial = center;
                    for (int a = 0; a < positions; ++a) {
                        const int k = active[first_position + a];
                        const double delta = fraction * step[a];
                        trial[k] = std::clamp(center[k] + delta, lower.data()[column + k],
                                              upper.data()[column + k]);
                    }
                    const auto [cost, candidate, ignored] = fit_at(trial, false);
                    if (cost < best_cost) {
                        best_cost = cost;
                        best = candidate;
                    }
                    return cost;
                };
                const double midpoint = try_step(0.5) - center_cost;
                const double endpoint = try_step(1.0) - center_cost;
                const double alpha = (endpoint - 4 * midpoint) / (4 * (endpoint - 2 * midpoint));
                if (alpha > 0 && alpha < 1) {
                    try_step(alpha);
                }
                if (best == center && midpoint >= 0 && endpoint >= 0) {
                    try_step(0.25);
                }
                if (best[1] == center[1] && best[2] == center[2]) {
                    break;
                }
                // Compare the accepted decrease with the local quadratic prediction.
                StarVector delta{};
                for (int a = 0; a < positions; ++a) {
                    const int k = active[first_position + a];
                    delta[a] = best[k] - center[k];
                }
                double predicted = 0.0;
                for (int a = 0; a < positions; ++a) {
                    predicted += 2 * rhs[a] * delta[a] - normal[a][a] * delta[a] * delta[a];
                    for (int b = 0; b < a; ++b) {
                        predicted -= 2 * normal[a][b] * delta[a] * delta[b];
                    }
                }
                if (predicted <= 0.0 || center_cost - best_cost < 0.25 * predicted) {
                    step_limit *= 0.5;
                }
            }
            if (best != old) {
                const auto proposed = profile(best);
                for (py::ssize_t j = 0; j < footprint.size(); ++j) {
                    const auto pixel = *footprint.data(j);
                    const double before = sample(pixel, previous, old, 0)[0];
                    const double delta = before - sample(pixel, proposed, best, 0)[0];
                    resid[pixel] += delta;
                    if (model) {
                        model[pixel] -= delta;
                    }
                }
                for (int j = 0; j < 3; ++j) {
                    double change = std::abs(best[j] - old[j]);
                    if (j == 0) {
                        change /= std::max(old[0], 0.0001);
                    }
                    largest_change = std::max(largest_change, 100 * change);
                    pars[column + j] = best[j];
                }
            }
            return true;
        };
        bool solved = false;
        visit_sequential_profile(psf_type, integrated,
                                 [&](auto parse, auto evaluate) { solved = update(parse, evaluate); });
        if (!solved) {
            return py::none();
        }
    }
    return py::make_tuple(std::move(next_parameters), std::move(next_residual), largest_change);
}

py::object sequential_sweep(
    const DoubleArray& x, const DoubleArray& y,
    const py::sequence& footprints, const py::sequence& fit_pixels,
    const IndexArray& order, const DoubleArray& parameters,
    const DoubleArray& residual, const DoubleArray& weights,
    const BoolArray& free, const DoubleArray& lower, const DoubleArray& upper,
    int psf_type, const DoubleArray& shape, double radius, int osamp) {
    return sequential_sweep_impl(x, y, footprints.cast<std::vector<IndexArray>>(),
                                 fit_pixels.cast<std::vector<IndexArray>>(), order, parameters,
                                 residual, weights, free, lower, upper, psf_type,
                                 shape, radius, osamp, false, 1, 0.0);
}

DoubleArray render_sequential_model(
    py::ssize_t ny, py::ssize_t nx, const std::vector<IndexArray>& footprints,
    const DoubleArray& parameters, int psf_type, const DoubleArray& shape,
    double radius, int osamp, const BilinearPsf* lookup, const IntegratedProfile* integrated) {
    DoubleArray model({ny, nx});
    auto* pixels = model.mutable_data();
    std::fill_n(pixels, model.size(), 0.0);
    DoubleArray star_parameters(3 + shape.size());
    std::copy_n(shape.data(), shape.size(), star_parameters.mutable_data() + 3);
    const double radius_squared = radius * radius;
    const double norm = 1.0 / (osamp * osamp);
    for (std::size_t star = 0; star < footprints.size(); ++star) {
        const auto* pars = parameters.data() + 3 * star;
        std::copy_n(pars, 3, star_parameters.mutable_data());
        const auto render = [&](auto parse, auto evaluate) {
            const auto parsed = parse(star_parameters);
            const auto& footprint = footprints[star];
            for (py::ssize_t i = 0; i < footprint.size(); ++i) {
                const auto pixel = *footprint.data(i);
                if (pixel < 0 || pixel >= model.size()) {
                    throw py::value_error("Sequential model footprint is out of range");
                }
                const double x = pixel % nx, y = pixel / nx;
                const double dx = x - pars[1], dy = y - pars[2];
                if (dx * dx + dy * dy > radius_squared) {
                    continue;
                }
                double value = 0.0;
                for (int iy = 0; iy < osamp; ++iy) {
                    for (int ix = 0; ix < osamp; ++ix) {
                        evaluate(x + (ix + 0.5) / osamp - 0.5,
                                 y + (iy + 0.5) / osamp - 0.5, parsed, 0, &value);
                    }
                }
                value *= norm;
                if (lookup) {
                    lookup->add(x, y, pars, 0, &value);
                }
                pixels[pixel] += value;
            }
        };
        visit_sequential_profile(psf_type, integrated, render);
    }
    return model;
}

struct SequentialLinearization {
    std::array<int, 3> active{};
    int count = 0;
    bool usable = false;
    std::vector<StarVector> jacobian;
    StarMatrix inverse{};
    StarVector output{};

    void build(const IndexArray& pixels, const double* parameters, const bool* free,
               py::ssize_t width, const DoubleArray& weights,
               int psf_type, DoubleArray& star_parameters, int osamp,
               const BilinearPsf* lookup, const IntegratedProfile* integrated) {
        count = 0;
        usable = false;
        output = {};
        const double norm = 1.0 / (osamp * osamp);
        const bool zero_amplitude = parameters[0] == 0.0;
        for (int j = 0; j < 3; ++j) {
            if (free[j]) {
                output[j] = std::numeric_limits<double>::quiet_NaN();
                if (!zero_amplitude || j == 0) {
                    active[count++] = j;
                }
            }
        }
        if (count == 0 || pixels.size() < count) {
            return;
        }

        std::copy_n(parameters, 3, star_parameters.mutable_data());
        if (zero_amplitude) {
            star_parameters.mutable_data()[0] = 1.0;
        }
        jacobian.resize(pixels.size());
        const auto fill = [&](auto parse, auto evaluate) {
            const auto profile = parse(star_parameters);
            for (py::ssize_t i = 0; i < pixels.size(); ++i) {
                const auto pixel = *pixels.data(i);
                if (pixel < 0 || pixel >= weights.size()) {
                    throw py::value_error("Sequential uncertainty pixel is out of range");
                }
                std::array<double, 4> value{};
                for (int iy = 0; iy < osamp; ++iy) {
                    for (int ix = 0; ix < osamp; ++ix) {
                        evaluate(pixel % width + (ix + 0.5) / osamp - 0.5,
                                 pixel / width + (iy + 0.5) / osamp - 0.5,
                                 profile, 3, value.data());
                    }
                }
                for (auto& component : value) {
                    component *= norm;
                }
                if (lookup) {
                    lookup->add(pixel % width, pixel / width, star_parameters.data(), 3, value.data());
                }
                const auto weight = std::sqrt(weights.data()[pixel]);
                for (int j = 0; j < count; ++j) {
                    jacobian[i][j] = weight * value[active[j] + 1];
                }
            }
        };
        visit_sequential_profile(psf_type, integrated, fill);

        // The local weighted Jacobian has at most three columns. Reorthogonalize
        // them before inverting R to estimate the diagonal of (J^T W J)^-1.
        StarMatrix r{};
        double scale = 0.0;
        for (int j = 0; j < count; ++j) {
            double square_sum = 0.0;
            for (const auto& row : jacobian) {
                square_sum += row[j] * row[j];
            }
            scale = std::max(scale, std::sqrt(square_sum));
        }
        bool full_rank = true;
        const double tolerance = std::numeric_limits<double>::epsilon() *
                                 std::max<py::ssize_t>(count, pixels.size()) * scale;
        for (int j = 0; j < count; ++j) {
            for (int pass = 0; pass < 2; ++pass) {
                for (int k = 0; k < j; ++k) {
                    double projection = 0.0;
                    for (const auto& row : jacobian) {
                        projection += row[k] * row[j];
                    }
                    r[k][j] += projection;
                    for (auto& row : jacobian) {
                        row[j] -= projection * row[k];
                    }
                }
            }
            double square_sum = 0.0;
            for (const auto& row : jacobian) {
                square_sum += row[j] * row[j];
            }
            r[j][j] = std::sqrt(square_sum);
            if (!(r[j][j] > tolerance) || !std::isfinite(r[j][j])) {
                full_rank = false;
                break;
            }
            for (auto& row : jacobian) {
                row[j] /= r[j][j];
            }
        }
        if (!full_rank) {
            return;
        }
        usable = true;
        for (int i = count - 1; i >= 0; --i) {
            double variance = 0.0;
            for (int j = i; j < count; ++j) {
                double rhs = i == j ? 1.0 : 0.0;
                for (int k = i + 1; k <= j; ++k) {
                    rhs -= r[i][k] * inverse[k][j];
                }
                inverse[i][j] = rhs / r[i][i];
                variance += inverse[i][j] * inverse[i][j];
            }
            output[active[i]] = std::sqrt(variance);
        }
    }

    bool converged(const IndexArray& pixels, const double* residual, const double* weights,
                   const double* pars, const double* lower, const double* upper,
                   double tolerance, double sky_offset) const {
        if (count == 0 || pixels.size() == 0) {
            return true;
        }
        if (!usable) {
            return false;
        }
        // The bounded least-squares correction measures what the current
        // residual can change in this star's fitted parameters.
        StarVector projected{};
        for (py::ssize_t i = 0; i < pixels.size(); ++i) {
            const auto pixel = pixels.data()[i];
            const double value = (residual[pixel] - sky_offset) * std::sqrt(weights[pixel]);
            for (int j = 0; j < count; ++j) {
                projected[j] += jacobian[i][j] * value;
            }
        }
        for (int i = 0; i < count; ++i) {
            double step = 0.0;
            for (int j = i; j < count; ++j) {
                step += inverse[i][j] * projected[j];
            }
            const int column = active[i];
            const double scale = column == 0
                ? std::max({pars[0], 0.0001, 20 * output[0]})
                : 1.0;
            const double limit = tolerance * 0.01 * scale;
            const double bounded = std::clamp(step, lower[column] - pars[column],
                                             upper[column] - pars[column]);
            if (!(std::abs(bounded) <= limit)) {
                return false;
            }
        }
        return true;
    }
};

DoubleArray sequential_parameter_errors(
    py::ssize_t width, const std::vector<IndexArray>& fit_pixels,
    const DoubleArray& pars, const DoubleArray& weights, const BoolArray& free,
    int psf_type, const DoubleArray& shape, int osamp, const BilinearPsf* lookup,
    const IntegratedProfile* integrated) {
    DoubleArray errors(pars.size());
    errors.mutable_data()[pars.size() - 1] = 0.0;
    DoubleArray star_parameters(3 + shape.size());
    std::copy_n(shape.data(), shape.size(), star_parameters.mutable_data() + 3);
    SequentialLinearization linearization;
    for (std::size_t star = 0; star < fit_pixels.size(); ++star) {
        const auto base = 3 * star;
        linearization.build(fit_pixels[star], pars.data() + base, free.data() + base,
                            width, weights, psf_type, star_parameters, osamp, lookup, integrated);
        std::copy_n(linearization.output.data(), 3, errors.mutable_data() + base);
    }
    return errors;
}

void sequential_local_sky(const DoubleArray& image, const ImageMask& mask,
                          const DoubleArray& model, const FloatImage& sky,
                          const DoubleArray& initial, double inner, double outer,
                          DoubleArray& offsets) {
    const auto ny = image.shape(0), nx = image.shape(1);
    const double inner2 = inner * inner, outer2 = outer * outer;
    std::vector<double> samples;
    for (py::ssize_t star = 0; star < offsets.size(); ++star) {
        const double xc = initial.data()[3 * star + 1];
        const double yc = initial.data()[3 * star + 2];
        const auto xmin = std::max<py::ssize_t>(0, std::ceil(xc - outer));
        const auto xmax = std::min<py::ssize_t>(nx - 1, std::floor(xc + outer));
        const auto ymin = std::max<py::ssize_t>(0, std::ceil(yc - outer));
        const auto ymax = std::min<py::ssize_t>(ny - 1, std::floor(yc + outer));
        samples.clear();
        for (auto y = ymin; y <= ymax; ++y) {
            for (auto x = xmin; x <= xmax; ++x) {
                const auto pixel = y * nx + x;
                const double dx = x - xc, dy = y - yc;
                const double rr = dx * dx + dy * dy;
                if (rr <= inner2 || rr > outer2 || (mask.size() && mask.data()[pixel])) {
                    continue;
                }
                const double value = image.data()[pixel] - model.data()[pixel] - sky.data()[pixel];
                if (std::isfinite(value)) {
                    samples.push_back(value);
                }
            }
        }
        double offset = 0.0;
        if (samples.size() >= 12) {
            auto middle = samples.begin() + samples.size() / 2;
            std::nth_element(samples.begin(), middle, samples.end());
            offset = *middle;
            if (samples.size() % 2 == 0) {
                offset = (offset + *std::max_element(samples.begin(), middle)) / 2;
            }
        }
        offsets.mutable_data()[star] = offset;
    }
}

std::vector<IndexArray> sequential_pixel_lists(const DoubleArray& initial, const ImageMask& mask,
                                                py::ssize_t ny, py::ssize_t nx, double radius) {
    const auto nstars = (initial.size() - 1) / 3;
    std::vector<IndexArray> lists;
    lists.reserve(nstars);
    std::vector<py::ssize_t> pixels;
    for (py::ssize_t star = 0; star < nstars; ++star) {
        const double xc = initial.data()[3 * star + 1], yc = initial.data()[3 * star + 2];
        if (!std::isfinite(xc) || !std::isfinite(yc)) {
            throw py::value_error("Sequential fitting requires finite initial centroids");
        }
        const auto xmin = static_cast<py::ssize_t>(std::clamp(std::ceil(xc - radius), 0.0, double(nx)));
        const auto xmax = static_cast<py::ssize_t>(std::clamp(std::floor(xc + radius) + 1, 0.0, double(nx)));
        const auto ymin = static_cast<py::ssize_t>(std::clamp(std::ceil(yc - radius), 0.0, double(ny)));
        const auto ymax = static_cast<py::ssize_t>(std::clamp(std::floor(yc + radius) + 1, 0.0, double(ny)));
        pixels.clear();
        for (auto y = ymin; y < ymax; ++y) {
            for (auto x = xmin; x < xmax; ++x) {
                const auto pixel = y * nx + x;
                const double dx = x - xc, dy = y - yc;
                if (dx * dx + dy * dy <= radius * radius && !(mask.size() && mask.data()[pixel])) {
                    pixels.push_back(pixel);
                }
            }
        }
        lists.emplace_back(pixels.size(), pixels.data());
    }
    return lists;
}

double sequential_sky_change(const FloatImage& sky, const FloatImage& old_sky,
                             const DoubleArray& offsets, const DoubleArray& old_offsets,
                             const DoubleArray& image_error, const ImageMask& mask,
                             const DoubleArray& weights, const std::vector<IndexArray>& fit_pixels) {
    const auto ny = sky.shape(0), nx = sky.shape(1);
    const auto by = std::max<py::ssize_t>(ny / 10, 64);
    const auto bx = std::max<py::ssize_t>(nx / 10, 64);
    std::vector<double> samples;
    double largest_region = 0.0;
    for (py::ssize_t row = 0; row < ny; row += by) {
        for (py::ssize_t col = 0; col < nx; col += bx) {
            samples.clear();
            for (auto y = row; y < std::min(ny, row + by); y += 16) {
                for (auto x = col; x < std::min(nx, col + bx); x += 16) {
                    const auto pixel = y * nx + x;
                    const double error = image_error.data()[pixel];
                    const double delta = sky.data()[pixel] - old_sky.data()[pixel];
                    if ((!mask.size() || !mask.data()[pixel]) && error > 0 &&
                        std::isfinite(error) && std::isfinite(delta)) {
                        samples.push_back(std::abs(delta) / error);
                    }
                }
            }
            if (!samples.empty()) {
                auto middle = samples.begin() + samples.size() / 2;
                std::nth_element(samples.begin(), middle, samples.end());
                largest_region = std::max(largest_region, *middle);
            }
        }
    }

    samples.clear();
    for (std::size_t star = 0; star < fit_pixels.size(); ++star) {
        const double offset = offsets.data()[star] - old_offsets.data()[star];
        double total = 0.0, weight_sum = 0.0;
        const auto& pixels = fit_pixels[star];
        for (py::ssize_t i = 0; i < pixels.size(); ++i) {
            const auto pixel = pixels.data()[i];
            const double weight = weights.data()[pixel];
            const double delta = sky.data()[pixel] - old_sky.data()[pixel] + offset;
            if (std::isfinite(weight) && std::isfinite(delta)) {
                total += weight * delta * delta;
                weight_sum += weight;
            }
        }
        if (weight_sum > 0.0) {
            // The norm of the weighted change bounds the projected shift in
            // any fitted parameter, in units of its local formal uncertainty.
            const double offset_sigma = std::abs(offset) * std::sqrt(weight_sum / pixels.size());
            samples.push_back(std::max(offset_sigma, std::sqrt(total)));
        }
    }
    if (samples.empty()) {
        return largest_region;
    }
    auto rank = samples.begin() + static_cast<std::size_t>(0.99 * (samples.size() - 1));
    std::nth_element(samples.begin(), rank, samples.end());
    return std::max(largest_region, *rank);
}

bool sequential_sky_model_moved(const DoubleArray& pars, const DoubleArray& previous,
                                const DoubleArray& image_error, double fitradius) {
    const auto ny = image_error.shape(0), nx = image_error.shape(1);
    for (py::ssize_t base = 0; base + 3 < pars.size(); base += 3) {
        const auto* current = pars.data() + base;
        const auto* old = previous.data() + base;
        const auto x = std::clamp<py::ssize_t>(std::nearbyint(old[1]), 0, nx - 1);
        const auto y = std::clamp<py::ssize_t>(std::nearbyint(old[2]), 0, ny - 1);
        const double noise = image_error.data()[y * nx + x];
        const double shift = std::hypot(current[1] - old[1], current[2] - old[2]);
        const double change = std::abs(current[0] - old[0]) +
                              std::max(current[0], old[0]) * shift / std::max(fitradius, 1.0);
        if (noise > 0 && change > 2 * noise) {
            return true;
        }
    }
    return false;
}

py::tuple sequential_fit(
    const DoubleArray& image, const ImageMask& mask, const DoubleArray& image_error,
    const IndexArray& order, const DoubleArray& initial, const BoolArray& free,
    const DoubleArray& lower, const DoubleArray& upper, int psf_type, const DoubleArray& shape,
    double radius, double footprint_radius, double fitradius, int osamp, int maxiter,
    double tolerance, int reskyiter, bool nofreeze, int centroid_steps,
    double sky_inner, double sky_outer, bool reactivate, double sky_tolerance,
    const DoubleArray& lookup_data, py::ssize_t lookup_image_ny,
    py::ssize_t lookup_image_nx, double lookup_radius, const DoubleArray& lookup_fine,
    double core_full, double core_outer) {
    const auto nstars = order.size();
    if (centroid_steps < 1 || image.ndim() != 2 || image.size() == 0 ||
        image_error.ndim() != 2 || image_error.shape(0) != image.shape(0) ||
        image_error.shape(1) != image.shape(1) ||
        (mask.size() && (mask.ndim() != 2 || mask.shape(0) != image.shape(0) ||
                         mask.shape(1) != image.shape(1))) ||
        initial.ndim() != 1 || initial.size() != 3 * nstars + 1 ||
        free.ndim() != 1 || free.size() != initial.size() ||
        lower.ndim() != 1 || lower.size() != initial.size() ||
        upper.ndim() != 1 || upper.size() != initial.size() ||
        !std::isfinite(fitradius) || fitradius < 0 ||
        !std::isfinite(footprint_radius) || footprint_radius < 0 ||
        psf_type < 1 || psf_type > 6 || (osamp != 1 && osamp != 4)) {
        throw py::value_error("Invalid full sequential fitting arguments");
    }
    const auto ny = image.shape(0), nx = image.shape(1);
    const auto table = bilinear_psf(lookup_data, lookup_image_ny, lookup_image_nx,
                                    lookup_radius, psf_type != 6, lookup_fine, core_full, core_outer);
    const auto* lookup = table.data ? &table : nullptr;
    std::unique_ptr<IntegratedProfile> integrated_profile;
    const auto footprints = sequential_pixel_lists(initial, mask, ny, nx, footprint_radius);
    const auto fit_pixels = sequential_pixel_lists(initial, mask, ny, nx, std::min(fitradius, footprint_radius));
    const auto outer_fit_pixels = fitradius > footprint_radius
        ? sequential_pixel_lists(initial, mask, ny, nx, fitradius) : std::vector<IndexArray>{};
    const auto& diagnostic_pixels = outer_fit_pixels.empty() ? fit_pixels : outer_fit_pixels;
    const DoubleArray unused_coordinates(0);
    DoubleArray weights(image.size());
    for (py::ssize_t i = 0; i < image.size(); ++i) {
        const double error = image_error.data()[i];
        weights.mutable_data()[i] = 1.0 / (error * error);
    }
    // The all-active stopping rule uses the sky change on unique fit pixels.
    std::vector<bool> used(nofreeze ? image.size() : 0);
    if (nofreeze) {
        for (const auto& pixels : diagnostic_pixels) {
            for (py::ssize_t i = 0; i < pixels.size(); ++i) {
                used[pixels.data()[i]] = true;
            }
        }
    }
    const auto make_sky = [&](const DoubleArray& model) {
        FloatImage difference({ny, nx});
        for (py::ssize_t i = 0; i < image.size(); ++i) {
            difference.mutable_data()[i] = static_cast<float>(image.data()[i] - model.data()[i]);
        }
        return estimate_sequential_background(difference, mask,
                                               std::max<py::ssize_t>(nx / 10, 64),
                                               std::max<py::ssize_t>(ny / 10, 64));
    };

    DoubleArray pars(initial.size(), initial.data());
    // Uncertainty calculations also visit fit pixels outside the final
    // circular PSF support. Cover their offsets over the full centroid bounds.
    double max_centroid_shift = 0.0;
    for (py::ssize_t star = 0; star < nstars; ++star) {
        for (int axis = 1; axis <= 2; ++axis) {
            const auto k = 3 * star + axis;
            const double x = initial.data()[k];
            const double lower_shift = std::abs(x - lower.data()[k]);
            const double upper_shift = std::abs(x - upper.data()[k]);
            if (!std::isfinite(lower_shift) || !std::isfinite(upper_shift)) {
                max_centroid_shift = std::numeric_limits<double>::infinity();
            }
            max_centroid_shift = std::max({max_centroid_shift, lower_shift, upper_shift});
        }
    }
    const double table_radius = footprint_radius + max_centroid_shift;
    if (osamp == 4 && psf_type <= 3 && nstars >= 1500 && table_radius <= 14 &&
        shape.size() >= 3 && shape.data()[0] >= .65 && shape.data()[1] >= .65 &&
        (psf_type != 2 || (shape.size() >= 4 && shape.data()[3] <= 6.0)) &&
        (psf_type != 3 || (shape.size() >= 5 && shape.data()[4] >= .02))) {
        integrated_profile = std::make_unique<IntegratedProfile>(psf_type, shape, table_radius);
    }
    const auto* integrated = integrated_profile.get();
    if (integrated) {
        osamp = 1;
    }
    auto model = render_sequential_model(ny, nx, footprints, pars, psf_type, shape, radius, osamp, lookup, integrated);
    auto sky = make_sky(model);
    DoubleArray residual(image.size());
    auto* residual_data = residual.mutable_data();
    DoubleArray sky_offsets(nstars);
    std::fill_n(sky_offsets.mutable_data(), nstars, 0.0);
    const bool fit_local_sky = sky_outer > sky_inner;
    if (fit_local_sky) {
        sequential_local_sky(image, mask, model, sky, initial, sky_inner, sky_outer, sky_offsets);
    }
    for (py::ssize_t i = 0; i < image.size(); ++i) {
        residual_data[i] = image.data()[i] - sky.data()[i] - model.data()[i];
    }

    BoolArray active_parameters(free.size(), free.data());
    IndexArray last_sweep(nstars);
    std::fill_n(last_sweep.mutable_data(), nstars, 0);
    std::vector<bool> frozen(nstars, false);
    std::vector<SequentialLinearization> linearizations(reactivate && !nofreeze ? nstars : 0);
    SequentialLinearization scratch;
    DoubleArray star_parameters(3 + shape.size());
    std::copy_n(shape.data(), shape.size(), star_parameters.mutable_data() + 3);

    int completed = 0, model_sweep = 0, stable_refreshes = 0;
    const bool adaptive_sky = sky_tolerance > 0 && reskyiter > 0;
    bool sky_settled = false;
    FloatImage older_sky;
    DoubleArray older_offsets, sky_reference_pars;
    std::vector<int> sky_refresh_sweeps;
    for (int sweep = 1; sweep <= maxiter; ++sweep) {
        auto result = sequential_sweep_impl(unused_coordinates, unused_coordinates,
                                            footprints, fit_pixels, order, pars,
                                            residual, weights, active_parameters, lower, upper,
                                            psf_type, shape, radius, osamp, true,
                                            centroid_steps, tolerance * 0.01,
                                            sky_offsets.data(), nx, model.mutable_data(), lookup, integrated).cast<py::tuple>();
        pars = result[0].cast<DoubleArray>();
        residual = result[1].cast<DoubleArray>();
        residual_data = residual.mutable_data();
        double change = result[2].cast<double>();

        if (reskyiter > 0 && sweep % reskyiter == 0 &&
            (!sky_settled || sequential_sky_model_moved(pars, sky_reference_pars, image_error, fitradius))) {
            if (sky_settled) {
                stable_refreshes = 0;
                sky_settled = false;
            }
            model_sweep = sweep;
            sky_refresh_sweeps.push_back(sweep);
            auto old_sky = sky;
            DoubleArray old_offsets(nstars, sky_offsets.data());
            auto next_sky = make_sky(model);
            std::vector<float> previous;
            double largest_delta = 0.0;
            for (py::ssize_t i = 0; i < image.size(); ++i) {
                const double delta = sky.data()[i] - next_sky.data()[i];
                residual_data[i] += delta;
                if (nofreeze && used[i]) {
                    previous.push_back(sky.data()[i]);
                    largest_delta = std::max(largest_delta, std::abs(delta));
                }
            }
            if (!previous.empty()) {
                auto middle = previous.begin() + previous.size() / 2;
                std::nth_element(previous.begin(), middle, previous.end());
                double center = *middle;
                if (previous.size() % 2 == 0) {
                    center = (center + *std::max_element(previous.begin(), middle)) / 2;
                }
                change = std::max(change, 100 * largest_delta / std::max(std::abs(center), 1.0));
            }
            sky = std::move(next_sky);
            if (fit_local_sky) {
                sequential_local_sky(image, mask, model, sky, initial, sky_inner, sky_outer, sky_offsets);
                for (py::ssize_t star = 0; star < nstars; ++star) {
                    const double old = old_offsets.data()[star];
                    change = std::max(change, 100 * std::abs(sky_offsets.data()[star] - old) /
                                              std::max(std::abs(old), 1.0));
                }
            }
            if (adaptive_sky) {
                const auto stable_against = [&](const FloatImage& map, const DoubleArray& offsets) {
                    return sequential_sky_change(sky, map, sky_offsets, offsets, image_error,
                                                 mask, weights, fit_pixels) <= sky_tolerance;
                };
                const bool stable = stable_against(old_sky, old_offsets) &&
                    (sky_refresh_sweeps.size() < 2 || stable_against(older_sky, older_offsets));
                stable_refreshes = stable ? stable_refreshes + 1 : 0;
                sky_settled = stable_refreshes >= 2;
                older_sky = std::move(old_sky);
                older_offsets = std::move(old_offsets);
                if (sky_settled) {
                    sky_reference_pars = DoubleArray(pars.size(), pars.data());
                }
            }
        }
        bool all_frozen = true;
        for (py::ssize_t star = 0; star < nstars; ++star) {
            if (!frozen[star]) {
                last_sweep.mutable_data()[star] = sweep;
            }
            if (nofreeze || (frozen[star] && !reactivate)) {
                continue;
            }
            const auto base = 3 * star;
            const auto& pixels = fit_pixels[star];
            auto& linearization = reactivate ? linearizations[star] : scratch;
            if (!frozen[star]) {
                linearization.build(pixels, pars.data() + base, free.data() + base,
                                    nx, weights, psf_type, star_parameters, osamp, lookup, integrated);
            }
            frozen[star] = linearization.converged(pixels, residual_data, weights.data(),
                                                   pars.data() + base, lower.data() + base,
                                                   upper.data() + base, tolerance, sky_offsets.data()[star]);
            if (frozen[star]) {
                std::fill_n(active_parameters.mutable_data() + base, 3, false);
            } else {
                all_frozen = false;
                std::copy_n(free.data() + base, 3, active_parameters.mutable_data() + base);
            }
        }

        completed = sweep;
        const bool stars_converged = nofreeze ? change <= tolerance : all_frozen;
        if (stars_converged &&
            ((nofreeze && !adaptive_sky) || reskyiter <= 0 || reskyiter > maxiter ||
             model_sweep == sweep ||
             (sky_settled && !sequential_sky_model_moved(pars, sky_reference_pars, image_error, fitradius)))) {
            break;
        }
    }
    auto errors = sequential_parameter_errors(nx, fit_pixels, pars, weights, free,
                                              psf_type, shape, osamp, lookup, integrated);
    DoubleArray chisq(nstars), rms(nstars);
    for (py::ssize_t star = 0; star < nstars; ++star) {
        const auto& pixels = diagnostic_pixels[star];
        const double amplitude = pars.data()[3 * star];
        double chi_sum = 0.0, rms_sum = 0.0;
        for (py::ssize_t i = 0; i < pixels.size(); ++i) {
            const auto pixel = pixels.data()[i];
            const double value = image.data()[pixel] - sky.data()[pixel] -
                                 sky_offsets.data()[star] - model.data()[pixel];
            const double normalized = value / image_error.data()[pixel];
            chi_sum += normalized * normalized;
            const double relative = value / amplitude;
            rms_sum += relative * relative;
        }
        chisq.mutable_data()[star] = chi_sum / pixels.size();
        rms.mutable_data()[star] = std::sqrt(rms_sum / pixels.size());
    }
    return py::make_tuple(std::move(pars), std::move(sky), std::move(model), completed,
                          std::move(errors), std::move(last_sweep), std::move(sky_offsets),
                          py::make_tuple(std::move(chisq), std::move(rms)), sky_refresh_sweeps);
}

struct PixelBox {
    py::ssize_t x0, x1, y0, y1;
};

PixelBox forced_box(double x, double y, double radius, py::ssize_t nx, py::ssize_t ny) {
    return {
        static_cast<py::ssize_t>(std::max(std::floor(x - radius), 0.0)),
        static_cast<py::ssize_t>(std::min(std::ceil(x + radius + 1), static_cast<double>(nx))),
        static_cast<py::ssize_t>(std::max(std::floor(y - radius), 0.0)),
        static_cast<py::ssize_t>(std::min(std::ceil(y + radius + 1), static_cast<double>(ny))),
    };
}

// Fractional-phase lookup as in the standalone lanczos package. Interpolate
// between tabulated phases to retain double-precision weights in the coadd.
std::array<double, 6> lanczos3_weights(double phase) {
    static constexpr int steps = 8192;
    static const auto table = [] {
        std::array<std::array<double, 6>, steps + 1> lut{};
        const auto sinc = [](double x) {
            return x == 0. ? 1. : std::sin(kPi * x) / (kPi * x);
        };
        for (int i = 0; i <= steps; ++i) {
            for (int tap = 0; tap < 6; ++tap) {
                const double x = static_cast<double>(i) / steps - (tap - 2);
                if (x == 0.) {
                    lut[i][tap] = 1.;
                } else if (std::abs(x) < 3. && i != 0 && i != steps) {
                    lut[i][tap] = sinc(x) * sinc(x / 3.);
                }
            }
        }
        return lut;
    }();
    const double position = phase * steps;
    const int lower = std::min(static_cast<int>(position), steps - 1);
    const double fraction = position - lower;
    std::array<double, 6> weights{};
    for (int tap = 0; tap < 6; ++tap) {
        weights[tap] = table[lower][tap] + fraction * (table[lower + 1][tap] - table[lower][tap]);
    }
    return weights;
}

py::tuple resample_lanczos3(const DoubleArray& data, const DoubleArray& variance,
                           const BoolArray& valid, const DoubleArray& x, const DoubleArray& y) {
    const auto same_shape = [](const py::array& a, const py::array& b) {
        return a.ndim() == 2 && b.ndim() == 2 &&
               a.shape(0) == b.shape(0) && a.shape(1) == b.shape(1);
    };
    if (!same_shape(data, variance) || !same_shape(data, valid) ||
        !same_shape(x, y) || data.size() == 0) {
        throw py::value_error("Invalid Lanczos-3 resampling shapes");
    }
    const auto nx = data.shape(1), ny = data.shape(0);
    const auto n = x.size();
    py::array_t<bool> accepted({x.shape(0), x.shape(1)});
    DoubleArray values(n), noise(n);
    auto* use = accepted.mutable_data();
    auto* value_out = values.mutable_data();
    auto* noise_out = noise.mutable_data();
    const auto* data_in = data.data();
    const auto* variance_in = variance.data();
    const auto* good = valid.data();
    const auto* px = x.data();
    const auto* pypos = y.data();
    py::ssize_t count = 0;
    static constexpr double eps = 1.e-7;
    const auto snap = [](double p, py::ssize_t limit) {
        p = std::clamp(p, 0., static_cast<double>(limit - 1));
        const double nearest = std::round(p);
        return std::abs(p - nearest) < eps ? nearest : p;
    };
    {
        py::gil_scoped_release release;
        for (py::ssize_t j = 0; j < n; ++j) {
            use[j] = false;
            if (!(px[j] >= -eps && px[j] <= nx - 1 + eps &&
                  pypos[j] >= -eps && pypos[j] <= ny - 1 + eps)) {
                continue;
            }
            const double u = snap(px[j], nx), v = snap(pypos[j], ny);
            const auto ix = static_cast<py::ssize_t>(u), iy = static_cast<py::ssize_t>(v);
            const auto wx = lanczos3_weights(u - ix), wy = lanczos3_weights(v - iy);
            double full_x = 0., full_y = 0.;
            for (int tap = 0; tap < 6; ++tap) {
                full_x += std::abs(wx[tap]);
                full_y += std::abs(wy[tap]);
            }
            double sum = 0., var = 0., support = 0., abs_support = 0.;
            const auto first_x = std::max<py::ssize_t>(0, 2 - ix);
            const auto end_x = std::min<py::ssize_t>(6, nx - ix + 2);
            const auto first_y = std::max<py::ssize_t>(0, 2 - iy);
            const auto end_y = std::min<py::ssize_t>(6, ny - iy + 2);
            for (auto dy = first_y; dy < end_y; ++dy) {
                const auto row = (iy + dy - 2) * nx + ix - 2;
                for (auto dx = first_x; dx < end_x; ++dx) {
                    const auto index = row + dx;
                    if (good[index]) {
                        const double kernel = wx[dx] * wy[dy];
                        sum += kernel * data_in[index];
                        var += kernel * kernel * variance_in[index];
                        support += kernel;
                        abs_support += std::abs(kernel);
                    }
                }
            }
            if (abs_support >= .5 * full_x * full_y && support >= .25 * abs_support) {
                use[j] = true;
                value_out[count] = sum / support;
                noise_out[count] = var / (support * support);
                ++count;
            }
        }
    }
    const py::slice used(0, count, 1);
    return py::make_tuple(accepted, values[used], noise[used]);
}

void accumulate_joint_tile(
    const DoubleArray& numerator, const DoubleArray& information,
    const DoubleArray& px, const DoubleArray& pypos,
    py::array_t<double, 0> sum_numerator, py::array_t<double, 0> sum_information,
    py::array_t<std::uint32_t, 0> coverage) {
    const auto same_shape = [](const py::array& a, const py::array& b) {
        return a.ndim() == 2 && b.ndim() == 2 &&
               a.shape(0) == b.shape(0) && a.shape(1) == b.shape(1);
    };
    if (!same_shape(numerator, information) || !same_shape(px, pypos) ||
        !same_shape(px, sum_numerator) || !same_shape(px, sum_information) ||
        !same_shape(px, coverage) || numerator.size() == 0) {
        throw py::value_error("Invalid joint map accumulation shapes");
    }
    const auto nx = numerator.shape(1), ny = numerator.shape(0);
    const auto x = px.unchecked<2>(), y = pypos.unchecked<2>();
    const auto* num = numerator.data();
    const auto* info = information.data();
    auto sn = sum_numerator.mutable_unchecked<2>();
    auto si = sum_information.mutable_unchecked<2>();
    auto count = coverage.mutable_unchecked<2>();
    py::gil_scoped_release release;
    for (py::ssize_t row = 0; row < x.shape(0); ++row) {
        for (py::ssize_t col = 0; col < x.shape(1); ++col) {
            const double u = x(row, col), v = y(row, col);
            if (!(u >= 0 && u <= nx - 1 && v >= 0 && v <= ny - 1)) {
                continue;
            }
            const auto left = static_cast<py::ssize_t>(u);
            const auto top = static_cast<py::ssize_t>(v);
            const auto right = std::min(left + 1, nx - 1);
            const auto bottom = std::min(top + 1, ny - 1);
            const double dx = u - left, dy = v - top;
            const double tl = (1. - dx) * (1. - dy), tr = dx * (1. - dy);
            const double bl = (1. - dx) * dy, br = dx * dy;
            const auto interpolate = [&](const double* map) {
                return tl * map[top * nx + left] + tr * map[top * nx + right] +
                       bl * map[bottom * nx + left] + br * map[bottom * nx + right];
            };
            const double sampled = interpolate(info);
            sn(row, col) += interpolate(num);
            si(row, col) += sampled;
            count(row, col) += sampled > 0.;
        }
    }
}

DoubleArray joint_pixel_scores(
    const DoubleArray& signal, const DoubleArray& weights,
    const DoubleArray& x, const DoubleArray& y,
    int psf_type, const DoubleArray& shape, double radius, int osamp,
    double flux, double visit_scale, const DoubleArray& lookup_data,
    py::ssize_t lookup_image_ny, py::ssize_t lookup_image_nx, double lookup_radius,
    const DoubleArray& lookup_fine, double core_full, double core_outer) {
    constexpr std::array<py::ssize_t, 6> shape_sizes{3, 4, 5, 5, 4, 0};
    if (signal.ndim() != 2 || weights.ndim() != 2 ||
        signal.shape(0) != weights.shape(0) || signal.shape(1) != weights.shape(1) ||
        x.ndim() != 1 || y.ndim() != 1 || x.size() != y.size() ||
        psf_type < 1 || psf_type > 6 || shape.ndim() != 1 ||
        shape.size() != shape_sizes[psf_type - 1] ||
        !(radius >= 0) || !std::isfinite(radius) || (osamp != 1 && osamp != 4)) {
        throw py::value_error("Invalid joint pixel scoring arguments");
    }
    const auto lookup = bilinear_psf(lookup_data, lookup_image_ny, lookup_image_nx,
                                      lookup_radius, psf_type != 6, lookup_fine,
                                      core_full, core_outer);
    const auto nx = signal.shape(1), ny = signal.shape(0);
    DoubleArray scores({py::ssize_t{2}, x.size()});
    DoubleArray parameters(3 + shape.size());
    double* star = parameters.mutable_data();
    star[0] = 1.;
    std::copy_n(shape.data(), shape.size(), star + 3);
    const auto* data = signal.data();
    const auto* weight = weights.data();
    const auto* px = x.data();
    const auto* pypos = y.data();
    auto* numerator = scores.mutable_data();
    auto* information = numerator + x.size();
    const auto count = x.size();
    const double radius2 = radius * radius;
    const double correction_radius = std::min(radius, lookup.radius);
    const double correction_radius2 = correction_radius * correction_radius;
    const bool normalize_lookup = lookup.data && lookup.correction;
    const double norm = 1. / (osamp * osamp);
    {
        const auto score = [&](auto parse, auto evaluate) {
            for (py::ssize_t j = 0; j < count; ++j) {
                const double xc = px[j], yc = pypos[j];
                numerator[j] = information[j] = 0.;
                if (!(xc >= 0 && xc < nx && yc >= 0 && yc < ny)) {
                    continue;
                }
                star[1] = xc;
                star[2] = yc;
                const auto profile = parse(parameters);
                auto xa = static_cast<py::ssize_t>(std::ceil(xc - radius));
                auto xb = static_cast<py::ssize_t>(std::floor(xc + radius)) + 1;
                auto ya = static_cast<py::ssize_t>(std::ceil(yc - radius));
                auto yb = static_cast<py::ssize_t>(std::floor(yc + radius)) + 1;
                if (!normalize_lookup) {
                    xa = std::max<py::ssize_t>(0, xa);
                    ya = std::max<py::ssize_t>(0, ya);
                    xb = std::min(nx, xb);
                    yb = std::min(ny, yb);
                }
                double dot = 0., ivar = 0., flux_delta = 0.;
                for (auto iy = ya; iy < yb; ++iy) {
                    for (auto ix = xa; ix < xb; ++ix) {
                        const double dx = ix - xc, dy = iy - yc;
                        const double distance2 = dx * dx + dy * dy;
                        if (distance2 > radius2) {
                            continue;
                        }
                        const bool on_image = ix >= 0 && ix < nx && iy >= 0 && iy < ny;
                        const auto pixel = iy * nx + ix;
                        const double w = on_image ? weight[pixel] : 0.;
                        const bool correct_flux = normalize_lookup && distance2 <= correction_radius2;
                        if (!(w > 0) && !correct_flux) {
                            continue;
                        }
                        double model = 0.;
                        for (int sy = 0; sy < osamp; ++sy) {
                            for (int sx = 0; sx < osamp; ++sx) {
                                evaluate(ix + (sx + .5) / osamp - .5,
                                         iy + (sy + .5) / osamp - .5, profile, 0, &model);
                            }
                        }
                        model *= norm;
                        if (lookup.data) {
                            const double analytic = model;
                            lookup.add(ix, iy, star, 0, &model);
                            if (correct_flux) {
                                flux_delta += model - analytic;
                            }
                        }
                        if (w > 0) {
                            const double weighted_model = w * model;
                            dot += weighted_model * data[pixel];
                            ivar += weighted_model * model;
                        }
                    }
                }
                const double scale = visit_scale / (flux + flux_delta);
                if (ivar > 0 && std::isfinite(scale)) {
                    numerator[j] = dot * scale;
                    information[j] = ivar * scale * scale;
                }
            }
        };
        if (psf_type == 1) {
            const auto gaussian = parse_gaussian_parameters(parameters);
            const auto ellipse = ellipse_coefficients(gaussian.xsigma, gaussian.ysigma,
                                                       gaussian.theta);
            // The PSF shape is fixed for the entire visit.
            const auto center = [star](const DoubleArray&) {
                return std::array<double, 2>{star[1], star[2]};
            };
            const auto evaluate = [ellipse](double px, double py, const auto& center,
                                             int, double* value) {
                const double dx = px - center[0], dy = py - center[1];
                *value += std::exp(-.5 * (ellipse.cxx * dx * dx + ellipse.cxy * dx * dy +
                                            ellipse.cyy * dy * dy));
            };
            py::gil_scoped_release release;
            score(center, evaluate);
        } else {
            py::gil_scoped_release release;
            visit_psf(psf_type, score);
        }
    }
    return scores;
}

template <class Real, class Parse, class Evaluate>
bool forced_centroid_step(
    const PixelBox& fit, py::ssize_t nx, const Real* data, const double* weights,
    DoubleArray& parameters, double old_amp, double xc, double yc, double radius,
    int osamp, Parse parse, Evaluate evaluate, const BilinearPsf* lookup,
    double& amplitude, double& dx, double& dy, double& variance_factor,
    std::array<double, 3>& centroid_covariance, bool raw = false) {
    const LocalVector initial{old_amp > 0 ? old_amp : 1.0, xc, yc, 0};
    const double norm = 1.0 / (osamp * osamp);
    const auto visit = [&](const LocalVector& trial, int derivatives, auto consume) {
        std::copy_n(trial.begin(), 3, parameters.mutable_data());
        const auto profile = parse(parameters);
        for (auto iy = fit.y0; iy < fit.y1; ++iy) {
            for (auto ix = fit.x0; ix < fit.x1; ++ix) {
                std::array<double, 4> values{};
                for (int sy = 0; sy < osamp; ++sy) {
                    for (int sx = 0; sx < osamp; ++sx) {
                        evaluate(ix + (sx + 0.5) / osamp - 0.5,
                                 iy + (sy + 0.5) / osamp - 0.5,
                                 profile, derivatives, values.data());
                    }
                }
                const double rx = ix - trial[1], ry = iy - trial[2];
                if (std::sqrt(rx*rx + ry*ry) > radius) {
                    values[0] = 0;
                }
                for (auto& value : values) {
                    value *= norm;
                }
                if (lookup && rx * rx + ry * ry <= radius * radius) {
                    lookup->add(ix, iy, trial.data(), derivatives, values.data());
                }
                const auto pixel = iy * nx + ix;
                consume(data[pixel] - values[0] - trial[3], weights[pixel],
                        LocalVector{values[1], values[2], values[3], 1});
            }
        }
    };

    std::array<LocalVector, 4> weighted_normal{}, covariance_normal{};
    LocalVector rhs{}, step{}, inverse_column{};
    double start_cost = 0;
    visit(initial, 3, [&](double residual, double w, const LocalVector& jac) {
        start_cost += residual * residual * w;
        for (int a = 0; a < 4; ++a) {
            const double weighted = jac[a] * w;
            rhs[a] += weighted * residual;
            for (int b = 0; b <= a; ++b) {
                covariance_normal[a][b] += weighted * jac[b];
            }
        }
    });
    // Inverse-variance weighted Gauss-Newton step: (J^T W J) step = J^T W r.
    // The same normal matrix gives the parameter covariance.
    weighted_normal = covariance_normal;
    if (!solve_star_step(weighted_normal, rhs, 4, step) ||
        !solve_star_step(covariance_normal, LocalVector{1, 0, 0, 0}, 4, inverse_column)) {
        return false;
    }
    const auto centroid_errors = [&]() {
        LocalVector inverse_x{}, inverse_y{};
        if (solve_star_step(covariance_normal, LocalVector{0, 1, 0, 0}, 4, inverse_x) &&
            solve_star_step(covariance_normal, LocalVector{0, 0, 1, 0}, 4, inverse_y)) {
            centroid_covariance = {inverse_x[1], (inverse_x[2] + inverse_y[1]) / 2, inverse_y[2]};
        }
    };
    if (raw) {
        // Source-level step control: report the full Gauss-Newton centroid
        // step and leave limiting and acceptance to the caller, which combines
        // every exposure's step before deciding. Only a runaway guard of the
        // fitting box size is applied here. The caller refits the amplitude
        // at the fixed position.
        if (!std::isfinite(start_cost) || !std::isfinite(step[1]) || !std::isfinite(step[2])) {
            return false;
        }
        const double guard = std::max<double>(fit.x1 - fit.x0, fit.y1 - fit.y0);
        amplitude = initial[0];
        dx = std::clamp(step[1], -guard, guard);
        dy = std::clamp(step[2], -guard, guard);
        variance_factor = inverse_column[0];
        centroid_errors();
        return true;
    }
    const auto trial_cost = [&](double fraction) {
        auto trial = initial;
        for (int k = 0; k < 4; ++k) {
            trial[k] += fraction * step[k];
        }
        double cost = 0;
        visit(trial, 0, [&](double residual, double w, const auto&) {
            cost += residual * residual * w;
        });
        return cost;
    };
    const double midpoint = trial_cost(0.5) - start_cost;
    const double endpoint = trial_cost(1.0) - start_cost;
    if (!std::isfinite(start_cost) || !std::isfinite(midpoint) || !std::isfinite(endpoint)) {
        return false;
    }
    const double alpha = (endpoint - 4 * midpoint) / (4 * (endpoint - 2 * midpoint));
    const double fraction = std::isfinite(alpha) ? std::clamp(alpha, 0.0, 1.0) : 1.0;

    // Mirror PSFBase.steps and newpars: limit the proposed step, halve at
    // most three times when crossing a bound, then clamp the final position.
    const std::array<double, 3> lower{0, static_cast<double>(fit.x0), static_cast<double>(fit.y0)};
    const std::array<double, 3> upper{std::numeric_limits<double>::infinity(),
        static_cast<double>(fit.x1 - 1), static_cast<double>(fit.y1 - 1)};
    std::array<double, 3> bounds_step{initial[0] * 0.5, 0.5, 0.5}, fitted{};
    for (int k = 0; k < 3; ++k) {
        const auto in_bounds = [&](double v) { return v > lower[k] && v < upper[k]; };
        const double original_limit = bounds_step[k];
        for (int direction : {-1, 1}) {
            bool crosses_bound = !in_bounds(initial[k] + direction * original_limit);
            for (int retry = 0; retry < 3 && crosses_bound; ++retry) {
                bounds_step[k] *= 0.5;
                crosses_bound = !in_bounds(initial[k] + direction * bounds_step[k]);
            }
        }
        double delta = std::clamp(step[k] * fraction, -bounds_step[k], bounds_step[k]);
        for (int retry = 0; retry < 3 && !in_bounds(initial[k] + delta); ++retry) {
            delta *= 0.5;
        }
        fitted[k] = std::clamp(initial[k] + delta, lower[k] + 1e-30, upper[k] - 1e-30);
    }
    amplitude = fitted[0];
    dx = fitted[1] - xc;
    dy = fitted[2] - yc;
    variance_factor = inverse_column[0];
    centroid_errors();
    return true;
}

template <typename Real, bool Recenter = false, bool Raw = false>
py::object forced_amplitudes(
    const py::array_t<Real, py::array::c_style | py::array::forcecast>& image,
    const DoubleArray& weights, const DoubleArray& x, const DoubleArray& y,
    const DoubleArray& amplitude, const IndexArray& stars, double fit_radius,
    int psf_type, const DoubleArray& shape, double radius, int osamp,
    const DoubleArray& lookup_data, py::ssize_t lookup_image_ny, py::ssize_t lookup_image_nx,
    double lookup_radius, const DoubleArray& old_positions, const DoubleArray& lookup_fine,
    double core_full, double core_outer, const DoubleArray& reference_x,
    const DoubleArray& reference_y) {
    // Raw steps also report two chi-squares over one fitting box centred on
    // each source's reference (last accepted) position, both in this
    // residual image: column 9 with the source at its trial position and
    // column 10 with it at the reference position (amplitude refit at each).
    // Their difference judges the step with the same pixels and the same
    // neighbour models. Without references both use the star's own box and
    // position.
    const bool referenced = Raw && reference_x.size() > 0;
    if (referenced && (reference_x.ndim() != 1 || reference_y.ndim() != 1 ||
                       reference_x.size() != x.size() || reference_y.size() != x.size())) {
        throw py::value_error("Forced reference positions must match the source positions");
    }
    constexpr py::ssize_t ncol = Raw ? 11 : (Recenter ? 9 : 4);
    if (image.ndim() != 2 || weights.ndim() != 2 ||
        weights.shape(0) != image.shape(0) || weights.shape(1) != image.shape(1) ||
        x.ndim() != 1 || y.ndim() != 1 || amplitude.ndim() != 1 || stars.ndim() != 1 ||
        x.size() != y.size() || x.size() != amplitude.size() || shape.ndim() != 1 ||
        psf_type < 1 || psf_type > 6 || (osamp != 1 && osamp != 4) ||
        !std::isfinite(radius) || radius < 0 || !std::isfinite(fit_radius) || fit_radius < 0) {
        throw py::value_error("Invalid forced amplitude fitting arguments");
    }
    const auto ny = image.shape(0), nx = image.shape(1);
    const auto table = bilinear_psf(lookup_data, lookup_image_ny, lookup_image_nx,
                                    lookup_radius, psf_type != 6, lookup_fine, core_full, core_outer);
    const auto* lookup = table.data ? &table : nullptr;
    const bool relocate = old_positions.size() != 0;
    if (relocate && (old_positions.ndim() != 2 || old_positions.shape(0) != x.size() ||
                     old_positions.shape(1) != 2)) {
        throw py::value_error("Invalid previous forced source positions");
    }
    // Keep the original image intact if any source needs the Python fallback.
    py::array_t<Real> residual({ny, nx}, image.data());
    DoubleArray result({stars.size(), ncol});
    auto out = result.mutable_unchecked<2>();
    auto* data = residual.mutable_data();
    const auto* weight = weights.data();
    const double norm = 1.0 / (osamp * osamp);
    DoubleArray parameters(3 + shape.size());
    *parameters.mutable_data() = 1.0;
    std::copy_n(shape.data(), shape.size(), parameters.mutable_data() + 3);
    const auto inside = [&](double xc, double yc) {
        return xc >= 0 && xc < nx && yc >= 0 && yc < ny;
    };
    const auto sample_footprint = [&](double xc, double yc, const PixelBox& box, auto consume) {
        *parameters.mutable_data(0) = 1.0;
        *parameters.mutable_data(1) = xc;
        *parameters.mutable_data(2) = yc;
        const auto sample = [&](auto parse, auto evaluate) {
            const auto profile = parse(parameters);
            for (auto iy = box.y0; iy < box.y1; ++iy) {
                for (auto ix = box.x0; ix < box.x1; ++ix) {
                    const double dx = ix - xc, dy = iy - yc;
                    double value = 0.0;
                    if (std::sqrt(dx * dx + dy * dy) <= radius) {
                        for (int sy = 0; sy < osamp; ++sy) {
                            for (int sx = 0; sx < osamp; ++sx) {
                                evaluate(ix + (sx + 0.5) / osamp - 0.5,
                                         iy + (sy + 0.5) / osamp - 0.5, profile, 0, &value);
                            }
                        }
                        value *= norm;
                        if (lookup) {
                            lookup->add(ix, iy, parameters.data(), 0, &value);
                        }
                    }
                    consume(ix, iy, value);
                }
            }
        };
        visit_psf(psf_type, sample);
    };

    if (relocate) {
        // Restore every old model before placing any model at its new center.
        for (int phase : {1, -1}) {
            for (py::ssize_t star = 0; star < x.size(); ++star) {
                const double amp = amplitude.data()[star];
                const double old_x = old_positions.data()[2 * star];
                const double old_y = old_positions.data()[2 * star + 1];
                const double new_x = x.data()[star], new_y = y.data()[star];
                if (!(amp > 0) || (old_x == new_x && old_y == new_y)) {
                    continue;
                }
                const double xc = phase > 0 ? old_x : new_x;
                const double yc = phase > 0 ? old_y : new_y;
                if (inside(xc, yc)) {
                    sample_footprint(xc, yc, forced_box(xc, yc, radius, nx, ny),
                        [&](auto ix, auto iy, double value) { data[iy * nx + ix] += phase * amp * value; });
                }
            }
        }
    }

    std::vector<double> unit;
    for (py::ssize_t i = 0; i < stars.size(); ++i) {
        const auto star = *stars.data(i);
        if (star < 0 || star >= x.size()) {
            throw py::value_error("Forced source index is out of range");
        }
        const double xc = x.data()[star], yc = y.data()[star], old_amp = amplitude.data()[star];
        if (!inside(xc, yc) && relocate) {
            for (py::ssize_t k = 0; k < ncol; ++k) {
                out(i, k) = 0.0;
            }
            continue;
        }
        if (!inside(xc, yc) || !std::isfinite(old_amp) || old_amp < 0) {
            return py::none();
        }

        const auto footprint = forced_box(xc, yc, radius, nx, ny);
        const auto fit = forced_box(xc, yc, fit_radius, nx, ny);
        const auto width = footprint.x1 - footprint.x0;
        const auto npix = (fit.x1 - fit.x0) * (fit.y1 - fit.y0);
        if (npix <= (Recenter ? 4 : 1) ||
            (Recenter && (fit.x1 - fit.x0 < 2 || fit.y1 - fit.y0 < 2))) {
            return py::none();
        }
        unit.resize(width * (footprint.y1 - footprint.y0));
        sample_footprint(xc, yc, footprint, [&](auto ix, auto iy, double value) {
            unit[(iy - footprint.y0) * width + ix - footprint.x0] = value;
        });
        const auto footprint_values = [&](auto operation) {
            for (auto iy = footprint.y0; iy < footprint.y1; ++iy) {
                for (auto ix = footprint.x0; ix < footprint.x1; ++ix) {
                    operation(data[iy * nx + ix], unit[(iy - footprint.y0) * width + ix - footprint.x0]);
                }
            }
        };
        const auto fit_values = [&](auto operation) {
            for (auto iy = fit.y0; iy < fit.y1; ++iy) {
                for (auto ix = fit.x0; ix < fit.x1; ++ix) {
                    const double model =
                        iy >= footprint.y0 && iy < footprint.y1 && ix >= footprint.x0 && ix < footprint.x1
                        ? unit[(iy - footprint.y0) * width + ix - footprint.x0] : 0.0;
                    const auto pixel = iy * nx + ix;
                    operation(model, data[pixel], weight[pixel]);
                }
            }
        };
        if (old_amp > 0) {
            footprint_values([&](Real& pixel, double model) { pixel += old_amp * model; });
        }
        double fitted = 0, dx = 0, dy = 0, variance_factor = 0;
        std::array<double, 3> centroid_covariance{};
        if constexpr (Recenter) {
            // Raw steps linearize at the best amplitude for the catalog
            // position: the centroid step scales with the amplitude it is
            // linearized at, and there is no line search to correct it.
            double linearize_amp = old_amp;
            if constexpr (Raw) {
                double dot = 0, norm2 = 0;
                fit_values([&](double model, double pixel, double wt) {
                    dot += wt * model * pixel;
                    norm2 += wt * model * model;
                });
                if (!std::isfinite(dot)) {
                    return py::none();
                }
                linearize_amp = norm2 > 0 ? std::max(dot / norm2, 0.0) : 0.0;
            }
            const auto solve = [&](auto parse, auto evaluate) {
                return forced_centroid_step(fit, nx, data, weight, parameters,
                                            linearize_amp, xc, yc, radius, osamp, parse, evaluate, lookup,
                                            fitted, dx, dy, variance_factor, centroid_covariance,
                                            Raw);
            };
            bool solved = false;
            visit_psf(psf_type, [&](auto parse, auto evaluate) { solved = solve(parse, evaluate); });
            if (!solved) {
                // Degenerate centroid system (for example no positive flux
                // in the box): fit the amplitude at the fixed position, take
                // no centroid step and report an undefined centroid
                // covariance, so this visit carries no astrometric weight.
                // Giving up here would send the whole exposure to Python.
                double dot = 0, norm2 = 0;
                fit_values([&](double model, double pixel, double wt) {
                    dot += wt * model * pixel;
                    norm2 += wt * model * model;
                });
                if (!std::isfinite(dot)) {
                    return py::none();
                }
                fitted = norm2 > 0 ? std::max(dot / norm2, 0.0) : 0.0;
                dx = dy = 0.0;
                variance_factor = norm2 > 0 ? 1.0 / norm2 : 0.0;
                const double nan = std::numeric_limits<double>::quiet_NaN();
                centroid_covariance = {nan, nan, nan};
            }
            if constexpr (Raw) {
                // The residual keeps the model at the catalog position, so
                // fit the amplitude there (inverse-variance weighted).
                double dot = 0, norm2 = 0;
                fit_values([&](double model, double pixel, double wt) {
                    dot += wt * model * pixel;
                    norm2 += wt * model * model;
                });
                if (!std::isfinite(dot)) {
                    return py::none();
                }
                fitted = norm2 > 0 ? std::max(dot / norm2, 0.0) : 0.0;
            }
        } else {
            // The fixed-position NNLS problem has one inverse-variance-weighted
            // column, so masked (zero-weight) pixels do not enter the flux.
            double dot = 0, norm2 = 0;
            fit_values([&](double model, double pixel, double wt) {
                dot += wt * model * pixel;
                norm2 += wt * model * model;
            });
            if (!std::isfinite(dot)) {
                return py::none();
            }
            // A source whose fit pixels are all masked gets no measurement.
            fitted = norm2 > 0 ? std::max(dot / norm2, 0.0) : 0.0;
        }
        double chisq = 0.0, hessian = 0.0;
        py::ssize_t usable = 0;
        fit_values([&](double model, double pixel, double wt) {
            const double error = pixel - fitted * model;
            chisq += wt * error * error;
            hessian += wt * model * model;
            usable += wt > 0;
        });
        if (!std::isfinite(chisq)) {
            return py::none();
        }
        if (!(hessian > 0)) {
            // No weighted pixels: record an empty measurement (npix = 0).
            for (py::ssize_t k = 0; k < ncol; ++k) {
                out(i, k) = 0.0;
            }
            continue;
        }
        // Degrees of freedom count only pixels that carry weight.
        const double dof = std::max<double>(usable - (Recenter ? 4 : 1), 1);
        out(i, 0) = fitted;
        // Raw steps refit the amplitude at the fixed position, so its error
        // is the fixed-position one.
        out(i, 1) = (Recenter && !Raw) ? std::sqrt(chisq / dof * variance_factor)
                            : std::sqrt(chisq / dof / hessian);
        out(i, 2) = usable > 0 ? chisq / usable : 0.0;
        out(i, 3) = usable;
        if constexpr (Recenter) {
            out(i, 4) = dx;
            out(i, 5) = dy;
            std::copy(centroid_covariance.begin(), centroid_covariance.end(), &out(i, 6));
        }
        if constexpr (Raw) {
            double rx = referenced ? reference_x.data()[star] : xc;
            double ry = referenced ? reference_y.data()[star] : yc;
            if (!std::isfinite(rx) || !std::isfinite(ry) || !inside(rx, ry)) {
                rx = xc;
                ry = yc;
            }
            const auto box = forced_box(rx, ry, fit_radius, nx, ny);
            const auto trial_model = [&](py::ssize_t ix, py::ssize_t iy) {
                return iy >= footprint.y0 && iy < footprint.y1 && ix >= footprint.x0 && ix < footprint.x1
                    ? unit[(iy - footprint.y0) * width + ix - footprint.x0] : 0.0;
            };
            // Profile chi-square over the reference box for a unit model.
            const auto box_chisq = [&](auto model_at) {
                double dot = 0, norm2 = 0;
                for (auto iy = box.y0; iy < box.y1; ++iy) {
                    for (auto ix = box.x0; ix < box.x1; ++ix) {
                        const auto pixel = iy * nx + ix;
                        const double model = model_at(ix, iy);
                        dot += weight[pixel] * model * data[pixel];
                        norm2 += weight[pixel] * model * model;
                    }
                }
                const double a = norm2 > 0 ? std::max(dot / norm2, 0.0) : 0.0;
                double total = 0;
                for (auto iy = box.y0; iy < box.y1; ++iy) {
                    for (auto ix = box.x0; ix < box.x1; ++ix) {
                        const auto pixel = iy * nx + ix;
                        const double error = data[pixel] - a * model_at(ix, iy);
                        total += weight[pixel] * error * error;
                    }
                }
                return std::isfinite(total) ? total : std::numeric_limits<double>::quiet_NaN();
            };
            out(i, 9) = box_chisq(trial_model);
            if (rx == xc && ry == yc) {
                out(i, 10) = out(i, 9);
            } else {
                const auto ref_footprint = forced_box(rx, ry, radius, nx, ny);
                const auto ref_width = ref_footprint.x1 - ref_footprint.x0;
                std::vector<double> ref_unit(ref_width * (ref_footprint.y1 - ref_footprint.y0));
                sample_footprint(rx, ry, ref_footprint, [&](auto ix, auto iy, double value) {
                    ref_unit[(iy - ref_footprint.y0) * ref_width + ix - ref_footprint.x0] = value;
                });
                out(i, 10) = box_chisq([&](py::ssize_t ix, py::ssize_t iy) {
                    return iy >= ref_footprint.y0 && iy < ref_footprint.y1 &&
                           ix >= ref_footprint.x0 && ix < ref_footprint.x1
                        ? ref_unit[(iy - ref_footprint.y0) * ref_width + ix - ref_footprint.x0] : 0.0;
                });
            }
        }
        // The outer astrometry loop consumes dx/dy. This residual still
        // substitutes the new amplitude at the catalog coordinates.
        footprint_values([&](Real& pixel, double model) { pixel -= fitted * model; });
    }
    return py::make_tuple(std::move(residual), std::move(result));
}

py::tuple line_search_costs(
    const DoubleArray& flux,
    const DoubleArray& weight,
    const DoubleArray& start,
    const DoubleArray& midpoint,
    const DoubleArray& end) {
    const auto size = flux.size();
    if (flux.ndim() != 1 || weight.ndim() != 1 || start.ndim() != 1 ||
        midpoint.ndim() != 1 || end.ndim() != 1 || weight.size() != size ||
        start.size() != size || midpoint.size() != size || end.size() != size) {
        throw py::value_error("Line search arrays must have matching one-dimensional shapes");
    }
    const auto* data = flux.data();
    const auto* weights = weight.data();
    const std::array<const double*, 3> models{start.data(), midpoint.data(), end.data()};
    std::array<double, 3> costs{};
    for (py::ssize_t i = 0; i < size; ++i) {
        for (std::size_t step = 0; step < models.size(); ++step) {
            const double residual = data[i] - models[step][i];
            costs[step] += residual * residual * weights[i];
        }
    }
    return py::make_tuple(costs[0], costs[1], costs[2]);
}

double bilinear_sample(
    const double* data,
    py::ssize_t ny,
    py::ssize_t nx,
    py::ssize_t nterms,
    py::ssize_t term,
    double x,
    double y) {
    if (x < 0.0 || x > nx - 1.0 || y < 0.0 || y > ny - 1.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    py::ssize_t x1 = static_cast<py::ssize_t>(std::floor(x));
    py::ssize_t y1 = static_cast<py::ssize_t>(std::floor(y));
    if (x1 == nx - 1) {
        --x1;
    }
    if (y1 == ny - 1) {
        --y1;
    }
    const py::ssize_t x2 = x1 + 1;
    const py::ssize_t y2 = y1 + 1;
    const auto value = [data, nx, nterms, term](
                           py::ssize_t iy, py::ssize_t ix) {
        return data[(iy * nx + ix) * nterms + term];
    };
    return
        (x2 - x) * (y2 - y) * value(y1, x1) +
        (x2 - x) * (y - y1) * value(y2, x1) +
        (x - x1) * (y2 - y) * value(y1, x2) +
        (x - x1) * (y - y1) * value(y2, x2);
}

py::tuple empirical2d(
    const py::array_t<double, py::array::c_style | py::array::forcecast>& x,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& y,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& pars,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& data,
    const py::array_t<long long, py::array::c_style | py::array::forcecast>&
        image_shape,
    int nderiv) {
    if (x.ndim() != 1 || y.ndim() != 1 || x.size() != y.size()) {
        throw py::value_error(
            "x and y must be one-dimensional arrays with equal lengths");
    }
    if (pars.ndim() != 1 || pars.shape(0) < 3) {
        throw py::value_error(
            "Empirical parameters must contain amplitude, x0, y0");
    }
    if (data.ndim() != 2 && data.ndim() != 3) {
        throw py::value_error("Empirical data must be two- or three-dimensional");
    }
    if (nderiv < 0 || nderiv > 3) {
        throw py::value_error("nderiv must be between 0 and 3");
    }
    const py::ssize_t ny = data.shape(0);
    const py::ssize_t nx = data.shape(1);
    const py::ssize_t nterms = data.ndim() == 2 ? 1 : data.shape(2);
    if (ny < 2 || nx < 2 || ny % 2 == 0 || nx % 2 == 0) {
        throw py::value_error(
            "Empirical PSF dimensions must be odd and at least three");
    }
    if (nterms != 1 && nterms != 4) {
        throw py::value_error(
            "Empirical data must contain one or four spatial terms");
    }
    if (nterms == 4 &&
        (image_shape.ndim() != 1 || image_shape.shape(0) < 2 ||
         image_shape.at(0) <= 0 || image_shape.at(1) <= 0)) {
        throw py::value_error(
            "A positive (ny, nx) image_shape is required for four terms");
    }

    const auto xv = x.unchecked<1>();
    const auto yv = y.unchecked<1>();
    const auto pv = pars.unchecked<1>();
    const double* values = static_cast<const double*>(data.data());
    const double amplitude = pv(0);
    const double x0 = pv(1);
    const double y0 = pv(2);
    std::array<double, 4> coefficients{1.0, 0.0, 0.0, 0.0};
    if (nterms == 4) {
        const auto shape = image_shape.unchecked<1>();
        const double relx =
            (x0 - static_cast<long long>(shape(1)) / 2) /
            static_cast<double>(shape(1)) * 2.0;
        const double rely =
            (y0 - static_cast<long long>(shape(0)) / 2) /
            static_cast<double>(shape(0)) * 2.0;
        coefficients = {1.0, relx, rely, relx * rely};
    }

    py::array_t<double> model(x.size());
    py::array_t<double> jacobian(
        {x.size(), static_cast<py::ssize_t>(nderiv)});
    auto model_out = model.mutable_unchecked<1>();
    auto jac_out = jacobian.mutable_unchecked<2>();
    constexpr double offset = 0.01;
    for (py::ssize_t pixel = 0; pixel < x.size(); ++pixel) {
        const double lookup_x = xv(pixel) - x0 + nx / 2;
        const double lookup_y = yv(pixel) - y0 + ny / 2;
        double value = 0.0;
        double x_shifted = 0.0;
        double y_shifted = 0.0;
        for (py::ssize_t term = 0; term < nterms; ++term) {
            const double coefficient = coefficients[term];
            value += coefficient * bilinear_sample(
                values, ny, nx, nterms, term, lookup_x, lookup_y);
            if (nderiv >= 2) {
                x_shifted += coefficient * bilinear_sample(
                    values, ny, nx, nterms, term,
                    lookup_x - offset, lookup_y);
            }
            if (nderiv >= 3) {
                y_shifted += coefficient * bilinear_sample(
                    values, ny, nx, nterms, term,
                    lookup_x, lookup_y - offset);
            }
        }
        model_out(pixel) = amplitude * value;
        if (nderiv >= 1) {
            jac_out(pixel, 0) = value;
        }
        if (nderiv >= 2) {
            jac_out(pixel, 1) =
                amplitude * (x_shifted - value) / offset;
        }
        if (nderiv >= 3) {
            jac_out(pixel, 2) =
                amplitude * (y_shifted - value) / offset;
        }
    }
    return py::make_tuple(std::move(model), std::move(jacobian));
}

}  // namespace

// Evaluate either a shared tensor polynomial or a bank of local affine maps.
static py::array_t<double> project_forced_coordinates(
    py::array_t<double, py::array::c_style | py::array::forcecast> points,
    py::array_t<double, py::array::c_style | py::array::forcecast> coefficients) {
    auto xy = points.unchecked<2>();
    if (xy.shape(1) != 2) {
        throw py::value_error("projection points must have two columns");
    }
    py::array_t<double> result({xy.shape(0), py::ssize_t(2)});
    auto out = result.mutable_unchecked<2>();
    if (coefficients.ndim() == 2) {
        auto affine = coefficients.unchecked<2>();
        if (affine.shape(0) != xy.shape(0) || affine.shape(1) != 8) {
            throw py::value_error("expected eight affine coefficients per point");
        }
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < xy.shape(0); ++i) {
            const double x = xy(i, 0) - affine(i, 0);
            const double y = xy(i, 1) - affine(i, 1);
            for (py::ssize_t k = 0; k < 2; ++k) {
                out(i, k) = affine(i, 2 + k) + x * affine(i, 4 + 2*k)
                            + y * affine(i, 5 + 2*k);
            }
        }
    } else {
        auto poly = coefficients.unchecked<3>();
        if (poly.shape(0) != 2) {
            throw py::value_error("expected two polynomial outputs");
        }
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < xy.shape(0); ++i) {
            for (py::ssize_t k = 0; k < 2; ++k) {
                double value = 0.0;
                for (py::ssize_t j = poly.shape(1); j-- > 0;) {
                    double row = 0.0;
                    for (py::ssize_t l = poly.shape(2); l-- > 0;) {
                        row = row * xy(i, 1) + poly(k, j, l);
                    }
                    value = value * xy(i, 0) + row;
                }
                out(i, k) = value;
            }
        }
    }
    return result;
}

PYBIND11_MODULE(_models_cpp, module) {
    bind_extraction(module);
    module.def("resample_lanczos3", &resample_lanczos3,
               py::arg("data"), py::arg("variance"), py::arg("valid"),
               py::arg("x"), py::arg("y"));
    module.def("accumulate_joint_tile", &accumulate_joint_tile,
               py::arg("numerator"), py::arg("information"), py::arg("x"), py::arg("y"),
               py::arg("sum_numerator").noconvert(), py::arg("sum_information").noconvert(),
               py::arg("coverage").noconvert());
    module.def("joint_pixel_scores", &joint_pixel_scores,
               py::arg("signal"), py::arg("weights"), py::arg("x"), py::arg("y"),
               py::arg("psf_type"), py::arg("shape"), py::arg("radius"),
               py::arg("osamp"), py::arg("flux"), py::arg("visit_scale"),
               py::arg("lookup_data") = DoubleArray(0), py::arg("lookup_image_ny") = 0,
               py::arg("lookup_image_nx") = 0, py::arg("lookup_radius") = 0.,
               py::arg("lookup_fine") = DoubleArray(0), py::arg("core_full") = 0.,
               py::arg("core_outer") = 0.);
    module.def("project_forced_coordinates", &project_forced_coordinates);
    module.def("group_model_jacobian", &group_model_jacobian,
               py::arg("x"), py::arg("y"), py::arg("star_pixels"),
               py::arg("stars"), py::arg("parameters"), py::arg("psf_type"),
               py::arg("shape"), py::arg("radius"), py::arg("osamp"),
               py::arg("return_model"), py::arg("return_jacobian"),
               py::arg("amplitude_design") = false,
               py::arg("centroid_residual") = py::none(),
               py::arg("centroid_free") = py::none());
    module.def("line_search_costs", &line_search_costs);
    module.def("lookup_flux_scale", &lookup_flux_scale,
               py::arg("x"), py::arg("y"), py::arg("analytic_flux"), py::arg("psf_type"),
               py::arg("shape"), py::arg("radius"), py::arg("osamp"),
               py::arg("lookup_data"), py::arg("lookup_image_ny"), py::arg("lookup_image_nx"),
               py::arg("lookup_radius"), py::arg("lookup_fine") = DoubleArray(0),
               py::arg("core_full") = 0., py::arg("core_outer") = 0.);
    module.def("sequential_sweep", &sequential_sweep);
    module.def("sequential_fit", &sequential_fit,
               py::arg("image"), py::arg("mask"), py::arg("image_error"),
               py::arg("order"), py::arg("initial"), py::arg("free"),
               py::arg("lower"), py::arg("upper"), py::arg("psf_type"), py::arg("shape"),
               py::arg("radius"), py::arg("footprint_radius"), py::arg("fitradius"),
               py::arg("osamp"), py::arg("maxiter"), py::arg("tolerance"),
               py::arg("reskyiter"), py::arg("nofreeze"), py::arg("centroid_steps"),
               py::arg("sky_inner"), py::arg("sky_outer"), py::arg("reactivate"),
               py::arg("sky_tolerance"), py::arg("lookup_data") = DoubleArray(0),
               py::arg("lookup_image_ny") = 0, py::arg("lookup_image_nx") = 0,
               py::arg("lookup_radius") = 0., py::arg("lookup_fine") = DoubleArray(0),
               py::arg("core_full") = 0., py::arg("core_outer") = 0.);
    module.attr("fine_core_lookup") = true;
    module.attr("sequential_bilinear_lookup") = true;
    module.def("profile_psf_stars", &profile_psf_stars,
               py::arg("x"), py::arg("y"), py::arg("flux"), py::arg("error"),
               py::arg("offsets"), py::arg("seeds"), py::arg("psf_type"), py::arg("shape"),
               py::arg("radius"), py::arg("osamp"), py::arg("clip"),
               py::arg("derivatives") = false);
    const auto bind_forced = [&](const char* name, auto kernel) {
        module.def(name, kernel, py::arg("image"), py::arg("weights"), py::arg("x"), py::arg("y"),
                   py::arg("amplitude"), py::arg("stars"), py::arg("fit_radius"),
                   py::arg("psf_type"), py::arg("shape"), py::arg("radius"), py::arg("osamp"),
                   py::arg("lookup_data") = DoubleArray(0), py::arg("lookup_image_ny") = 0,
                   py::arg("lookup_image_nx") = 0, py::arg("lookup_radius") = 0.,
                   py::arg("old_positions") = DoubleArray(0), py::arg("lookup_fine") = DoubleArray(0),
                   py::arg("core_full") = 0., py::arg("core_outer") = 0.,
                   py::arg("reference_x") = DoubleArray(0), py::arg("reference_y") = DoubleArray(0));
    };
    bind_forced("forced_amplitudes_f32", &forced_amplitudes<float>);
    bind_forced("forced_amplitudes_f64", &forced_amplitudes<double>);
    bind_forced("forced_recenter_f32", &forced_amplitudes<float, true>);
    bind_forced("forced_recenter_f64", &forced_amplitudes<double, true>);
    bind_forced("forced_recenter_raw_f32", &forced_amplitudes<float, true, true>);
    bind_forced("forced_recenter_raw_f64", &forced_amplitudes<double, true, true>);
    module.attr("forced_bilinear_lookup") = true;
    module.doc() = "Native analytic model kernels for Prometheus";
    module.def(
        "gaussian2d",
        &gaussian2d,
        py::arg("x"),
        py::arg("y"),
        py::arg("pars"),
        py::arg("nderiv") = 0,
        py::arg("osamp") = 1,
        "Evaluate an integrated Gaussian and its analytic Jacobian.");
    module.def("gaussian2d_flux", &gaussian2d_flux, py::arg("pars"));
    module.def("gaussian2d_fwhm", &gaussian2d_fwhm, py::arg("pars"));
    module.def(
        "moffat2d",
        &moffat2d,
        py::arg("x"),
        py::arg("y"),
        py::arg("pars"),
        py::arg("nderiv") = 0,
        py::arg("osamp") = 1);
    module.def("moffat2d_flux", &moffat2d_flux, py::arg("pars"));
    module.def("moffat2d_fwhm", &moffat2d_fwhm, py::arg("pars"));
    module.def(
        "penny2d",
        &penny2d,
        py::arg("x"),
        py::arg("y"),
        py::arg("pars"),
        py::arg("nderiv") = 0,
        py::arg("osamp") = 1);
    module.def("penny2d_flux", &penny2d_flux, py::arg("pars"));
    module.def("penny2d_fwhm", &penny2d_fwhm, py::arg("pars"));
    module.def(
        "gausspow2d",
        &gausspow2d,
        py::arg("x"),
        py::arg("y"),
        py::arg("pars"),
        py::arg("nderiv") = 0,
        py::arg("osamp") = 1);
    module.def("gausspow2d_flux", &gausspow2d_flux, py::arg("pars"));
    module.def("gausspow2d_fwhm", &gausspow2d_fwhm, py::arg("pars"));
    module.def(
        "sersic2d",
        &sersic2d,
        py::arg("x"),
        py::arg("y"),
        py::arg("pars"),
        py::arg("nderiv") = 0,
        py::arg("osamp") = 1);
    module.def("sersic2d_flux", &sersic2d_flux, py::arg("pars"));
    module.def("sersic2d_fwhm", &sersic2d_fwhm, py::arg("pars"));
    module.def(
        "gaussian2d_sigtheta2abc",
        &gaussian2d_sigtheta2abc,
        py::arg("xsigma"),
        py::arg("ysigma"),
        py::arg("theta"));
    module.def(
        "gaussian2d_abc2sigtheta",
        &gaussian2d_abc2sigtheta,
        py::arg("a"),
        py::arg("b"),
        py::arg("c"));
    module.def(
        "model2d",
        &model2d,
        py::arg("x"),
        py::arg("y"),
        py::arg("psf_type"),
        py::arg("pars"),
        py::arg("nderiv") = 0,
        py::arg("osamp") = 1);
    module.def(
        "empirical2d",
        &empirical2d,
        py::arg("x"),
        py::arg("y"),
        py::arg("pars"),
        py::arg("data"),
        py::arg("image_shape"),
        py::arg("nderiv") = 0);
}
