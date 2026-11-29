#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

void bind_extraction(py::module_& module);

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
    double scale = 0.0;
    for (int i = 0; i < count; ++i) {
        scale = std::max(scale, normal[i][i]);
    }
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
    return true;
}

using LocalVector = std::array<double, 4>;

py::tuple profile_psf_stars(
    const DoubleArray& x, const DoubleArray& y, const DoubleArray& flux,
    const DoubleArray& error, const IndexArray& offsets, const DoubleArray& seeds,
    int psf_type, const DoubleArray& shape, double radius, int osamp, double clip) {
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
                    std::array<double, 4> values{};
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
                                                 values[3] * norm / err, 1.0 / err});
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
                evaluate_pixels(current, 3, [&](auto, double z, const LocalVector& jac) {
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
                    evaluate_pixels(trial, 0, [&](auto, double z, const auto&) { trial_cost += loss(z); });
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
            evaluate_pixels(current, 0, [&](auto j, double z, const auto&) { out[j] = z; });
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
    return py::make_tuple(std::move(residual), std::move(fitted));
}

py::object sequential_sweep(
    const DoubleArray& x, const DoubleArray& y,
    const py::sequence& footprints, const py::sequence& fit_pixels,
    const IndexArray& order, const DoubleArray& parameters,
    const DoubleArray& residual, const DoubleArray& weights,
    const BoolArray& free, const DoubleArray& lower, const DoubleArray& upper,
    int psf_type, const DoubleArray& shape, double radius, int osamp) {
    const auto nstars = static_cast<py::ssize_t>(footprints.size());
    const auto npars = 3 * nstars + 1;
    const auto npix = x.size();
    const auto vector_size = [](const auto& array, py::ssize_t size) {
        return array.ndim() == 1 && array.size() == size;
    };
    if (!vector_size(x, npix) || !vector_size(y, npix) ||
        !vector_size(residual, npix) || !vector_size(weights, npix) ||
        !vector_size(parameters, npars) || !vector_size(free, npars) ||
        !vector_size(lower, npars) || !vector_size(upper, npars) ||
        !vector_size(order, nstars) || fit_pixels.size() != footprints.size() ||
        shape.ndim() != 1 || psf_type < 1 || psf_type > 5 ||
        (osamp != 1 && osamp != 4)) {
        throw py::value_error("Invalid sequential fitting arguments");
    }

    // Work on copies so that a failed local solve leaves the whole sweep
    // available to the Python fallback with its original inputs.
    DoubleArray next_parameters(npars, parameters.data());
    DoubleArray next_residual(npix, residual.data());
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
        std::array<int, 3> active{};
        int count = 0;
        for (int j = 0; j < 3; ++j) {
            if (*free.data(column + j)) {
                active[count++] = j;
            }
        }
        const auto pixels = py::cast<IndexArray>(fit_pixels[star]);
        const auto footprint = py::cast<IndexArray>(footprints[star]);
        if (pixels.ndim() != 1 || footprint.ndim() != 1) {
            throw py::value_error("Sequential pixel indices must be one-dimensional");
        }
        if (count == 0 || pixels.size() == 0) {
            continue;
        }

        const StarVector old{pars[column], pars[column + 1], pars[column + 2]};
        const StarVector limits{std::max(std::abs(old[0]) * 0.25, 1.0), 0.2, 0.2};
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
                const double px = *x.data(pixel), py = *y.data(pixel);
                std::array<double, 4> values{};
                for (int iy = 0; iy < osamp; ++iy) {
                    const double dy = (iy + 0.5) / osamp - 0.5;
                    for (int ix = 0; ix < osamp; ++ix) {
                        const double dx = (ix + 0.5) / osamp - 0.5;
                        evaluate(px + dx, py + dy, p, derivatives, values.data());
                    }
                }
                const double dx = px - trial[1], dy = py - trial[2];
                if (std::sqrt(dx * dx + dy * dy) > radius) {
                    values[0] = 0.0;
                }
                for (auto& value : values) {
                    value *= norm;
                }
                return values;
            };
            const auto previous = profile(old);
            StarMatrix normal{};
            StarVector rhs{}, step{};
            std::vector<double> target(pixels.size());
            double start_cost = 0.0;
            for (py::ssize_t j = 0; j < pixels.size(); ++j) {
                const auto pixel = *pixels.data(j);
                const auto values = sample(pixel, previous, old, 3);
                const double weight = *weights.data(pixel);
                const double error = resid[pixel];
                target[j] = error + values[0];
                start_cost += weight * error * error;
                for (int a = 0; a < count; ++a) {
                    const double weighted_derivative = weight * values[active[a] + 1];
                    rhs[a] += weighted_derivative * error;
                    for (int b = 0; b <= a; ++b) {
                        normal[a][b] += weighted_derivative * values[active[b] + 1];
                    }
                }
            }
            if (!solve_star_step(normal, rhs, count, step)) {
                return false;
            }
            StarVector best = old;
            double best_cost = start_cost;
            const auto try_step = [&](double fraction) {
                StarVector trial = old;
                for (int a = 0; a < count; ++a) {
                    const int j = active[a];
                    const double delta = std::clamp(fraction * step[a], -limits[j], limits[j]);
                    trial[j] = std::min(std::max(old[j] + delta, *lower.data(column + j)),
                                        *upper.data(column + j));
                }
                const auto proposed = profile(trial);
                double cost = 0.0;
                for (py::ssize_t j = 0; j < pixels.size(); ++j) {
                    const auto pixel = *pixels.data(j);
                    const double error = target[j] - sample(pixel, proposed, trial, 0)[0];
                    cost += *weights.data(pixel) * error * error;
                }
                if (cost < best_cost) {
                    best_cost = cost;
                    best = trial;
                }
                return cost;
            };
            const double midpoint = try_step(0.5) - start_cost;
            const double endpoint = try_step(1.0) - start_cost;
            const double alpha = (endpoint - 4 * midpoint) / (4 * (endpoint - 2 * midpoint));
            if (alpha > 0 && alpha < 1) {
                try_step(alpha);
            }
            if (best != old) {
                const auto proposed = profile(best);
                for (py::ssize_t j = 0; j < footprint.size(); ++j) {
                    const auto pixel = *footprint.data(j);
                    const double before = sample(pixel, previous, old, 0)[0];
                    resid[pixel] += before - sample(pixel, proposed, best, 0)[0];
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
        switch (psf_type) {
            case 1: solved = update(parse_gaussian_parameters, evaluate_gaussian_sample); break;
            case 2: solved = update(parse_moffat_parameters, evaluate_moffat_sample); break;
            case 3: solved = update(parse_penny_parameters, evaluate_penny_sample); break;
            case 4: solved = update(parse_gausspow_parameters, evaluate_gausspow_sample); break;
            case 5: solved = update(parse_sersic_parameters, evaluate_sersic_sample); break;
        }
        if (!solved) {
            return py::none();
        }
    }
    return py::make_tuple(std::move(next_parameters), std::move(next_residual), largest_change);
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

template <class Real, class Parse, class Evaluate>
bool forced_centroid_step(
    const PixelBox& fit, py::ssize_t nx, const Real* data, const double* weights,
    DoubleArray& parameters, double old_amp, double xc, double yc, double radius,
    int osamp, Parse parse, Evaluate evaluate,
    double& amplitude, double& dx, double& dy, double& variance_factor) {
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
                const auto pixel = iy * nx + ix;
                consume(data[pixel] - values[0] * norm - trial[3], weights[pixel],
                        LocalVector{values[1]*norm, values[2]*norm, values[3]*norm, 1});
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
            rhs[a] += weighted * residual * w;
            for (int b = 0; b <= a; ++b) {
                covariance_normal[a][b] += weighted * jac[b];
                weighted_normal[a][b] += weighted * jac[b] * w;
            }
        }
    });
    // The existing QR path scales both the Jacobian and residual by w.
    // Its uncertainty calculation uses a separate, singly weighted Hessian.
    if (!solve_star_step(weighted_normal, rhs, 4, step) ||
        !solve_star_step(covariance_normal, LocalVector{1, 0, 0, 0}, 4, inverse_column)) {
        return false;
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
    return true;
}

template <typename Real, bool Recenter = false>
py::object forced_amplitudes(
    const py::array_t<Real, py::array::c_style | py::array::forcecast>& image,
    const DoubleArray& weights, const DoubleArray& x, const DoubleArray& y,
    const DoubleArray& amplitude, const IndexArray& stars, double fit_radius,
    int psf_type, const DoubleArray& shape, double radius, int osamp) {
    if (image.ndim() != 2 || weights.ndim() != 2 ||
        weights.shape(0) != image.shape(0) || weights.shape(1) != image.shape(1) ||
        x.ndim() != 1 || y.ndim() != 1 || amplitude.ndim() != 1 || stars.ndim() != 1 ||
        x.size() != y.size() || x.size() != amplitude.size() || shape.ndim() != 1 ||
        psf_type < 1 || psf_type > 5 || (osamp != 1 && osamp != 4) ||
        !std::isfinite(radius) || radius < 0 || !std::isfinite(fit_radius) || fit_radius < 0) {
        throw py::value_error("Invalid forced amplitude fitting arguments");
    }
    const auto ny = image.shape(0), nx = image.shape(1);
    // Keep the original image intact if any source needs the Python fallback.
    py::array_t<Real> residual({ny, nx}, image.data());
    DoubleArray result({stars.size(), Recenter ? py::ssize_t{6} : py::ssize_t{4}});
    auto out = result.mutable_unchecked<2>();
    auto* data = residual.mutable_data();
    const auto* weight = weights.data();
    const double norm = 1.0 / (osamp * osamp);
    DoubleArray parameters(3 + shape.size());
    *parameters.mutable_data() = 1.0;
    std::copy_n(shape.data(), shape.size(), parameters.mutable_data() + 3);
    std::vector<double> unit;
    for (py::ssize_t i = 0; i < stars.size(); ++i) {
        const auto star = *stars.data(i);
        if (star < 0 || star >= x.size()) {
            throw py::value_error("Forced source index is out of range");
        }
        const double xc = *x.data(star), yc = *y.data(star), old_amp = *amplitude.data(star);
        if (!(xc >= 0 && xc < nx && yc >= 0 && yc < ny) || !std::isfinite(old_amp) || old_amp < 0) {
            return py::none();
        }
        *parameters.mutable_data() = 1.0;
        *parameters.mutable_data(1) = xc;
        *parameters.mutable_data(2) = yc;

        const auto footprint = forced_box(xc, yc, radius, nx, ny);
        const auto fit = forced_box(xc, yc, fit_radius, nx, ny);
        const auto width = footprint.x1 - footprint.x0;
        const auto npix = (fit.x1 - fit.x0) * (fit.y1 - fit.y0);
        if (npix <= (Recenter ? 4 : 1) ||
            (Recenter && (fit.x1 - fit.x0 < 2 || fit.y1 - fit.y0 < 2))) {
            return py::none();
        }
        unit.resize(width * (footprint.y1 - footprint.y0));
        const auto sample_footprint = [&](const auto& profile, auto evaluate) {
            for (auto iy = footprint.y0; iy < footprint.y1; ++iy) {
                for (auto ix = footprint.x0; ix < footprint.x1; ++ix) {
                    const double dx = ix - xc, dy = iy - yc;
                    std::array<double, 1> value{};
                    if (std::sqrt(dx * dx + dy * dy) <= radius) {
                        for (int sy = 0; sy < osamp; ++sy) {
                            for (int sx = 0; sx < osamp; ++sx) {
                                evaluate(ix + (sx + 0.5) / osamp - 0.5,
                                         iy + (sy + 0.5) / osamp - 0.5,
                                         profile, 0, value.data());
                            }
                        }
                    }
                    unit[(iy - footprint.y0) * width + ix - footprint.x0] = value[0] * norm;
                }
            }
        };
        switch (psf_type) {
            case 1: sample_footprint(parse_gaussian_parameters(parameters), evaluate_gaussian_sample); break;
            case 2: sample_footprint(parse_moffat_parameters(parameters), evaluate_moffat_sample); break;
            case 3: sample_footprint(parse_penny_parameters(parameters), evaluate_penny_sample); break;
            case 4: sample_footprint(parse_gausspow_parameters(parameters), evaluate_gausspow_sample); break;
            case 5: sample_footprint(parse_sersic_parameters(parameters), evaluate_sersic_sample); break;
        }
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
        if constexpr (Recenter) {
            const auto solve = [&](auto parse, auto evaluate) {
                return forced_centroid_step(fit, nx, data, weight, parameters,
                                            old_amp, xc, yc, radius, osamp, parse, evaluate,
                                            fitted, dx, dy, variance_factor);
            };
            bool solved = false;
            switch (psf_type) {
                case 1: solved = solve(parse_gaussian_parameters, evaluate_gaussian_sample); break;
                case 2: solved = solve(parse_moffat_parameters, evaluate_moffat_sample); break;
                case 3: solved = solve(parse_penny_parameters, evaluate_penny_sample); break;
                case 4: solved = solve(parse_gausspow_parameters, evaluate_gausspow_sample); break;
                case 5: solved = solve(parse_sersic_parameters, evaluate_sersic_sample); break;
            }
            if (!solved) {
                return py::none();
            }
        } else {
            // The fixed-position NNLS problem has one unweighted column.
            double dot = 0, norm2 = 0;
            fit_values([&](double model, double pixel, double) {
                dot += model * pixel;
                norm2 += model * model;
            });
            if (!(norm2 > 0) || !std::isfinite(dot)) {
                return py::none();
            }
            fitted = std::max(dot / norm2, 0.0);
        }
        double chisq = 0.0, hessian = 0.0;
        fit_values([&](double model, double pixel, double wt) {
            const double error = pixel - fitted * model;
            chisq += wt * error * error;
            hessian += wt * model * model;
        });
        if (!(hessian > 0) || !std::isfinite(chisq)) {
            return py::none();
        }
        out(i, 0) = fitted;
        out(i, 1) = Recenter ? std::sqrt(chisq / (npix - 4) * variance_factor)
                            : std::sqrt(chisq / (npix - 1) / hessian);
        out(i, 2) = chisq / npix;
        out(i, 3) = npix;
        if constexpr (Recenter) {
            out(i, 4) = dx;
            out(i, 5) = dy;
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

PYBIND11_MODULE(_models_cpp, module) {
    bind_extraction(module);
    module.def("group_model_jacobian", &group_model_jacobian,
               py::arg("x"), py::arg("y"), py::arg("star_pixels"),
               py::arg("stars"), py::arg("parameters"), py::arg("psf_type"),
               py::arg("shape"), py::arg("radius"), py::arg("osamp"),
               py::arg("return_model"), py::arg("return_jacobian"),
               py::arg("amplitude_design") = false,
               py::arg("centroid_residual") = py::none(),
               py::arg("centroid_free") = py::none());
    module.def("line_search_costs", &line_search_costs);
    module.def("sequential_sweep", &sequential_sweep);
    module.def("profile_psf_stars", &profile_psf_stars);
    module.def("forced_amplitudes_f32", &forced_amplitudes<float>);
    module.def("forced_amplitudes_f64", &forced_amplitudes<double>);
    module.def("forced_recenter_f32", &forced_amplitudes<float, true>);
    module.def("forced_recenter_f64", &forced_amplitudes<double, true>);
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
