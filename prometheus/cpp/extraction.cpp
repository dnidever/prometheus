#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <pybind11/numpy.h>

namespace py = pybind11;

namespace {
using Index = py::ssize_t;
using FloatImage = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Mask = py::array_t<bool, py::array::c_style | py::array::forcecast>;

template <class T>
bool image_shape(const T& array, Index ny, Index nx) {
    return array.ndim() == 2 && array.shape(0) == ny && array.shape(1) == nx;
}

const bool* mask_data(const Mask& mask, Index ny, Index nx) {
    if (mask.size() == 0) {
        return nullptr;
    }
    if (!image_shape(mask, ny, nx)) {
        throw py::value_error("Mask shape must match the image");
    }
    return mask.data();
}

float median(std::vector<float>& values) {
    const auto mid = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), mid, values.end());
    if (values.size() % 2) {
        return *mid;
    }
    return 0.5f * (*mid + *std::max_element(values.begin(), mid));
}

struct Interpolation {
    Index left;
    Index right;
    double fraction;
};

std::vector<Interpolation> interpolation(Index length, Index box, Index count) {
    std::vector<double> centers(count);
    for (Index i = 0; i < count; ++i) {
        centers[i] = (i * box + std::min((i + 1) * box, length) - 1) * 0.5;
    }
    std::vector<Interpolation> result(length, {0, 0, 0.0});
    if (count > 1) {
        Index right = 1;
        for (Index p = 0; p < length; ++p) {
            while (right < count - 1 && p > centers[right]) {
                ++right;
            }
            const Index left = right - 1;
            result[p] = {left, right, (p - centers[left]) / (centers[right] - centers[left])};
        }
    }
    return result;
}

FloatImage background(const FloatImage& data, const Mask& mask, Index bx, Index by) {
    if (data.ndim() != 2 || data.size() == 0 || bx <= 0 || by <= 0) {
        throw py::value_error("Background requires a nonempty image and positive mesh sizes");
    }
    const Index ny = data.shape(0), nx = data.shape(1);
    const auto* excluded = mask_data(mask, ny, nx);
    bx = std::min(bx, nx);
    by = std::min(by, ny);
    const Index mx = (nx - 1) / bx + 1, my = (ny - 1) / by + 1;
    const auto xi = interpolation(nx, bx, mx), yi = interpolation(ny, by, my);
    FloatImage result({ny, nx});
    const auto* pixels = data.data();
    auto* out = result.mutable_data();

    py::gil_scoped_release release;
    std::vector<float> mesh(mx * my, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> samples, deviations, valid;
    samples.reserve(bx * by);
    deviations.reserve(bx * by);
    for (Index j = 0; j < my; ++j) {
        for (Index i = 0; i < mx; ++i) {
            const Index x0 = i * bx, x1 = std::min(x0 + bx, nx);
            const Index y0 = j * by, y1 = std::min(y0 + by, ny);
            samples.clear();
            // Sample the mesh on a staggered grid. Small or heavily masked
            // meshes use all their pixels.
            const Index stride = (x1 - x0 >= 32 && y1 - y0 >= 32) ? 2 : 1;
            const auto collect = [&](Index step) {
                for (Index y = y0; y < y1; y += step) {
                    for (Index x = x0 + ((y - y0) / step) % step; x < x1; x += step) {
                        const Index p = y * nx + x;
                        if ((!excluded || !excluded[p]) && std::isfinite(pixels[p])) {
                            samples.push_back(pixels[p]);
                        }
                    }
                }
            };
            collect(stride);
            if (stride > 1 && samples.size() < 16) {
                samples.clear();
                collect(1);
            }
            if (samples.empty()) {
                continue;
            }
            const float center = median(samples);
            deviations.clear();
            for (float sample : samples) {
                deviations.push_back(std::abs(sample - center));
            }
            const float clip = 3.0f * 1.4826f * median(deviations);
            double sum = 0.0;
            std::size_t n = 0;
            for (float sample : samples) {
                if (std::abs(sample - center) <= clip) {
                    sum += sample;
                    ++n;
                }
            }
            const float value = n ? static_cast<float>(sum / n) : center;
            mesh[j * mx + i] = value;
            valid.push_back(value);
        }
    }
    const float fallback = valid.empty() ? std::numeric_limits<float>::quiet_NaN() : median(valid);
    for (float& value : mesh) {
        if (!std::isfinite(value)) {
            value = fallback;
        }
    }
    const auto lerp = [](double a, double b, double t) { return a + t * (b - a); };
    for (Index y = 0; y < ny; ++y) {
        const auto [yl, yr, dy] = yi[y];
        for (Index x = 0; x < nx; ++x) {
            const auto [xl, xr, dx] = xi[x];
            out[y * nx + x] = lerp(lerp(mesh[yl * mx + xl], mesh[yl * mx + xr], dx),
                                  lerp(mesh[yr * mx + xl], mesh[yr * mx + xr], dx), dy);
        }
    }
    return result;
}

void filter_image(const std::vector<float>& values, const std::vector<std::uint8_t>& valid,
                  float* filtered, Index ny, Index nx, const FloatImage& kernel) {
    const auto* weights = kernel.data();
    if (kernel.ndim() == 1) {
        const Index radius = kernel.size() / 2;
        std::vector<float> horizontal(ny * nx), normal(ny * nx);
        for (Index y = 0; y < ny; ++y) {
            for (Index x = 0; x < nx; ++x) {
                float sum = 0, norm = 0;
                for (Index dx = std::max(-radius, -x); dx <= std::min(radius, nx - x - 1); ++dx) {
                    const Index p = y * nx + x + dx;
                    if (valid[p]) {
                        sum += values[p] * weights[dx + radius];
                        norm += weights[dx + radius];
                    }
                }
                horizontal[y * nx + x] = sum;
                normal[y * nx + x] = norm;
            }
        }
        for (Index y = 0; y < ny; ++y) {
            for (Index x = 0; x < nx; ++x) {
                float sum = 0, norm = 0;
                for (Index dy = std::max(-radius, -y); dy <= std::min(radius, ny - y - 1); ++dy) {
                    const Index p = (y + dy) * nx + x;
                    sum += horizontal[p] * weights[dy + radius];
                    norm += normal[p] * weights[dy + radius];
                }
                filtered[y * nx + x] = norm > 0 ? sum / norm : 0;
            }
        }
        return;
    }

    const Index ry = kernel.shape(0) / 2, rx = kernel.shape(1) / 2;
    for (Index y = 0; y < ny; ++y) {
        for (Index x = 0; x < nx; ++x) {
            float sum = 0, norm = 0;
            for (Index dy = std::max(-ry, -y); dy <= std::min(ry, ny - y - 1); ++dy) {
                for (Index dx = std::max(-rx, -x); dx <= std::min(rx, nx - x - 1); ++dx) {
                    const Index p = (y + dy) * nx + x + dx;
                    if (valid[p]) {
                        const float w = weights[(dy + ry) * kernel.shape(1) + dx + rx];
                        sum += values[p] * w;
                        norm += w;
                    }
                }
            }
            filtered[y * nx + x] = norm > 0 ? sum / norm : 0;
        }
    }
}

using Source = std::array<double, 18>;

py::tuple detect(const FloatImage& data, const FloatImage& sky, const FloatImage& error,
                 const Mask& mask, const FloatImage& kernel, double nsigma, Index minarea,
                 bool segmentation) {
    if (data.ndim() != 2 || data.size() == 0 || !std::isfinite(nsigma) ||
        nsigma <= 0 || minarea < 1 || (kernel.ndim() != 1 && kernel.ndim() != 2) ||
        kernel.size() == 0 || kernel.shape(0) % 2 == 0 ||
        (kernel.ndim() == 2 && kernel.shape(1) % 2 == 0)) {
        throw py::value_error("Invalid source detection arguments");
    }
    const Index ny = data.shape(0), nx = data.shape(1), size = data.size();
    if (!image_shape(sky, ny, nx) || !image_shape(error, ny, nx)) {
        throw py::value_error("Background and uncertainty shapes must match the image");
    }
    const auto* excluded = mask_data(mask, ny, nx);
    const auto* pixels = data.data();
    const auto* background = sky.data();
    const auto* sigma = error.data();
    py::array_t<std::int32_t> labels({segmentation ? ny : 0, nx});
    auto* label = labels.mutable_data();
    std::vector<Source> sources;
    {
        py::gil_scoped_release release;
        std::vector<float> values(size), filtered(size);
        std::vector<std::uint8_t> selected(size);
        for (Index p = 0; p < size; ++p) {
            values[p] = pixels[p] - background[p];
            selected[p] = (!excluded || !excluded[p]) && std::isfinite(values[p]) &&
                          std::isfinite(sigma[p]) && sigma[p] > 0;
        }
        if (kernel.size() == 1 && *kernel.data() > 0) {
            filtered = values;
        } else {
            filter_image(values, selected, filtered.data(), ny, nx, kernel);
        }
        for (Index p = 0; p < size; ++p) {
            selected[p] = selected[p] && filtered[p] > nsigma * sigma[p];
        }
        if (segmentation) {
            std::fill_n(label, size, 0);
        }

        std::vector<Index> component;
        for (Index start = 0; start < size; ++start) {
            if (!selected[start]) {
                continue;
            }
            component.clear();
            component.push_back(start);
            selected[start] = 0;
            for (std::size_t i = 0; i < component.size(); ++i) {
                const Index p = component[i], x = p % nx, y = p / nx;
                for (Index yy = std::max<Index>(0, y - 1); yy <= std::min(ny - 1, y + 1); ++yy) {
                    for (Index xx = std::max<Index>(0, x - 1); xx <= std::min(nx - 1, x + 1); ++xx) {
                        const Index q = yy * nx + xx;
                        if (selected[q]) {
                            selected[q] = 0;
                            component.push_back(q);
                        }
                    }
                }
            }
            if (component.size() < static_cast<std::size_t>(minarea)) {
                continue;
            }
            double sum = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, flux = 0, cflux = 0;
            Index xmin = nx, xmax = 0, ymin = ny, ymax = 0, peak = start;
            for (Index p : component) {
                const Index x = p % nx, y = p / nx;
                const double w = filtered[p];
                sum += w;
                sx += w * x;
                sy += w * y;
                sxx += w * x * x;
                syy += w * y * y;
                sxy += w * x * y;
                flux += values[p];
                cflux += filtered[p];
                if (values[p] > values[peak]) {
                    peak = p;
                }
                xmin = std::min(xmin, x);
                xmax = std::max(xmax, x);
                ymin = std::min(ymin, y);
                ymax = std::max(ymax, y);
                if (segmentation) {
                    label[p] = static_cast<std::int32_t>(sources.size() + 1);
                }
            }
            const double x = sx / sum, y = sy / sum;
            const double xx = sxx / sum - x * x, yy = syy / sum - y * y, xy = sxy / sum - x * y;
            const double delta = std::hypot(xx - yy, 2 * xy);
            const double a = std::sqrt(std::max((xx + yy + delta) / 2, 1.0 / 12));
            const double b = std::sqrt(std::max((xx + yy - delta) / 2, 1.0 / 12));
            const double theta = 0.5 * std::atan2(2 * xy, xx - yy);
            const double flags = (xmin == 0 || xmax == nx - 1 || ymin == 0 || ymax == ny - 1) ? 8 : 0;
            sources.push_back({x, y, a, b, theta, flux, cflux, static_cast<double>(component.size()),
                               static_cast<double>(xmin), static_cast<double>(xmax),
                               static_cast<double>(ymin), static_cast<double>(ymax), flags,
                               values[peak], static_cast<double>(peak % nx), static_cast<double>(peak / nx),
                               nsigma * sigma[peak], std::sqrt(a*b) * 2.35});
        }
    }
    py::array_t<double> catalog({static_cast<Index>(sources.size()), Index{18}});
    auto* out = catalog.mutable_data();
    for (const auto& source : sources) {
        out = std::copy(source.begin(), source.end(), out);
    }
    return py::make_tuple(std::move(catalog), std::move(labels));
}
}  // namespace

void bind_extraction(py::module_& module) {
    module.def("estimate_background", &background);
    module.def("detect_sources", &detect);
}
