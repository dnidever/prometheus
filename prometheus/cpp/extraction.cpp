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

template <class T>
T median(std::vector<T>& values) {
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

struct Basin {
    Index peak;
    Index parent;
    double flux = 0;
    std::size_t area = 0;
};

std::vector<std::vector<Index>> split_component(
    std::vector<Index>& pixels, std::vector<Index>& membership,
    const std::vector<float>& filtered, const float* error, Index nx, Index ny,
    Index minarea, double prominence, double contrast) {
    std::sort(pixels.begin(), pixels.end(), [&](Index a, Index b) {
        return filtered[a] == filtered[b] ? a < b : filtered[a] > filtered[b];
    });
    std::vector<Basin> basins;
    const auto root = [&](Index a) {
        while (basins[a].parent != a) {
            basins[a].parent = basins[basins[a].parent].parent;
            a = basins[a].parent;
        }
        return a;
    };
    for (Index p : pixels) {
        std::array<Index, 8> neighbors{};
        int count = 0;
        const Index x = p % nx, y = p / nx;
        Index strongest = -1;
        for (Index yy = std::max<Index>(0, y - 1); yy <= std::min(ny - 1, y + 1); ++yy) {
            for (Index xx = std::max<Index>(0, x - 1); xx <= std::min(nx - 1, x + 1); ++xx) {
                const Index q = yy * nx + xx;
                if (membership[q] >= 0) {
                    const Index neighbor = root(membership[q]);
                    neighbors[count++] = neighbor;
                    // Basin IDs follow peak height, with stable pixel-order ties.
                    if (strongest < 0 || neighbor < strongest) {
                        strongest = neighbor;
                    }
                }
            }
        }
        if (strongest < 0) {
            strongest = basins.size();
            basins.push_back({p, strongest});
        } else {
            for (int i = 0; i < count; ++i) {
                const Index other = root(neighbors[i]);
                if (other != strongest) {
                    const Index peak = basins[other].peak;
                    if (filtered[peak] - filtered[p] < prominence * error[peak]) {
                        basins[other].parent = strongest;
                    }
                }
            }
        }
        membership[p] = strongest;
    }
    double total = 0;
    for (Index p : pixels) {
        auto& basin = basins[root(membership[p])];
        basin.flux += filtered[p];
        ++basin.area;
        total += filtered[p];
    }
    const auto qualified = [&](Index i) {
        return basins[i].area >= static_cast<std::size_t>(minarea) &&
               basins[i].flux >= contrast * total;
    };
    Index primary = 0;
    for (Index i = 0; i < static_cast<Index>(basins.size()); ++i) {
        if (basins[i].parent == i && qualified(i)) {
            primary = i;
            break;
        }
    }
    for (Index i = 0; i < static_cast<Index>(basins.size()); ++i) {
        if (i != primary && basins[i].parent == i && !qualified(i)) {
            basins[i].parent = primary;
        }
    }
    std::vector<std::vector<Index>> groups(basins.size());
    for (Index p : pixels) {
        groups[root(membership[p])].push_back(p);
        membership[p] = -1;
    }
    groups.erase(std::remove_if(groups.begin(), groups.end(),
                               [](const auto& group) { return group.empty(); }), groups.end());
    return groups;
}

using Source = std::array<double, 18>;

std::vector<float> calibrated_filtered_error(const std::vector<float>& filtered,
                                             const std::vector<std::uint8_t>& valid,
                                             const float* error, Index ny, Index nx) {
    constexpr Index box = 128;
    const Index mx = (nx - 1) / box + 1, my = (ny - 1) / box + 1;
    std::vector<float> scales(mx * my, 0), valid_scales, samples;
    for (Index iy = 0; iy < my; ++iy) {
        for (Index ix = 0; ix < mx; ++ix) {
            samples.clear();
            for (Index y = iy * box; y < std::min((iy + 1) * box, ny); y += 3) {
                for (Index x = ix * box; x < std::min((ix + 1) * box, nx); x += 3) {
                    const Index p = y * nx + x;
                    if (valid[p]) {
                        const float sample = filtered[p] / error[p];
                        if (std::isfinite(sample)) {
                            samples.push_back(sample);
                        }
                    }
                }
            }
            if (samples.size() >= 24) {
                const float center = median(samples);
                for (auto& value : samples) {
                    value = std::abs(value - center);
                }
                const float scale = 1.4826f * median(samples);
                if (scale > 0 && std::isfinite(scale)) {
                    scales[iy * mx + ix] = scale;
                    valid_scales.push_back(scale);
                }
            }
        }
    }
    const float fallback = valid_scales.empty() ? 1.0f : median(valid_scales);
    for (auto& scale : scales) {
        if (!(scale > 0)) {
            scale = fallback;
        }
    }
    const auto xi = interpolation(nx, box, mx);
    const auto yi = interpolation(ny, box, my);
    std::vector<float> calibrated(nx * ny);
    for (Index y = 0; y < ny; ++y) {
        const auto [y0, y1, fy] = yi[y];
        for (Index x = 0; x < nx; ++x) {
            const auto [x0, x1, fx] = xi[x];
            const double top = (1 - fx) * scales[y0 * mx + x0] + fx * scales[y0 * mx + x1];
            const double bottom = (1 - fx) * scales[y1 * mx + x0] + fx * scales[y1 * mx + x1];
            const Index p = y * nx + x;
            calibrated[p] = error[p] * ((1 - fy) * top + fy * bottom);
        }
    }
    return calibrated;
}

py::tuple detect(const FloatImage& data, const FloatImage& sky, const FloatImage& error,
                 const Mask& mask, const FloatImage& kernel, double nsigma, Index minarea,
                 bool segmentation, bool deblend, double prominence, double contrast,
                 bool filtered_noise) {
    if (data.ndim() != 2 || data.size() == 0 || !std::isfinite(nsigma) ||
        nsigma <= 0 || minarea < 1 || !std::isfinite(prominence) || prominence <= 0 ||
        !std::isfinite(contrast) || contrast < 0 || contrast > 1 || (kernel.ndim() != 1 && kernel.ndim() != 2) ||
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
        std::vector<float> calibrated;
        if (filtered_noise) {
            calibrated = calibrated_filtered_error(filtered, selected, sigma, ny, nx);
        }
        const auto* detection_sigma = calibrated.empty() ? sigma : calibrated.data();
        for (Index p = 0; p < size; ++p) {
            selected[p] = selected[p] && filtered[p] > nsigma * detection_sigma[p];
        }
        if (segmentation) {
            std::fill_n(label, size, 0);
        }

        std::vector<Index> component;
        std::vector<Index> membership(deblend ? size : 0, -1);
        const auto measure = [&](const std::vector<Index>& region, bool split) {
            double sum = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, flux = 0, cflux = 0;
            Index xmin = nx, xmax = 0, ymin = ny, ymax = 0, peak = region.front();
            for (Index p : region) {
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
            const int flags = ((xmin == 0 || xmax == nx - 1 || ymin == 0 || ymax == ny - 1) ? 8 : 0) | (split ? 1 : 0);
            sources.push_back({x, y, a, b, theta, flux, cflux, static_cast<double>(region.size()),
                               static_cast<double>(xmin), static_cast<double>(xmax),
                               static_cast<double>(ymin), static_cast<double>(ymax), static_cast<double>(flags),
                               values[peak], static_cast<double>(peak % nx), static_cast<double>(peak / nx),
                               nsigma * detection_sigma[peak], std::sqrt(a*b) * 2.35});
        };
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
            if (deblend && component.size() / 2 >= static_cast<std::size_t>(minarea)) {
                const auto groups = split_component(component, membership, filtered, detection_sigma,
                                                    nx, ny, minarea, prominence, contrast);
                for (const auto& region : groups) {
                    measure(region, groups.size() > 1);
                }
            } else {
                measure(component, false);
            }
        }
    }
    py::array_t<double> catalog({static_cast<Index>(sources.size()), Index{18}});
    auto* out = catalog.mutable_data();
    for (const auto& source : sources) {
        out = std::copy(source.begin(), source.end(), out);
    }
    return py::make_tuple(std::move(catalog), std::move(labels));
}
using MeasurementArray = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Labels = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;

constexpr int edge_flag = 1, masked_flag = 2, empty_flag = 4;
constexpr int neighbor_flag = 8, unresolved_flag = 16;

struct Window {
    Index x0, x1, y0, y1;
    bool clipped;
};

Window window(double x, double y, double rx, double ry, Index nx, Index ny) {
    const auto limit = [](double value, Index size) {
        return static_cast<Index>(std::clamp(value, 0.0, static_cast<double>(size)));
    };
    return {limit(std::ceil(x - rx - 0.5), nx), limit(std::floor(x + rx + 0.5) + 1, nx),
            limit(std::ceil(y - ry - 0.5), ny), limit(std::floor(y + ry + 0.5) + 1, ny),
            x - rx < -0.5 || y - ry < -0.5 || x + rx > nx - 0.5 || y + ry > ny - 0.5};
}

MeasurementArray morphology(const MeasurementArray& data, const MeasurementArray& sky,
                            const Mask& mask, const MeasurementArray& coords,
                            const Labels& segmentation, const Labels& ids,
                            double radius, double psf_sigma) {
    if (data.ndim() != 2 || !image_shape(sky, data.shape(0), data.shape(1)) ||
        coords.ndim() != 2 || coords.shape(1) != 2 || ids.ndim() != 1 ||
        ids.size() != coords.shape(0) || !std::isfinite(radius) || radius <= 0 ||
        !std::isfinite(psf_sigma) || psf_sigma < 0) {
        throw py::value_error("Invalid source morphology inputs");
    }
    const Index ny = data.shape(0), nx = data.shape(1);
    const auto* excluded = mask_data(mask, ny, nx);
    if (segmentation.size() && !image_shape(segmentation, ny, nx)) {
        throw py::value_error("Segmentation must match the image");
    }
    const auto* labels = segmentation.size() ? segmentation.data() : nullptr;
    const auto* image = data.data();
    const auto* background = sky.data();
    MeasurementArray result({coords.shape(0), Index{10}});
    auto out = result.mutable_unchecked<2>();
    auto xy = coords.unchecked<2>();
    const auto* source_id = ids.data();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    py::gil_scoped_release release;
    std::vector<std::array<double, 3>> samples;
    std::vector<std::pair<double, double>> radial_flux;
    for (Index i = 0; i < coords.shape(0); ++i) {
        const double x = xy(i, 0), y = xy(i, 1);
        std::fill_n(&out(i, 0), 9, nan);
        if (!std::isfinite(x) || !std::isfinite(y)) {
            out(i, 9) = empty_flag;
            continue;
        }
        const auto box = window(x, y, radius, radius, nx, ny);
        int flags = box.clipped ? edge_flag : 0;
        samples.clear();
        double total = 0, dx_sum = 0, dy_sum = 0;
        for (Index iy = box.y0; iy < box.y1; ++iy) {
            for (Index ix = box.x0; ix < box.x1; ++ix) {
                const double dx = ix - x, dy = iy - y;
                if (dx * dx + dy * dy > radius * radius) {
                    continue;
                }
                const auto p = iy * nx + ix;
                if (labels && labels[p] != 0 && labels[p] != source_id[i]) {
                    flags |= neighbor_flag;
                    continue;
                }
                const double value = image[p] - background[p];
                if ((excluded && excluded[p]) || !std::isfinite(value)) {
                    flags |= masked_flag;
                    continue;
                }
                if (value > 0) {
                    samples.push_back({dx, dy, value});
                    total += value;
                    dx_sum += dx * value;
                    dy_sum += dy * value;
                }
            }
        }
        if (!(total > 0)) {
            out(i, 9) = flags | empty_flag;
            continue;
        }
        const double cx = dx_sum / total, cy = dy_sum / total;
        double xx = 0, yy = 0, cross = 0;
        radial_flux.clear();
        for (const auto& [dx, dy, value] : samples) {
            const double vx = dx - cx, vy = dy - cy;
            xx += vx * vx * value;
            yy += vy * vy * value;
            cross += vx * vy * value;
            radial_flux.emplace_back(std::hypot(vx, vy), value);
        }
        xx = xx / total - psf_sigma * psf_sigma;
        yy = yy / total - psf_sigma * psf_sigma;
        cross /= total;
        const double delta = std::hypot(xx - yy, 2 * cross);
        const double major = (xx + yy + delta) / 2, minor = (xx + yy - delta) / 2;
        out(i, 0) = x + cx;
        out(i, 1) = y + cy;
        if (major > 0 && minor > 0) {
            out(i, 2) = std::sqrt(major);
            out(i, 3) = std::sqrt(minor);
            out(i, 4) = 0.5 * std::atan2(2 * cross, xx - yy);
            out(i, 5) = 1 - std::sqrt(minor / major);
        } else {
            flags |= unresolved_flag;
        }
        std::sort(radial_flux.begin(), radial_flux.end());
        double sum = 0.0, previous_radius = 0.0;
        for (const auto& [r, value] : radial_flux) {
            if (sum + value >= 0.5 * total) {
                out(i, 6) = previous_radius + (r - previous_radius) * (0.5 * total - sum) / value;
                break;
            }
            sum += value;
            previous_radius = r;
        }
        out(i, 7) = total;
        out(i, 8) = samples.size();
        out(i, 9) = flags;
    }
    return result;
}

constexpr int high_sector_flag = 8, insufficient_sectors_flag = 16;

struct Sector {
    double flux = 0.0;
    double area = 0.0;
    double variance = 0.0;
};

class RobustAnnuli {
public:
    RobustAnnuli(double radius, double core, double width, int sectors, double rejection)
        : radius_(radius), core_(core), width_(width), sectors_(sectors), rejection_(rejection) {
        const double count = std::ceil((radius - core) / width);
        if (count > 0 && count <= 4096 && sectors > 0) {
            width_ = (radius - core) / count;
            rings_.resize(static_cast<std::size_t>(count) * sectors);
        }
    }

    bool active() const { return !rings_.empty(); }

    void add(double u, double v, double flux, double variance, double coverage) {
        const double r2 = u*u + v*v;
        if (r2 > 1) {
            return;
        }
        const double radial = radius_ * std::sqrt(r2);
        if (radial < core_) {
            core_flux_ += flux * coverage;
            core_area_ += coverage;
            return;
        }
        const std::size_t ring = std::min(
            static_cast<std::size_t>((radial - core_) / width_),
            rings_.size() / sectors_ - 1
        );
        constexpr double two_pi = 6.2831853071795864769;
        double angle = std::atan2(v, u);
        if (angle < 0) {
            angle += two_pi;
        }
        const int sector = std::min(static_cast<int>(angle / two_pi * sectors_), sectors_ - 1);
        auto& value = rings_[ring * sectors_ + sector];
        value.area += coverage;
        value.flux += flux * coverage;
        // Area-weighted variance is a conservative noise floor for split pixels.
        value.variance += variance * coverage;
    }

    std::array<double, 3> summarize(int flags) const {
        constexpr double pi = 3.1415926535897932385;
        double flux = core_flux_, area = core_area_;
        if (core_area_ == 0) {
            flags |= insufficient_sectors_flag;
        }
        std::vector<double> levels, noise, deviations;
        for (std::size_t ring = 0; ring < rings_.size() / sectors_; ++ring) {
            const double inner = core_ + ring * width_;
            const double outer = std::min(inner + width_, radius_);
            const double ring_area = pi * (outer*outer - inner*inner);
            const double sector_area = ring_area / sectors_;
            levels.clear();
            noise.clear();
            deviations.clear();
            for (int i = 0; i < sectors_; ++i) {
                const auto& sector = rings_[ring * sectors_ + i];
                if (sector.area >= 0.5 * sector_area && sector.area > 0) {
                    levels.push_back(sector.flux / sector.area);
                    noise.push_back(std::sqrt(sector.variance) / sector.area);
                }
            }
            if (levels.size() <= static_cast<std::size_t>(sectors_ / 2)) {
                flags |= insufficient_sectors_flag;
                continue;
            }
            const double center = median(levels);
            for (double level : levels) {
                deviations.push_back(std::abs(level - center));
            }
            const double limit = center + rejection_ * std::max(
                1.4826 * median(deviations), median(noise)
            );
            levels.clear();
            for (int i = 0; i < sectors_; ++i) {
                const auto& sector = rings_[ring * sectors_ + i];
                if (sector.area < 0.5 * sector_area || sector.area == 0) {
                    continue;
                }
                const double level = sector.flux / sector.area;
                if (level > limit) {
                    flags |= high_sector_flag;
                } else {
                    levels.push_back(level);
                    area += sector.area;
                }
            }
            if (levels.size() <= static_cast<std::size_t>(sectors_ / 2)) {
                flags |= insufficient_sectors_flag;
            } else {
                flux += median(levels) * ring_area;
            }
        }
        if (flags & insufficient_sectors_flag) {
            flux = std::numeric_limits<double>::quiet_NaN();
        }
        return {flux, area, static_cast<double>(flags)};
    }

private:
    double radius_, core_, width_;
    int sectors_;
    double rejection_;
    double core_flux_ = 0.0, core_area_ = 0.0;
    std::vector<Sector> rings_;
};

MeasurementArray apertures(const MeasurementArray& data, const MeasurementArray& sky,
                           const MeasurementArray& errors, const Mask& mask,
                           const MeasurementArray& coords, double radius, int subpixels,
                           double gain, bool adaptive, int robust_sectors,
                           double robust_core, double robust_width, double robust_sigma) {
    if (data.ndim() != 2 || !image_shape(sky, data.shape(0), data.shape(1)) ||
        !image_shape(errors, data.shape(0), data.shape(1)) || coords.ndim() != 2 ||
        coords.shape(1) != 5 || !std::isfinite(radius) || radius <= 0 ||
        subpixels < 1 || subpixels > 32 || !std::isfinite(gain) || gain < 0 ||
        (robust_sectors != 0 && (robust_sectors < 4 || robust_sectors > 64 ||
         !std::isfinite(robust_core) || robust_core <= 0 ||
         !std::isfinite(robust_width) || robust_width <= 0 ||
         !std::isfinite(robust_sigma) || robust_sigma <= 0))) {
        throw py::value_error("Invalid aperture photometry inputs");
    }
    const Index ny = data.shape(0), nx = data.shape(1);
    const auto* excluded = mask_data(mask, ny, nx);
    const auto* image = data.data();
    const auto* background = sky.data();
    const auto* noise = errors.data();
    const bool robust = robust_sectors != 0;
    MeasurementArray result({coords.shape(0), robust ? Index{8} : Index{5}});
    auto out = result.mutable_unchecked<2>();
    auto sources = coords.unchecked<2>();
    const double fraction = 1.0 / (subpixels * subpixels);
    py::gil_scoped_release release;
    for (Index i = 0; i < coords.shape(0); ++i) {
        const double x = sources(i, 0), y = sources(i, 1);
        if (!std::isfinite(x) || !std::isfinite(y)) {
            out(i, 0) = out(i, 1) = out(i, 4) = std::numeric_limits<double>::quiet_NaN();
            out(i, 2) = 0;
            out(i, 3) = empty_flag;
            if (robust) {
                out(i, 5) = out(i, 0);
                out(i, 6) = 0;
                out(i, 7) = empty_flag;
            }
            continue;
        }
        const double a = sources(i, 2), b = sources(i, 3), theta = sources(i, 4);
        double ax = radius, by = radius, ca = 1, sa = 0, kron = 0;
        int flags = 0;
        if (adaptive && a > 0 && b > 0 && std::isfinite(a) &&
            std::isfinite(b) && std::isfinite(theta)) {
            const double c = std::cos(theta), s = std::sin(theta);
            const double inv_a = 1 / a, inv_b = 1 / b;
            const auto region = window(x, y, 6 * std::hypot(a*c, b*s),
                                       6 * std::hypot(a*s, b*c), nx, ny);
            if (region.clipped) {
                flags |= edge_flag;
            }
            double sum = 0, rsum = 0;
            for (Index iy = region.y0; iy < region.y1; ++iy) {
                for (Index ix = region.x0; ix < region.x1; ++ix) {
                    const double dx = ix - x, dy = iy - y;
                    const double u = (c*dx + s*dy) * inv_a;
                    const double v = (c*dy - s*dx) * inv_b;
                    const double r2 = u*u + v*v;
                    if (r2 > 36) {
                        continue;
                    }
                    const auto p = iy * nx + ix;
                    const double value = image[p] - background[p];
                    if ((excluded && excluded[p]) || !std::isfinite(value)) {
                        flags |= masked_flag;
                        continue;
                    }
                    sum += value;
                    rsum += value * std::sqrt(r2);
                }
            }
            kron = sum > 0 ? std::max(rsum / sum, 0.0) : 0;
            if (kron * std::sqrt(a * b) >= radius) {
                ax = 2.5 * kron * a;
                by = 2.5 * kron * b;
                ca = c;
                sa = s;
            }
        }
        const auto box = window(x, y, std::hypot(ax*ca, by*sa), std::hypot(ax*sa, by*ca), nx, ny);
        if (box.clipped) {
            flags |= edge_flag;
        }
        const double inv_ax = 1 / ax, inv_by = 1 / by;
        const auto norm = [&](double dx, double dy) {
            const double u = (ca*dx + sa*dy) * inv_ax, v = (ca*dy - sa*dx) * inv_by;
            return u*u + v*v;
        };
        const double corner = std::sqrt(0.5) / std::min(ax, by);
        const double inside = std::max(1 - corner, 0.0), outside = 1 + corner;
        const double equivalent_radius = robust ? std::sqrt(ax * by) : 0;
        RobustAnnuli annuli(equivalent_radius, robust_core, robust_width,
                            robust_sectors, robust_sigma);
        double flux = 0, variance = 0, area = 0;
        for (Index iy = box.y0; iy < box.y1; ++iy) {
            for (Index ix = box.x0; ix < box.x1; ++ix) {
                const double dx = ix - x, dy = iy - y;
                const double center = norm(dx, dy);
                if (center > outside * outside) {
                    continue;
                }
                double coverage = 1.0;
                if (center >= inside * inside) {
                    int count = 0;
                    for (int sy = 0; sy < subpixels; ++sy) {
                        for (int sx = 0; sx < subpixels; ++sx) {
                            count += norm(dx + (sx + 0.5)/subpixels - 0.5,
                                          dy + (sy + 0.5)/subpixels - 0.5) <= 1;
                        }
                    }
                    coverage = count * fraction;
                }
                if (coverage == 0) {
                    continue;
                }
                const Index p = iy * nx + ix;
                const double value = image[p] - background[p], error = noise[p];
                if ((excluded && excluded[p]) || !std::isfinite(value) ||
                    !std::isfinite(error) || error < 0) {
                    flags |= masked_flag;
                    continue;
                }
                area += coverage;
                flux += coverage * value;
                const double poisson = gain > 0 ? std::max(value, 0.0) / gain : 0.0;
                variance += coverage * coverage * (error*error + poisson);
                if (annuli.active()) {
                    for (int sy = 0; sy < subpixels; ++sy) {
                        const double sy_offset = dy + (sy + 0.5)/subpixels - 0.5;
                        for (int sx = 0; sx < subpixels; ++sx) {
                            const double sx_offset = dx + (sx + 0.5)/subpixels - 0.5;
                            const double u = (ca*sx_offset + sa*sy_offset) * inv_ax;
                            const double v = (ca*sy_offset - sa*sx_offset) * inv_by;
                            annuli.add(u, v, value, error*error + poisson, fraction);
                        }
                    }
                }
            }
        }
        if (area == 0) {
            out(i, 0) = out(i, 1) = std::numeric_limits<double>::quiet_NaN();
            flags |= empty_flag;
        } else {
            out(i, 0) = flux;
            out(i, 1) = std::sqrt(variance);
        }
        out(i, 2) = area;
        out(i, 3) = flags;
        out(i, 4) = kron;
        if (robust) {
            const auto summary = annuli.active() && area > 0
                ? annuli.summarize(flags)
                : std::array<double, 3>{
                    equivalent_radius > robust_core ? std::numeric_limits<double>::quiet_NaN() : out(i, 0),
                    area, static_cast<double>(flags | (equivalent_radius > robust_core ? insufficient_sectors_flag : 0))
                };
            std::copy(summary.begin(), summary.end(), &out(i, 5));
        }
    }
    return result;
}

py::tuple collapse_psf_stack(const MeasurementArray& cube, bool median_only) {
    if (cube.ndim() != 3 || cube.shape(2) == 0) {
        throw py::value_error("A PSF stack must have at least one stellar stamp");
    }
    const Index ny = cube.shape(0), nx = cube.shape(1), nstars = cube.shape(2);
    MeasurementArray stack({ny, nx}), rms(nstars);
    py::array_t<Index> rejected(nstars);
    auto* out = stack.mutable_data();
    auto* scatter = rms.mutable_data();
    auto* outliers = rejected.mutable_data();
    const auto* pixels = cube.data();
    {
        py::gil_scoped_release release;
        std::vector<double> values, deviations;
        std::vector<Index> kept(nstars, 0);
        values.reserve(nstars);
        deviations.reserve(nstars);
        std::fill_n(scatter, nstars, 0.0);
        std::fill_n(outliers, nstars, Index{0});
        for (Index p = 0; p < nx * ny; ++p) {
            const double* row = pixels + p * nstars;
            values.clear();
            for (Index i = 0; i < nstars; ++i) {
                if (std::isfinite(row[i])) {
                    values.push_back(row[i]);
                }
            }
            if (values.empty()) {
                out[p] = median_only ? std::numeric_limits<double>::quiet_NaN() : 0.0;
                continue;
            }
            const double center = median(values);
            if (median_only) {
                out[p] = center;
                continue;
            }
            deviations.clear();
            for (double v : values) {
                deviations.push_back(std::abs(v - center));
            }
            const double limit = 3.0 * 1.482602218505602 * median(deviations);
            double sum = 0;
            Index count = 0;
            for (Index i = 0; i < nstars; ++i) {
                if (std::isfinite(row[i])) {
                    if (std::abs(row[i] - center) <= limit) {
                        sum += row[i];
                        ++count;
                        ++kept[i];
                    } else {
                        ++outliers[i];
                    }
                }
            }
            out[p] = count ? sum / count : center;
            for (Index i = 0; i < nstars; ++i) {
                if (std::isfinite(row[i])) {
                    const double difference = row[i] - out[p];
                    scatter[i] += difference * difference;
                }
            }
        }
        for (Index i = 0; i < nstars; ++i) {
            scatter[i] = kept[i] ? std::sqrt(scatter[i] / kept[i])
                                 : std::numeric_limits<double>::infinity();
        }
    }
    return py::make_tuple(std::move(stack), std::move(rejected), std::move(rms));
}

}  // namespace

FloatImage estimate_sequential_background(const FloatImage& data, const Mask& mask,
                                          py::ssize_t bx, py::ssize_t by) {
    return background(data, mask, bx, by);
}

void bind_extraction(py::module_& module) {
    module.def("estimate_background", &background);
    module.def("collapse_psf_stack", &collapse_psf_stack);
    module.def("detect_sources", &detect, py::arg("data"), py::arg("sky"), py::arg("error"),
               py::arg("mask"), py::arg("kernel"), py::arg("nsigma"), py::arg("minarea"),
               py::arg("segmentation"), py::arg("deblend") = false,
               py::arg("prominence") = 2.0, py::arg("contrast") = 0.005,
               py::arg("filtered_noise") = false);
    module.def("measure_morphology", &morphology);
    module.def("measure_apertures", &apertures,
               py::arg("data"), py::arg("sky"), py::arg("errors"), py::arg("mask"),
               py::arg("coords"), py::arg("radius"), py::arg("subpixels"), py::arg("gain"),
               py::arg("adaptive"), py::arg("robust_sectors") = 0, py::arg("robust_core") = 1.5,
               py::arg("robust_width") = 1.0, py::arg("robust_sigma") = 3.5);
}
