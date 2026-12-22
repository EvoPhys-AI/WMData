#include <cuda_runtime.h>

#define HAND_NAN __longlong_as_double(0x7ff8000000000000ULL)
#define HAND_INFINITY __longlong_as_double(0x7ff0000000000000ULL)

extern "C" __global__ void match_times(
    const long long* source, int source_count, const long long* targets,
    int target_count, long long max_delta, int active, long long* result) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= target_count) return;
    int lo = 0, hi = source_count;
    long long t = targets[i];
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (source[mid] < t || (active && source[mid] == t)) lo = mid + 1;
        else hi = mid;
    }
    if (active) { result[i] = lo - 1; return; }
    if (!source_count) { result[i] = -1; return; }
    int a = lo > 0 ? lo - 1 : 0;
    int b = lo < source_count ? lo : source_count - 1;
    long long da = source[a] > t ? source[a] - t : t - source[a];
    long long db = source[b] > t ? source[b] - t : t - source[b];
    int best = db < da ? b : a;
    result[i] = (db < da ? db : da) <= max_delta ? best : -1;
}

__device__ double norm3(double x, double y, double z) {
    return sqrt(x * x + y * y + z * z);
}

__device__ double minimum(double a, double b) {
    return isnan(a) || isnan(b) ? HAND_NAN : (a < b ? a : b);
}

// Parameters: fx, fy, cx, cy, xi, alpha, k0..k5, p0, p1, p2, s0..s3.
__device__ void project(double x, double y, double z, int model,
                        const double* p, bool complete, double* u, double* v) {
    *u = *v = HAND_NAN;
    double length = norm3(x, y, z);
    if (!complete || !isfinite(x) || !isfinite(y) || !isfinite(z)) return;
    if ((model == 3 || model == 4) ? !(length > 1e-12) : !(z > 1e-12)) return;
    double xd, yd;
    if (model == 4) {
        double xi = p[4], alpha = p[5];
        if (!(alpha >= 0 && alpha <= 1)) return;
        double w1 = alpha <= .5 ? alpha / (1 - alpha) : (1 - alpha) / alpha;
        double ds = 2 * w1 * xi + xi * xi + 1;
        if (!isfinite(ds) || ds <= 0) return;
        double w2 = (w1 + xi) / sqrt(ds);
        double zeta = xi * length + z;
        double d2 = norm3(x, y, zeta);
        double denominator = alpha * d2 + (1 - alpha) * zeta;
        if (!(z > -w2 * length) || !isfinite(denominator) || denominator <= 1e-12) return;
        xd = x / denominator;
        yd = y / denominator;
    } else if (model == 3) {
        double theta = atan2(sqrt(x * x + y * y), z);
        double phi = atan2(y, x), theta2 = theta * theta;
        double radial = theta, power = theta * theta2;
        for (int k = 0; k < 6; ++k) { radial += p[6 + k] * power; power *= theta2; }
        double ur = radial * cos(phi), vr = radial * sin(phi), r2 = radial * radial;
        double tx = p[12] * (2 * ur * ur + r2) + 2 * p[13] * ur * vr;
        double ty = p[13] * (2 * vr * vr + r2) + 2 * p[12] * ur * vr;
        xd = ur + tx + (p[15] * r2 + p[16] * r2 * r2);
        yd = vr + ty + (p[17] * r2 + p[18] * r2 * r2);
    } else {
        double xn = x / z, yn = y / z;
        xd = xn; yd = yn;
        if (model == 1) {
            double r2 = xn * xn + yn * yn;
            double radial = 1 + p[7] * r2 + p[8] * (r2 * r2) + p[9] * (r2 * r2 * r2);
            double xy = xn * yn;
            xd = xn * radial + 2 * p[13] * xy + p[14] * (r2 + 2 * xn * xn);
            yd = yn * radial + p[13] * (r2 + 2 * yn * yn) + 2 * p[14] * xy;
        } else if (model == 2) {
            double radius = sqrt(xn * xn + yn * yn), theta = atan(radius);
            double t2 = theta * theta;
            double td = theta * (1 + p[7] * t2 + p[8] * (t2 * t2)
                                   + p[9] * (t2 * t2 * t2) + p[10] * (t2 * t2 * t2 * t2));
            double scale = radius > 1e-12 ? td / radius : 1;
            double xp = xn * scale, yp = yn * scale;
            xd = xp + p[5] * yp; yd = yp;
        }
    }
    *u = p[0] * xd + p[2];
    *v = p[1] * yd + p[3];
}

extern "C" __global__ void visibility(
    const double* hands, const int* info, const double* poses,
    const int* models, const double* parameters, const int* required_masks,
    const int* sizes, const double* domains, const int* domain_flags,
    int cases, double margin_ratio, int transform, int evaluation,
    double* pixels, int* reasons, int* stages, int* counts, double* metrics) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cases) return;
    const int* state = info + i * 7;
    int n = state[0], model = models[i];
    const double* hand = hands + i * 25 * 9;
    const double* pose = poses + i * 9;
    const double* p = parameters + i * 19;
    const double* domain = domains + i * 4;
    double* uv = pixels + i * 25 * 2;
    int* cnt = counts + i * 6;
    double* met = metrics + i * 3;
    stages[i] = 0;
    reasons[i] = 0;
    for (int j = 0; j < 50; ++j) uv[j] = HAND_NAN;
    for (int j = 0; j < 6; ++j) cnt[j] = 0;
    for (int j = 0; j < 3; ++j) met[j] = HAND_NAN;
    if (evaluation && !state[1]) { reasons[i] = 12; return; }
    bool finite_hand = n == 21 || n == 25;
    if (finite_hand) for (int j = 0; j < n * 9; ++j) finite_hand &= isfinite(hand[j]);
    if (!finite_hand || (evaluation && !state[2])) { reasons[i] = evaluation ? 13 : 0; return; }
    double axes[9];
    if (transform) {
        if (evaluation && state[3] == 0) { reasons[i] = 14; return; }
        bool valid_pose = state[3] == 1;
        for (int j = 0; j < 9; ++j) valid_pose &= isfinite(pose[j]);
        if (!valid_pose) { reasons[i] = 15; return; }
        double n1 = norm3(pose[3], pose[4], pose[5]);
        if (n1 <= 1e-12) { reasons[i] = 15; return; }
        for (int j = 0; j < 3; ++j) axes[j] = pose[3 + j] / n1;
        double dot = axes[0] * pose[6] + axes[1] * pose[7] + axes[2] * pose[8];
        double residual[3];
        for (int j = 0; j < 3; ++j) residual[j] = pose[6 + j] - dot * axes[j];
        double n2 = norm3(residual[0], residual[1], residual[2]);
        if (n2 <= 1e-12) { reasons[i] = 15; return; }
        for (int j = 0; j < 3; ++j) axes[3 + j] = residual[j] / n2;
        axes[6] = axes[1] * axes[5] - axes[2] * axes[4];
        axes[7] = axes[2] * axes[3] - axes[0] * axes[5];
        axes[8] = axes[0] * axes[4] - axes[1] * axes[3];
    }
    if (evaluation && !state[4]) { reasons[i] = 16; return; }
    if (evaluation && !state[5]) { reasons[i] = 17; return; }
    double xyz[75];
    bool finite_camera = true;
    for (int j = 0; j < n; ++j) {
        for (int k = 0; k < 3; ++k) {
            double value = hand[j * 9 + k];
            if (transform) value = (hand[j * 9] - pose[0]) * axes[k * 3]
                                  + (hand[j * 9 + 1] - pose[1]) * axes[k * 3 + 1]
                                  + (hand[j * 9 + 2] - pose[2]) * axes[k * 3 + 2];
            xyz[j * 3 + k] = value;
            finite_camera &= isfinite(value);
        }
    }
    if (!finite_camera) return;
    double spread = 0;
    for (int j = 0; j < n; ++j) {
        double d = norm3(xyz[j * 3] - xyz[0], xyz[j * 3 + 1] - xyz[1], xyz[j * 3 + 2] - xyz[2]);
        if (d > spread) spread = d;
    }
    if (spread <= 1e-6) { reasons[i] = 1; return; }
    int width = sizes[i * 2], height = sizes[i * 2 + 1];
    if (!state[6] || width <= 0 || height <= 0 || !isfinite(p[0]) || !isfinite(p[1]) || p[0] <= 0 || p[1] <= 0) {
        reasons[i] = 2; return;
    }
    bool complete = true;
    for (int k = 0; k < 19; ++k) if (required_masks[i] & (1 << k)) complete &= isfinite(p[k]);
    double distances[25], angles[25];
    bool finite[25], outside[25], singular = false;
    int finite_count = 0, rect_outside = 0, model_outside = 0;
    double min_rect = HAND_INFINITY, max_angle = 0;
    for (int j = 0; j < n; ++j) {
        double x = xyz[j * 3], y = xyz[j * 3 + 1], z = xyz[j * 3 + 2];
        project(x, y, z, model, p, complete, uv + j * 2, uv + j * 2 + 1);
        finite[j] = isfinite(uv[j * 2]) && isfinite(uv[j * 2 + 1]);
        double length = norm3(x, y, z);
        singular |= length <= 1e-12;
        double ratio = z / length;
        if (ratio < -1) ratio = -1;
        if (ratio > 1) ratio = 1;
        angles[j] = acos(ratio);
        if (angles[j] > max_angle) max_angle = angles[j];
        double d = minimum(uv[j * 2] + .5, uv[j * 2 + 1] + .5);
        d = minimum(d, width - .5 - uv[j * 2]);
        d = minimum(d, height - .5 - uv[j * 2 + 1]);
        distances[j] = d;
        rect_outside += d < 0;
        if (finite[j]) { ++finite_count; if (d < min_rect) min_rect = d; }
    }
    stages[i] = 1;
    if (singular) { reasons[i] = 3; return; }
    double margin = margin_ratio * (width < height ? width : height);
    cnt[0] = n; cnt[1] = finite_count; cnt[2] = rect_outside;
    met[0] = margin; met[1] = finite_count ? min_rect : HAND_NAN; met[2] = max_angle;
    stages[i] = 2;
    if (model == 3 && (domain_flags[i] & 3) != 3) { reasons[i] = 4; return; }
    bool singular_plane = false, bad_projection = false;
    for (int j = 0; j < n; ++j) {
        outside[j] = false;
        if (model != 3 && model != 4) {
            singular_plane |= fabs(xyz[j * 3 + 2]) <= 1e-12;
            outside[j] = xyz[j * 3 + 2] < 0;
        }
        if (domain_flags[i] & 2) outside[j] |= angles[j] > domain[1];
        model_outside += outside[j];
        bad_projection |= !finite[j] && !outside[j];
    }
    if (singular_plane) { reasons[i] = 5; return; }
    cnt[3] = model_outside;
    if (model == 3 && model_outside) { stages[i] = 3; reasons[i] = 6; return; }
    if (bad_projection) { reasons[i] = 7; return; }
    if ((domain_flags[i] & 1) && (!isfinite(domain[2]) || !isfinite(domain[3]))) { reasons[i] = 18; return; }
    int outside_count = 0, far_count = 0;
    bool boundary = false;
    for (int j = 0; j < n; ++j) {
        double d = distances[j];
        if (domain_flags[i] & 1) {
            double dx = uv[j * 2] - domain[2], dy = uv[j * 2 + 1] - domain[3];
            d = minimum(d, domain[0] - sqrt(dx * dx + dy * dy));
        }
        outside_count += d < 0 || outside[j];
        far_count += d < -margin || outside[j];
        boundary |= d <= margin;
    }
    cnt[4] = outside_count; cnt[5] = far_count;
    stages[i] = 4;
    reasons[i] = far_count ? (far_count == n ? 9 : 10) : (boundary ? 8 : 11);
}
