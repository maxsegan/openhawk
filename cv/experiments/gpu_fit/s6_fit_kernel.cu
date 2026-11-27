/* Batched S6 connected-flight fit on the GPU (GPU-fit lane, research prototype).
 *
 * Question: can the numerical core of real_exposure_replay.refine (single-shooting chain of
 * 240 Hz RK4 drag+Magnus flights with the measured bounce law, soft-L1 image rows, quadratic
 * event rows, terminal/directional inequalities) run entirely on the GPU, all seeds of all
 * problems in one launch, with no Python per iteration?
 *
 * Layout: one thread block = one solve (problem x seed). Each iteration, threads evaluate the
 * forward-difference Jacobian columns in parallel (one full chain simulation per thread), the
 * block reduces J^T J and J^T r, and then every thread tries its own Levenberg-Marquardt damping
 * value (parallel damping sweep, one Cholesky + one chain simulation per thread); the best trial
 * is accepted. Bounds are handled by projection with an active set; the inequalities enter as
 * the least-squares penalty rows the CPU shared-state arm already uses
 * (min(terminal slack, 0)/0.01 and sqrt(max(-directional slack, 0))). The CPU SLSQP keeps the
 * hard constraints and certifies the returned point (gpu_fit.py).
 *
 * The physics mirrors cv/experiments/connected_shooting (measured_dynamics.integrate,
 * ground_root, physics.bounce_reference.court_bounce + physics.impact.court_bounce Cross spin,
 * event_constraints.evaluate, net_constraints, camera_geometry.project) operation for operation
 * where practical; brentq is re-implemented from SciPy's algorithm. Bit parity is not claimed.
 */
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define MAX_F 24
#define MAX_OBS 1024
#define MAX_P 152
#define MAX_WIN 160
#define MAX_EXP 3
#define MAX_ANCHOR 32
#define MAX_EP 8
#define BOUNCE_CAP 8
#define NTHREADS 64 /* threads of the default solve block; also the damping trials per iteration */
/* Damping trials per LM iteration (one per thread of a 64-thread block). A wider block
 * (TENNIS_S6_GPU_FIT_BLOCK=128, efficiency-r3) adds threads for the difference columns only:
 * every column, J^T J entry and trial is computed by one thread exactly as before, so the
 * answers are the same bits; problems with 2P > 64 central columns need one pass instead of two. */
#define NTRIALS 64

/* Anchor op kinds, in anchor_residual order. */
#define ANCHOR_BOUNCE 0
#define ANCHOR_CONTACT 1
#define ANCHOR_CLOSING 2

struct Problem {
    double contact_frames[MAX_F + 1];
    double obs_frames[MAX_OBS];
    double cameras[MAX_OBS * 12];
    double pixels[MAX_OBS * 2];
    double radial[MAX_OBS * 3];
    double exp_frames[MAX_F * MAX_EXP];
    double scale[MAX_P];
    double lo[MAX_P];
    double hi[MAX_P];
    double anchor_xy[MAX_ANCHOR * 2];
    double anchor_sigma[MAX_ANCHOR * 2];
    double ctarget[3];
    double ctarget_sigma[3];
    double ep_frame[MAX_EP];
    double ep_sigma[MAX_EP];
    double cue_root[2];
    double cue_axis[2];
    double cue_sigma;
    double cue_weight;
    double fps;
    double uncertainty;
    double dir_limit2;     /* (limit - interior margin)^2 */
    double last_frame;     /* native[-1][-1] */
    double term_margin0;   /* TERMINAL_INTERIOR_MARGIN_FRAMES when directional masks exist */
    double net_scale0;     /* net clearance scale of flight 0 */
    double net_scale;      /* net clearance scale of later flights */
    double surf[8];        /* rest_int, rest_slope, ret_int, ret_slope, cor_scale, mu, e_x, alpha */
    double phys[8];        /* G, K, C_DRAG, LIFT_SCALE, SPIN_DECAY, R_BALL, DWELL */
    double net[4];         /* NET_H_CENTER, NET_H_POST, support half span, COURT_W */
    double fixed_start[3]; /* kind 1: the flight's connected start */
    double fixed_scales[2];/* kind 1: point rebound corrections */
    double init_target[3]; /* kind 1: next-contact anchor */
    double image_scale;    /* image rows are (prediction - pixel) / image_scale */
    double rebound_first;  /* first labeled frame after the terminal bounce (term_kind 2) */
    double net_frame[MAX_F];/* supplied net-hit frame per flight (has_net) */
    double stop_target;    /* term_kind 3: supported_ending net_frame (if has_stop_target) */
    double netk[8];        /* NET_X_CENTER, NET_HALF_WIDTH, NET_H_CENTER, NET_H_POST, E_NET, NET_TANG, tape band h_tol, post-contact widening */
    double axes[MAX_OBS * 2];  /* swept: unit image axis per observation */
    double swept_duration;     /* swept: exposure duration in frames (open offset 0) */
    double swept_blur;         /* swept: isotropic blur radius, px */
    double imaging_extra;      /* swept: imaging domain extends the last bound by this many frames */
    double init_target_sigma;  /* kind 1: next-contact anchor sigma, m (anchored walk 0.30, structure walk 0.10) */
    /* spin package (cv/pipeline/s6_rifle_spin.py): per flight, the decoded rifle cap (hundreds of
     * rad/s; +inf when TENNIS_S6_RIFLE_SPIN=free) and, where tie_on, the racket plane
     * rifle = a + b*top + c*side + clip(parameter, +-tie_slack) (TENNIS_S6_SPIN_TIE=racket). */
    double rifle_cap[MAX_F];
    double tie_plane[MAX_F * 3];
    double tie_slack;
    /* lateral_kick (cv/experiments/connected_shooting/passive_bounce.py, physics/bounce_lateral.py
     * smooth form): lateral friction ratio, roll cap (rad/s), roll shrink, tangential restitution */
    double lat[4];
    int n;
    int P;
    int nobs;
    int obs_off[MAX_F + 1];
    int n_exp[MAX_F];
    int nwin;
    int win_lo[MAX_WIN];
    int win_hi[MAX_WIN];
    int term_kind;         /* 0: constant (no ground ending sought), 1: terminal bounce */
    int use_term_pen;
    int use_dir_pen;
    int has_radial;
    int n_anchor;
    int anchor_kind[MAX_ANCHOR];
    int anchor_flight[MAX_ANCHOR];
    int anchor_ordinal[MAX_ANCHOR];
    int has_ctarget;
    int n_ep;
    int ep_flight[MAX_EP];
    int ep_ordinal[MAX_EP];
    int has_cue;
    int M;                 /* residual rows including penalty rows */
    int M_objective;       /* rows of the CPU objective_residual (no penalty rows) */
    int pad;
    int kind;              /* 0: refine (whole chain), 1: anchored seed walk (one flight) */
    int soft_rows;         /* leading rows with soft-L1 loss (f_scale 2); the rest quadratic */
    int has_init_target;
    int has_rebound;       /* event_constraints terminal_rebound_penalty row on the last flight */
    int net_mode;          /* 0 tape clip (default), 1 admissible set (tape band + widening) */
    int net_physical;      /* net_collision physical_eligibility */
    int any_net;
    int has_stop_target;
    int pad5;
    int has_net[MAX_F];
    int swept;             /* kind 1: swept_exposure directional-tip image rows */
    int pad6;
    int tie_on[MAX_F];
    int lat_on;            /* passive_bounce_response == lateral_kick: the guarded kick at every ground */
    int pad7;
};

struct Options {
    int max_iter;          /* float32 search iterations */
    int max_iter64;        /* float64 finishing iterations (0: none) */
    int m_stride;          /* doubles per residual buffer */
    int p_stride;          /* doubles per thread Cholesky buffer (>= P*P + P) */
    double ftol;
    double ftol64;
    double lambda0;
    int small_steps_to_stop;
    int central32;         /* central differences in the float32 phase */
    int report64;          /* evaluate float64 costs at start/end (validation) */
    int pad;
};

struct Result {
    double q[MAX_P];
    double cost_initial;
    double cost_search;      /* float64 cost after the float32 phase */
    double cost_final;
    double objective_final;  /* CPU-equivalent cost without penalty rows */
    int iterations;
    int iterations64;
    int evaluations;
    int status;              /* 0 converged, 1 max iterations, -1 bad seed */
    long long cycles[4];     /* thread 0 clock64 per phase: differences, reductions, sweep, select */
};

/* ------------------------------------------------------------------------------ physics */

template <typename T> struct Tol;
template <> struct Tol<double> {
    static constexpr double xtol = 5e-15, rtol = 1e-14;
};
template <> struct Tol<float> {
    static constexpr float xtol = 2e-10f, rtol = 4.8e-7f;
};

template <typename T> struct Consts {
    T G, K, C_DRAG, LIFT, DECAY, R, DWELL;
};

/* Leaner float64 inner loop (fit-kernel-parallel, TENNIS_S6_GPU_FIT_KERNEL_OPTS=lean64, default off).
 * On these cards every float64 instruction on a thread's dependent path costs ~40x a float32 one
 * (latency_probe: a float64 residual is ~22x the float32 one, 70% of it in the RK4 step), so the
 * RK4 loop drops float64 work whose result is already decided, with the same bits:
 *   - |v| > L tests compare |v|^2 with the largest double s whose correctly rounded sqrt is <= L
 *     (sqrt is monotone; test_lean64 checks each threshold), instead of taking the sqrt;
 *   - finiteness from the exponent bits (integer pipe) instead of float64 compares.
 * Float (the search, built with -prec-sqrt=false) keeps its code. Without the option the build is
 * instruction-for-instruction the previous kernel (fit-kernel-parallel REPORT: SASS diff).
 * Not done: x / 6 by a reciprocal and one FMA correction is correctly rounded (and matched IEEE on
 * every one of 54.7M in-kernel calls), but its guard branch moves the RK4 step's block boundaries,
 * which changes where the compiler contracts other mul/add pairs: 6/120 float64 answers moved. */
#define SQ_1E_12 0x1.357c299a88ea8p-80 /* sqrt(s) > 1e-12 <=> s > this */
#define SQ_250 0x1.e848000000000p+15   /* 62500 */
#define SQ_1000 0x1.e848000000000p+19  /* 1e6 */
#define SQ_5000 0x1.7d78400000001p+24  /* 25e6 + 1 ulp */
#ifdef S6_LEAN64
#define LEAN64(T) (sizeof(T) == sizeof(double))
#else
#define LEAN64(T) false
#endif
__device__ __forceinline__ int exponent_bits(double x) { return (int)((__double_as_longlong(x) >> 52) & 0x7ff); }
template <typename T> __device__ __forceinline__ bool finite_value(T x) {
    if constexpr (LEAN64(T)) return exponent_bits(x) != 0x7ff;
    return isfinite(x);
}

template <typename T>
__device__ __forceinline__ void derivatives(const Consts<T> &c, T vx, T vy, T vz, T wx, T wy, T wz,
                                            T *out) {
    T vmag = sqrt(vx * vx + vy * vy + vz * vz);
#ifdef S6_LEAN64
    T ww = wx * wx + wy * wy + wz * wz;
    const bool spinning = LEAN64(T) ? ww > T(SQ_1E_12) : sqrt(ww) > T(1e-12);
#else
    T wmag = sqrt(wx * wx + wy * wy + wz * wz);
#endif
    T ax = T(0), ay = T(0), az = -c.G;
    if (vmag > T(1e-12)) {
        T drag_scale = -c.K * c.C_DRAG * vmag;
        ax += drag_scale * vx;
        ay += drag_scale * vy;
        az += drag_scale * vz;
#ifdef S6_LEAN64
        if (spinning) {
#else
        if (wmag > T(1e-12)) {
#endif
            ax += c.LIFT * (wy * vz - wz * vy);
            ay += c.LIFT * (wz * vx - wx * vz);
            az += c.LIFT * (wx * vy - wy * vx);
        }
    }
    T spin_scale = c.DECAY * vmag;
    out[0] = ax;
    out[1] = ay;
    out[2] = az;
    out[3] = spin_scale * wx;
    out[4] = spin_scale * wy;
    out[5] = spin_scale * wz;
}

template <typename T>
__device__ void rk4_step(const Consts<T> &c, const T *s, T dt, T *n) {
    T px = s[0], py = s[1], pz = s[2], vx = s[3], vy = s[4], vz = s[5];
    T wx = s[6], wy = s[7], wz = s[8];
    T d1[6], d2[6], d3[6], d4[6];
    derivatives(c, vx, vy, vz, wx, wy, wz, d1);
    T m1vx = vx + d1[0] * dt / 2, m1vy = vy + d1[1] * dt / 2, m1vz = vz + d1[2] * dt / 2;
    T m1wx = wx + d1[3] * dt / 2, m1wy = wy + d1[4] * dt / 2, m1wz = wz + d1[5] * dt / 2;
    derivatives(c, m1vx, m1vy, m1vz, m1wx, m1wy, m1wz, d2);
    T m2vx = vx + d2[0] * dt / 2, m2vy = vy + d2[1] * dt / 2, m2vz = vz + d2[2] * dt / 2;
    T m2wx = wx + d2[3] * dt / 2, m2wy = wy + d2[4] * dt / 2, m2wz = wz + d2[5] * dt / 2;
    derivatives(c, m2vx, m2vy, m2vz, m2wx, m2wy, m2wz, d3);
    T evx = vx + d3[0] * dt, evy = vy + d3[1] * dt, evz = vz + d3[2] * dt;
    T ewx = wx + d3[3] * dt, ewy = wy + d3[4] * dt, ewz = wz + d3[5] * dt;
    derivatives(c, evx, evy, evz, ewx, ewy, ewz, d4);
    n[0] = px + dt * (vx + 2 * m1vx + 2 * m2vx + evx) / 6;
    n[1] = py + dt * (vy + 2 * m1vy + 2 * m2vy + evy) / 6;
    n[2] = pz + dt * (vz + 2 * m1vz + 2 * m2vz + evz) / 6;
    n[3] = vx + dt * (d1[0] + 2 * d2[0] + 2 * d3[0] + d4[0]) / 6;
    n[4] = vy + dt * (d1[1] + 2 * d2[1] + 2 * d3[1] + d4[1]) / 6;
    n[5] = vz + dt * (d1[2] + 2 * d2[2] + 2 * d3[2] + d4[2]) / 6;
    n[6] = wx + dt * (d1[3] + 2 * d2[3] + 2 * d3[3] + d4[3]) / 6;
    n[7] = wy + dt * (d1[4] + 2 * d2[4] + 2 * d3[4] + d4[4]) / 6;
    n[8] = wz + dt * (d1[5] + 2 * d2[5] + 2 * d3[5] + d4[5]) / 6;
}

template <typename T> __device__ __forceinline__ bool exceeds(T x, T y, T z, T limit, double limit_sq) {
    if constexpr (LEAN64(T)) return x * x + y * y + z * z > limit_sq;
    return sqrt(x * x + y * y + z * z) > limit;
}

/* SciPy brentq (scipy/optimize/Zeros/brentq.c) on component `comp` of rk4_step(state, s)
 * minus `target`; `nxt` is the full step (returned exactly at s == dt). */
template <typename T>
__device__ T root_component(const Consts<T> &c, const T *state, const T *nxt, T dt, int comp,
                            T target, T xa, T xb, int iter, bool *ok) {
    T tmp[9];
    auto f = [&](T s) -> T {
        if (s == dt) return nxt[comp] - target;
        rk4_step(c, state, s, tmp);
        return tmp[comp] - target;
    };
    const T xtol = Tol<T>::xtol, rtol = Tol<T>::rtol;
    T xpre = xa, xcur = xb, xblk = T(0), fblk = T(0), spre = T(0), scur = T(0);
    T fpre = f(xpre), fcur = f(xcur);
    *ok = true;
    if (fpre == 0) return xpre;
    if (fcur == 0) return xcur;
    if (signbit(fpre) == signbit(fcur)) {
        *ok = false;
        return xcur;
    }
    for (int i = 0; i < iter; i++) {
        if (fpre != 0 && fcur != 0 && (signbit(fpre) != signbit(fcur))) {
            xblk = xpre;
            fblk = fpre;
            spre = scur = xcur - xpre;
        }
        if (fabs(fblk) < fabs(fcur)) {
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;
            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }
        T delta = (xtol + rtol * fabs(xcur)) / 2;
        T sbis = (xblk - xcur) / 2;
        if (fcur == 0 || fabs(sbis) < delta) return xcur;
        if (fabs(spre) > delta && fabs(fcur) < fabs(fpre)) {
            T stry;
            if (xpre == xblk) {
                stry = -fcur * (xcur - xpre) / (fcur - fpre);
            } else {
                T dpre = (fpre - fcur) / (xpre - xcur);
                T dblk = (fblk - fcur) / (xblk - xcur);
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre));
            }
            if (2 * fabs(stry) < fmin(fabs(spre), 3 * fabs(sbis) - delta)) {
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }
        xpre = xcur;
        fpre = fcur;
        if (fabs(scur) > delta)
            xcur += scur;
        else
            xcur += (sbis > 0 ? delta : -delta);
        fcur = f(xcur);
    }
    *ok = false; /* SciPy raises RuntimeError when it does not converge */
    return xcur;
}

/* Float search path: descending root of height - target within one step by the cubic
 * Hermite interpolant of (z, vz) at both ends, then Newton refinements on rk4_step. */
__device__ float root_height_fast(const Consts<float> &c, const float *state, const float *nxt, float dt,
                                  float target, float low, bool *ok) {
    float z0 = state[2] - target, z1 = nxt[2] - target;
    float v0 = state[5] * dt, v1 = nxt[5] * dt;
    /* bisection-safeguarded Newton on the Hermite cubic in u in [low/dt, 1] */
    float a = low / dt, b = 1.0f;
    auto H = [&](float u, float *d) {
        float u2 = u * u, u3 = u2 * u;
        float h00 = 2 * u3 - 3 * u2 + 1, h10 = u3 - 2 * u2 + u, h01 = -2 * u3 + 3 * u2, h11 = u3 - u2;
        float d00 = 6 * u2 - 6 * u, d10 = 3 * u2 - 4 * u + 1, d01 = -6 * u2 + 6 * u, d11 = 3 * u2 - 2 * u;
        *d = d00 * z0 + d10 * v0 + d01 * z1 + d11 * v1;
        return h00 * z0 + h10 * v0 + h01 * z1 + h11 * v1;
    };
    float d;
    float fa = H(a, &d);
    float u = fa == 0.0f ? a : (a + b) * 0.5f;
    if (z1 < 0.0f && fa > 0.0f) u = a + (b - a) * fa / (fa - z1);
    for (int it = 0; it < 12; it++) {
        float f = H(u, &d);
        if (f > 0.0f) a = u; else b = u;
        float next = (d != 0.0f) ? u - f / d : 0.5f * (a + b);
        if (!(next > a && next < b)) next = 0.5f * (a + b);
        if (fabsf(next - u) < 1e-7f) { u = next; break; }
        u = next;
    }
    float s = u * dt;
    /* Newton on the actual RK4 partial step (one or two corrections) */
    for (int it = 0; it < 2; it++) {
        float tmp[9];
        rk4_step(c, state, s, tmp);
        float f = tmp[2] - target;
        if (tmp[5] == 0.0f) break;
        float next = s - f / tmp[5];
        if (!(next >= low && next <= dt)) break;
        s = next;
    }
    *ok = true;
    return s;
}

/* measured_dynamics: court_bounce (measured law + Cross spin) then rebound_velocity scaling. */
template <typename T>
__device__ bool bounce(const Problem &pr, const Consts<T> &c, const T *vb, const T *wb, T sv, T sh,
                       T *vout, T *wout) {
    const T DEG = T(180.0 / M_PI);
    T horizontal = hypot(vb[0], vb[1]);
    T vertical = -vb[2];
    if (vertical <= T(0) || horizontal <= T(0)) return false;
    T incidence = atan2(vertical, horizontal) * DEG;
    T rest = T(pr.surf[0]) + T(pr.surf[1]) * (incidence - T(16));
    rest = fmin(fmax(rest, T(0.05)), T(1));
    T ret = T(pr.surf[2]) + T(pr.surf[3]) * (incidence - T(16));
    ret = fmin(fmax(ret, T(0.05)), T(1));
    T dx = vb[0] / horizontal, dy = vb[1] / horizontal;
    vout[0] = dx * (horizontal * ret);
    vout[1] = dy * (horizontal * ret);
    vout[2] = vertical * rest;
    T ax = -dy, ay = dx;
    T w1 = wb[0] * ax + wb[1] * ay;
    /* physics.impact.court_bounce with the chart e_y and mu (inert surface) */
    const T R = c.R, ALPHA = T(pr.surf[7]), ex = T(pr.surf[6]), mu = T(pr.surf[5]);
    T v1 = hypot(horizontal, vertical);
    T th1 = atan2(vertical, horizontal) * DEG;
    T e_y = fmax(T(0.1), fmin(T(0.95), (T(0.95) - T(0.005) * th1) * T(pr.surf[4])));
    T D = T(3e-4) * v1;
    T tan1 = vertical / horizontal;
    T vx2_slide = horizontal * (1 - mu * (1 + e_y) * tan1);
    T w2_slide = w1 + (1 + e_y) * (mu - D / R) * vertical / (ALPHA * R);
    T w2;
    if (vx2_slide > R * w2_slide) {
        w2 = w2_slide;
    } else {
        T Rw2 = ((1 + ex) / (1 + ALPHA)) * horizontal - (D * (1 + e_y) / (R * (1 + ALPHA))) * vertical +
                ((ALPHA - ex) / (1 + ALPHA)) * R * w1;
        w2 = Rw2 / R;
    }
    wout[0] = ax * w2;
    wout[1] = ay * w2;
    wout[2] = wb[2];
    /* rebound_velocity(profile nominal, scales) */
    if (sv != T(1) || sh != T(1)) {
        T av = fmin(fmax(rest * sv, T(0.05)), T(1));
        T ah = fmin(fmax(ret * sh, T(0.05)), T(1));
        vout[0] *= ah / ret;
        vout[1] *= ah / ret;
        vout[2] *= av / rest;
    }
    if (pr.lat_on) {
        /* passive_bounce._lateral_kick -> bounce_lateral.apply (smooth): heading h = (dx, dy, 0),
         * left axis (ax, ay); the measured law above dropped the roll, so it is restored with the
         * lateral friction impulse's angular share. */
        const T ratio = T(pr.lat[0]), cap = T(pr.lat[1]), shrink = T(pr.lat[2]), etx = T(pr.lat[3]);
        T roll_in = wb[0] * dx + wb[1] * dy;
        T roll_used = isinf(cap) ? roll_in : (cap > T(0) ? cap * tanh(roll_in / cap) : T(0));
        roll_used *= shrink;
        T lateral_slip = R * roll_used;
        T j = T(0);
        if (lateral_slip != T(0)) {
            T forward_slip = horizontal - R * w1;
            T restitution = vout[2] / vertical;
            T normal_impulse = (T(1) + restitution) * vertical;
            T grip = ALPHA / (T(1) + ALPHA) * (T(1) + etx);
            T budget = ratio * mu * fmax(normal_impulse, T(0));
            T slip = hypot(forward_slip, lateral_slip);
            if (budget > T(0)) {
                T g = grip * slip / budget;
                j = -grip * lateral_slip / sqrt(T(1) + g * g);
            }
        }
        vout[0] += j * ax;
        vout[1] += j * ay;
        T roll_out = roll_in + j / (ALPHA * R);
        wout[0] += roll_out * dx;
        wout[1] += roll_out * dy;
    }
    return true;
}

/* s6_rifle_spin.effective_rifle: the launch spin parameters the flight model decodes. */
template <typename T> __device__ void decode_spin(const Problem &pr, int i, const T *spinpar, T *cpar) {
    cpar[0] = spinpar[0];
    cpar[1] = spinpar[1];
    cpar[2] = spinpar[2];
    const double capd = pr.rifle_cap[i];
    if (isinf(capd)) return;
    const T cap = T(capd);
    T value = spinpar[2];
    if (pr.tie_on[i]) {
        const T slack = T(pr.tie_slack);
        value = T(pr.tie_plane[3 * i]) + T(pr.tie_plane[3 * i + 1]) * spinpar[0] +
                T(pr.tie_plane[3 * i + 2]) * spinpar[1] + fmin(fmax(value, -slack), slack);
    }
    cpar[2] = fmin(fmax(value, -cap), cap);
}

/* rich_ball_physics / physics_events.spin_vector (nine-parameter form). */
template <typename T> __device__ void spin_vector(const T *v, const T *cpar, T *w) {
    T speed = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (speed < T(1e-6)) {
        w[0] = w[1] = w[2] = T(0);
        return;
    }
    T t[3] = {v[0] / speed, v[1] / speed, v[2] / speed};
    T top[3] = {-t[1], t[0], T(0)};
    T tn = sqrt(top[0] * top[0] + top[1] * top[1]);
    if (tn <= T(1e-6)) {
        top[0] = T(1);
        top[1] = T(0);
        top[2] = T(0);
    } else {
        top[0] /= tn;
        top[1] /= tn;
    }
    T side[3] = {t[1] * top[2] - t[2] * top[1], t[2] * top[0] - t[0] * top[2],
                 t[0] * top[1] - t[1] * top[0]};
    T sn = sqrt(side[0] * side[0] + side[1] * side[1] + side[2] * side[2]);
    if (sn > T(1e-6)) {
        side[0] /= sn;
        side[1] /= sn;
        side[2] /= sn;
    }
    for (int k = 0; k < 3; k++) w[k] = T(100) * (cpar[0] * top[k] + cpar[1] * side[k] + cpar[2] * t[k]);
}

/* ------------------------------------------------------------------ chain + residuals */

template <typename T> struct FlightOut {
    int nb;      /* bounces within the flight domain */
    int nb_ext;  /* terminal probe (end + 1 frame), last flight only */
    bool ext_ok;
    T bframe[BOUNCE_CAP];
    T bxy[BOUNCE_CAP * 2];
    T end_pos[3];
    T exp_height[MAX_EXP];
    T net_deficit;
    T bframe_ext[BOUNCE_CAP];
    int n_hits;
    T hit_frame;
    T hit_x[3];
    T hit_tape;
};

/* A thread's residual workspace, in global memory. As local arrays these made a 24 KB stack
 * frame, and the driver reserves a kernel's local frame for every thread the GPU can hold
 * (~6.6 GB per CUDA context on a 188-SM card), whatever the launch size. Same arithmetic. */
struct Workspace {
    double p[MAX_P];
    FlightOut<double> fo[MAX_F]; /* reused as FlightOut<float> in float32 (smaller) */
    double qq[MAX_P];
    double rhs[MAX_P];
};
#define WS_DOUBLES ((sizeof(Workspace) + sizeof(double) - 1) / sizeof(double))

/* Streaming sampler: consumes trace knots and processes the sorted query union. */
template <typename T> struct Sampler {
    const Problem *pr;
    int flight;
    T f0, fps, endf;
    int oi, o_end; /* observation indices */
    int ei, e_end; /* expected bounce ordinal */
    int di, dK;    /* dense grid index and count */
    T dstep;
    T nextq; /* cached next union query frame */
    bool have_prev;
    T prev_pos[3];
    T net_deficit;
    T *image; /* residual rows */
    FlightOut<T> *out;
    bool ok;
    /* swept_exposure.fitted_curves + predict(...)[:, 1]: 9 samples per exposure window plus
     * bounce/dwell knots inside it; the row is the front support tip along the image axis. */
    bool swept;
    int oj;
    T sdur, blur, best;
    T tip[2];
};

template <typename T> __device__ __forceinline__ T dense_value(const Sampler<T> &s, int k) {
    if (k == s.dK - 1) return s.endf;
    return T(k) * s.dstep + s.f0;
}

template <typename T> __device__ __forceinline__ T obs_frame(const Sampler<T> &s, int k) {
    if (s.swept) /* np.linspace(frame, frame + duration, 9) */
        return s.oj == 8 ? T(s.pr->obs_frames[k]) + s.sdur
                         : T(s.pr->obs_frames[k]) + T(s.oj) * (s.sdur / T(8));
    return T(s.pr->obs_frames[k]);
}

/* swept_exposure.directional_tips on one sample: linearized projected sphere + blur. */
template <typename T> __device__ void support_update(Sampler<T> &s, const T *pos, const Consts<T> &c) {
    const Problem &pr = *s.pr;
    const double *P = pr.cameras + 12 * s.oi;
    T den = T(P[8]) * pos[0] + T(P[9]) * pos[1] + T(P[10]) * pos[2] + T(P[11]);
    T u = T(P[0]) * pos[0] + T(P[1]) * pos[1] + T(P[2]) * pos[2] + T(P[3]);
    T v = T(P[4]) * pos[0] + T(P[5]) * pos[1] + T(P[6]) * pos[2] + T(P[7]);
    T norm3 = sqrt(T(P[8]) * T(P[8]) + T(P[9]) * T(P[9]) + T(P[10]) * T(P[10]));
    if (!isfinite(u) || !isfinite(v) || !isfinite(den) || fabs(den) < T(1e-9) || fabs(den) <= c.R * norm3) {
        s.ok = false;
        return;
    }
    T x = u / den, y = v / den;
    T J[6];
    for (int k = 0; k < 3; k++) {
        J[k] = (T(P[k]) - x * T(P[8 + k])) / den;
        J[3 + k] = (T(P[4 + k]) - y * T(P[8 + k])) / den;
    }
    if (pr.has_radial) {
        const double *rad = pr.radial + 3 * s.oi;
        if (rad[0] != 0.0) {
            T k1 = T(rad[0]), dx = x - T(rad[1]), dy = y - T(rad[2]);
            T r2 = dx * dx + dy * dy;
            if (1 + 3 * k1 * r2 <= T(0)) {
                s.ok = false;
                return;
            }
            T a = 1 + k1 * r2;
            T D00 = a + 2 * k1 * dx * dx, D01 = 2 * k1 * dx * dy, D11 = a + 2 * k1 * dy * dy;
            for (int k = 0; k < 3; k++) {
                T j0 = J[k], j1 = J[3 + k];
                J[k] = D00 * j0 + D01 * j1;
                J[3 + k] = D01 * j0 + D11 * j1;
            }
            x = T(rad[1]) + dx * a;
            y = T(rad[2]) + dy * a;
        }
    }
    T d0 = T(pr.axes[2 * s.oi]), d1 = T(pr.axes[2 * s.oi + 1]);
    T jt[3];
    for (int k = 0; k < 3; k++) jt[k] = d0 * J[k] + d1 * J[3 + k];
    T nj = sqrt(jt[0] * jt[0] + jt[1] * jt[1] + jt[2] * jt[2]);
    nj = fmax(nj, T(1e-30));
    T ox = c.R * (J[0] * jt[0] + J[1] * jt[1] + J[2] * jt[2]) / nj + s.blur * d0;
    T oy = c.R * (J[3] * jt[0] + J[4] * jt[1] + J[5] * jt[2]) / nj + s.blur * d1;
    T px = x + ox, py = y + oy;
    T score = px * d0 + py * d1;
    if (!isfinite(score)) {
        s.ok = false;
        return;
    }
    if (score > s.best) { /* np.argmax: first maximum */
        s.best = score;
        s.tip[0] = px;
        s.tip[1] = py;
    }
}

/* A bounce or dwell-end knot at `frame`: a sample of the window that contains it. */
template <typename T> __device__ void swept_knot(Sampler<T> &s, T frame, const T *pos, const Consts<T> &c) {
    if (!s.swept || s.oi >= s.o_end) return;
    T lo = T(s.pr->obs_frames[s.oi]), hi = lo + s.sdur;
    if (lo <= frame && frame <= hi) support_update(s, pos, c);
}

template <typename T> __device__ __forceinline__ T exp_frame(const Sampler<T> &s, int k) {
    return T(s.pr->exp_frames[s.flight * MAX_EXP + k]);
}

/* The next query frame of the union, or +inf when exhausted. */
template <typename T> __device__ __forceinline__ T compute_next_query(const Sampler<T> &s) {
    T q = T(INFINITY);
    if (s.oi < s.o_end) q = fmin(q, obs_frame(s, s.oi));
    if (s.ei < s.e_end) q = fmin(q, exp_frame(s, s.ei));
    if (s.di < s.dK) q = fmin(q, dense_value(s, s.di));
    return q;
}

template <typename T> __device__ __forceinline__ T next_query(const Sampler<T> &s) { return s.nextq; }

template <typename T> __device__ void emit(Sampler<T> &s, T frame, const T *pos, const Consts<T> &c) {
    const Problem &pr = *s.pr;
    while (s.swept && s.oi < s.o_end && obs_frame(s, s.oi) == frame) {
        support_update(s, pos, c);
        if (++s.oj == 9) {
            s.image[2 * s.oi] = s.tip[0] - T(pr.pixels[2 * s.oi]);
            s.image[2 * s.oi + 1] = s.tip[1] - T(pr.pixels[2 * s.oi + 1]);
            s.oi++;
            s.oj = 0;
            s.best = -T(INFINITY);
        }
    }
    while (!s.swept && s.oi < s.o_end && obs_frame(s, s.oi) == frame) {
        const double *P = pr.cameras + 12 * s.oi;
        T u = T(P[0]) * pos[0] + T(P[1]) * pos[1] + T(P[2]) * pos[2] + T(P[3]);
        T v = T(P[4]) * pos[0] + T(P[5]) * pos[1] + T(P[6]) * pos[2] + T(P[7]);
        T w = T(P[8]) * pos[0] + T(P[9]) * pos[1] + T(P[10]) * pos[2] + T(P[11]);
        if (!isfinite(u) || !isfinite(v) || !isfinite(w) || fabs(w) < T(1e-9)) s.ok = false;
        T x = u / w, y = v / w;
        if (pr.has_radial) {
            const double *rad = pr.radial + 3 * s.oi;
            if (rad[0] != 0.0) {
                T k1 = T(rad[0]), cx = T(rad[1]), cy = T(rad[2]);
                T dx = x - cx, dy = y - cy;
                T r2 = dx * dx + dy * dy;
                if (1 + 3 * k1 * r2 <= T(0)) s.ok = false;
                x = cx + dx * (1 + k1 * r2);
                y = cy + dy * (1 + k1 * r2);
            }
        }
        s.image[2 * s.oi] = x - T(pr.pixels[2 * s.oi]);
        s.image[2 * s.oi + 1] = y - T(pr.pixels[2 * s.oi + 1]);
        s.oi++;
    }
    while (s.ei < s.e_end && exp_frame(s, s.ei) == frame) {
        s.out->exp_height[s.ei] = pos[2];
        s.ei++;
    }
    while (s.di < s.dK && dense_value(s, s.di) == frame) s.di++;
    s.nextq = compute_next_query(s);
    /* net crossing on the chord from the previous union sample (physical_compatibility.crossings) */
    if (s.have_prev) {
        T y0 = s.prev_pos[1] - T(11.885), y1 = pos[1] - T(11.885);
        T fraction = T(-1);
        if (y0 == 0)
            fraction = T(0);
        else if (y0 * y1 < 0 || y1 == 0)
            fraction = -y0 / (y1 - y0);
        if (fraction >= T(0)) {
            T qx = s.prev_pos[0] + fraction * (pos[0] - s.prev_pos[0]);
            T qz = s.prev_pos[2] + fraction * (pos[2] - s.prev_pos[2]);
            if (T(-0.914) <= qx && qx <= T(11.884)) {
                T normalized = fabs(qx - T(pr.net[3]) / 2) / T(pr.net[2]);
                normalized = fmin(fmax(normalized, T(0)), T(1));
                T band = T(pr.net[0]) + T(pr.net[1] - pr.net[0]) * normalized * normalized;
                T clearance = qz - c.R - band;
                s.net_deficit = fmax(s.net_deficit, fmax(-clearance, T(0)));
            }
        }
    }
    s.have_prev = true;
    s.prev_pos[0] = pos[0];
    s.prev_pos[1] = pos[1];
    s.prev_pos[2] = pos[2];
}

/* Process union queries with seconds in [t0, t1) on the segment (t0,x0)-(t1,x1). */
template <typename T>
__device__ void feed(Sampler<T> &s, T t0, const T *x0, T t1, const T *x1, const Consts<T> &c) {
    while (true) {
        T q = next_query(s);
        if (!(q < T(INFINITY))) return;
        T sec = (q - s.f0) / s.fps;
        if (!(sec < t1)) return;
        T pos[3];
        if (sec < t0) {
            pos[0] = x0[0];
            pos[1] = x0[1];
            pos[2] = x0[2];
        } else {
            for (int k = 0; k < 3; k++) {
                T slope = (x1[k] - x0[k]) / (t1 - t0);
                pos[k] = slope * (sec - t0) + x0[k];
            }
        }
        emit(s, q, pos, c);
        if (q == s.endf) {
            s.out->end_pos[0] = pos[0];
            s.out->end_pos[1] = pos[1];
            s.out->end_pos[2] = pos[2];
        }
    }
}

template <typename T> __device__ void flush_tail(Sampler<T> &s, const T *xlast, const Consts<T> &c) {
    while (true) {
        T q = next_query(s);
        if (!(q < T(INFINITY))) return;
        emit(s, q, xlast, c);
        if (q == s.endf) {
            s.out->end_pos[0] = xlast[0];
            s.out->end_pos[1] = xlast[1];
            s.out->end_pos[2] = xlast[2];
        }
    }
}

/* One flight: integrate (measured_dynamics.integrate), sample, detect bounces.
 * `probe_extra_frames` > 0 continues past the domain end for the terminal-slack probe. */
template <typename T>
__device__ bool simulate_flight(const Problem &pr, const Consts<T> &c, int i, const T *x0, const T *v0,
                                const T *spinpar, T sv, T sh, T probe_extra_frames, T *image,
                                FlightOut<T> *out, double domain_extra = 0.0, bool swept = false) {
    /* `image` null: no observation rows; `domain_extra` extends this flight's end bound
     * (terminal_exposure_context.imaging_scene); `swept`: swept-exposure image rows. */
    const double bound = pr.contact_frames[i + 1] + domain_extra;
    const T f0 = T(pr.contact_frames[i]), endf = T(bound), fps = T(pr.fps);
    if (!(x0[2] >= c.R - T(1e-9))) return false;
    T w0[3], cpar[3];
    decode_spin(pr, i, spinpar, cpar);
    spin_vector(v0, cpar, w0);
    T state[9] = {x0[0], x0[1], x0[2], v0[0], v0[1], v0[2], w0[0], w0[1], w0[2]};
    const T end = T((bound - pr.contact_frames[i]) / pr.fps);
    const T horizon =
        probe_extra_frames > T(0)
            ? T((bound + double(probe_extra_frames) - pr.contact_frames[i]) / pr.fps)
            : end;
    const T dt = T(1.0 / 240.0);

    Sampler<T> s;
    s.pr = &pr;
    s.flight = i;
    s.f0 = f0;
    s.fps = fps;
    s.endf = endf;
    s.oi = pr.obs_off[i];
    s.o_end = image ? pr.obs_off[i + 1] : s.oi;
    s.swept = swept;
    s.oj = 0;
    s.sdur = T(pr.swept_duration);
    s.blur = T(pr.swept_blur);
    s.best = -T(INFINITY);
    s.ei = 0;
    s.e_end = pr.n_exp[i];
    int K = (int)ceil((bound - pr.contact_frames[i]) * 240.0 / pr.fps) + 1;
    s.dK = K < 2 ? 2 : K;
    s.dstep = T((bound - pr.contact_frames[i]) / (s.dK - 1));
    s.di = 0;
    s.have_prev = false;
    s.nextq = compute_next_query(s);
    s.net_deficit = T(0);
    s.image = image;
    s.out = out;
    s.ok = true;
    out->nb = 0;
    out->nb_ext = 0;
    out->ext_ok = true;
    out->n_hits = 0;
    for (int k = 0; k < MAX_EXP; k++) out->exp_height[k] = T(0);

    T tk = T(0), xk[3] = {x0[0], x0[1], x0[2]};
    T elapsed = T(0);
    bool domain_done = false;
    while (elapsed < horizon) {
        if (exceeds(state[0], state[1], state[2], T(1000), SQ_1000) ||
            exceeds(state[3], state[4], state[5], T(250), SQ_250) ||
            exceeds(state[6], state[7], state[8], T(5000), SQ_5000)) {
            if (!domain_done) return false;
            out->ext_ok = false;
            break;
        }
        T nxt[9];
        rk4_step(c, state, dt, nxt);
        bool finite = true;
        for (int k = 0; k < 9; k++) finite = finite && finite_value(nxt[k]);
        if (!finite) {
            if (!domain_done) return false;
            out->ext_ok = false;
            break;
        }
        if (nxt[2] <= c.R && nxt[5] < T(0)) {
            if (state[2] <= c.R && state[5] <= T(0)) {
                if (!domain_done) return false;
                out->ext_ok = false;
                break;
            }
            bool okr = true;
            T low = T(0);
            if (state[2] <= c.R) {
                low = root_component(c, state, nxt, dt, 5, T(0), T(0), dt, 100, &okr);
                T tmp[9];
                if (low == dt) {
                    for (int k = 0; k < 9; k++) tmp[k] = nxt[k];
                } else {
                    rk4_step(c, state, low, tmp);
                }
                if (!okr || tmp[2] <= c.R) {
                    if (!domain_done) return false;
                    out->ext_ok = false;
                    break;
                }
            }
            T seconds;
            T impact[9];
            if (nxt[2] == c.R) {
                seconds = dt;
                for (int k = 0; k < 9; k++) impact[k] = nxt[k];
            } else {
                if constexpr (sizeof(T) == sizeof(float))
                    seconds = root_height_fast(c, state, nxt, dt, c.R, low, &okr);
                else
                    seconds = root_component(c, state, nxt, dt, 2, c.R, low, dt, 64, &okr);
                if (seconds == dt) {
                    for (int k = 0; k < 9; k++) impact[k] = nxt[k];
                } else {
                    rk4_step(c, state, seconds, impact);
                }
            }
            if (!okr || impact[5] >= T(0)) {
                if (!domain_done) return false;
                out->ext_ok = false;
                break;
            }
            T impact_time = elapsed + seconds;
            T ground[3] = {impact[0], impact[1], c.R};
            if (!domain_done && impact_time > end) {
                /* future knot of the ordinary trace: close the flight domain */
                feed(s, tk, xk, impact_time, ground, c);
                flush_tail(s, ground, c);
                domain_done = true;
                if (!(probe_extra_frames > T(0))) break;
            }
            if (impact_time > horizon) break; /* beyond the probe horizon */
            T vb[3] = {impact[3], impact[4], impact[5]};
            T wb[3] = {impact[6], impact[7], impact[8]};
            T vout[3], wout[3];
            if (!bounce(pr, c, vb, wb, sv, sh, vout, wout)) {
                if (!domain_done) return false;
                out->ext_ok = false;
                break;
            }
            T frame = f0 + impact_time * fps;
            if (!domain_done) {
                out->bframe[out->nb] = frame;
                out->bxy[2 * out->nb] = ground[0];
                out->bxy[2 * out->nb + 1] = ground[1];
                out->nb++;
            }
            if (out->nb_ext < BOUNCE_CAP) out->bframe_ext[out->nb_ext] = frame;
            out->nb_ext++;
            if (out->nb_ext >= BOUNCE_CAP) {
                /* BounceCapacityError */
                if (!domain_done) return false;
                out->ext_ok = false;
                break;
            }
            elapsed = impact_time + c.DWELL;
            if (!domain_done) {
                feed(s, tk, xk, impact_time, ground, c);
                swept_knot(s, frame, ground, c);
                feed(s, impact_time, ground, elapsed, ground, c);
                swept_knot(s, f0 + elapsed * fps, ground, c);
            }
            tk = elapsed;
            xk[0] = ground[0];
            xk[1] = ground[1];
            xk[2] = ground[2];
            state[0] = ground[0];
            state[1] = ground[1];
            state[2] = ground[2];
            state[3] = vout[0];
            state[4] = vout[1];
            state[5] = vout[2];
            state[6] = wout[0];
            state[7] = wout[1];
            state[8] = wout[2];
            if (!domain_done && !(elapsed < end)) {
                flush_tail(s, xk, c);
                domain_done = true;
                if (!(probe_extra_frames > T(0))) break;
            }
        } else {
            elapsed += dt;
            if (!domain_done) feed(s, tk, xk, elapsed, nxt, c);
            tk = elapsed;
            xk[0] = nxt[0];
            xk[1] = nxt[1];
            xk[2] = nxt[2];
            for (int k = 0; k < 9; k++) state[k] = nxt[k];
            if (!domain_done && !(elapsed < end)) {
                flush_tail(s, xk, c);
                domain_done = true;
                if (!(probe_extra_frames > T(0))) break;
            }
        }
    }
    if (!domain_done) flush_tail(s, xk, c);
    out->net_deficit = s.net_deficit;
    return s.ok;
}


/* physics_knot_solver.net_tape_height (linear ramp; the net-collision law's tape). */
template <typename T> __device__ __forceinline__ T knot_tape_height(const Problem &pr, T x) {
    T frac = fmin(fabs(x - T(pr.netk[0])) / T(pr.netk[1]), T(1));
    return T(pr.netk[2]) + T(pr.netk[3] - pr.netk[2]) * frac;
}

/* ground_root.step_segment: the sampled segment of this RK4 step (to the ground root if any). */
template <typename T>
__device__ bool step_segment(const Consts<T> &c, const T *state, const T *nxt, T dt, T *seg, T *seg_dt,
                             bool *grounded) {
    if (!(nxt[2] <= c.R && nxt[5] < T(0))) {
        for (int k = 0; k < 9; k++) seg[k] = nxt[k];
        *seg_dt = dt;
        *grounded = false;
        return true;
    }
    if (state[2] <= c.R && state[5] <= T(0)) return false;
    bool ok = true;
    T low = T(0);
    if (state[2] <= c.R) {
        low = root_component(c, state, nxt, dt, 5, T(0), T(0), dt, 100, &ok);
        if (!ok) return false;
    }
    T seconds;
    if (nxt[2] == c.R) {
        seconds = dt;
        for (int k = 0; k < 9; k++) seg[k] = nxt[k];
    } else {
        if constexpr (sizeof(T) == sizeof(float))
            seconds = root_height_fast(c, state, nxt, dt, c.R, low, &ok);
        else
            seconds = root_component(c, state, nxt, dt, 2, c.R, low, dt, 64, &ok);
        if (!ok) return false;
        if (seconds == dt)
            for (int k = 0; k < 9; k++) seg[k] = nxt[k];
        else
            rk4_step(c, state, seconds, seg);
    }
    seg[2] = c.R;
    *seg_dt = seconds;
    *grounded = true;
    return true;
}

/* net_collision.integrate + resample: a flight with one supplied net-hit transition. */
template <typename T>
__device__ bool simulate_net_flight(const Problem &pr, const Consts<T> &c, int i, const T *x0, const T *v0,
                                    const T *spinpar, T sv, T sh, T probe_extra_frames, T *image,
                                    FlightOut<T> *out) {
    const T f0 = T(pr.contact_frames[i]), endf = T(pr.contact_frames[i + 1]), fps = T(pr.fps);
    const T net_frame = T(pr.net_frame[i]);
    if (!(x0[2] >= c.R - T(1e-9))) return false;
    T w0[3], cpar[3];
    decode_spin(pr, i, spinpar, cpar);
    spin_vector(v0, cpar, w0);
    T state[9] = {x0[0], x0[1], x0[2], v0[0], v0[1], v0[2], w0[0], w0[1], w0[2]};
    const T end = T((pr.contact_frames[i + 1] - pr.contact_frames[i]) / pr.fps);
    const T horizon =
        probe_extra_frames > T(0)
            ? T((pr.contact_frames[i + 1] + double(probe_extra_frames) - pr.contact_frames[i]) / pr.fps)
            : end;
    const T dt = T(1.0 / 240.0);
    const T NET_Y = T(11.885);

    Sampler<T> s;
    s.pr = &pr;
    s.flight = i;
    s.f0 = f0;
    s.fps = fps;
    s.endf = endf;
    s.oi = pr.obs_off[i];
    s.o_end = pr.obs_off[i + 1];
    s.swept = false; /* point projections only (net flights are not swept) */
    s.oj = 0;
    s.sdur = s.blur = T(0);
    s.best = -T(INFINITY);
    s.ei = 0;
    s.e_end = pr.n_exp[i];
    int K = (int)ceil((pr.contact_frames[i + 1] - pr.contact_frames[i]) * 240.0 / pr.fps) + 1;
    s.dK = K < 2 ? 2 : K;
    s.dstep = T((pr.contact_frames[i + 1] - pr.contact_frames[i]) / (s.dK - 1));
    s.di = 0;
    s.have_prev = false;
    s.nextq = compute_next_query(s);
    s.net_deficit = T(0);
    s.image = image;
    s.out = out;
    s.ok = true;
    out->nb = 0;
    out->nb_ext = 0;
    out->ext_ok = true;
    out->n_hits = 0;
    for (int k = 0; k < MAX_EXP; k++) out->exp_height[k] = T(0);

    T tk = T(0), xk[3] = {x0[0], x0[1], x0[2]};
    T elapsed = T(0);
    bool domain_done = false;
    int hits_ext = 0;
    auto fail = [&](void) -> bool {  /* returns true when the whole flight fails */
        if (!domain_done) return true;
        out->ext_ok = false;
        return false;
    };
    while (elapsed < horizon - T(1e-12)) {
        T nxt[9];
        rk4_step(c, state, dt, nxt);
        T ground_state[9];
        for (int k = 0; k < 9; k++) ground_state[k] = state[k];
        T ground_elapsed = elapsed, ground_dt = dt;
        T seg[9], seg_dt;
        bool grounded;
        if (!step_segment(c, state, nxt, dt, seg, &seg_dt, &grounded)) {
            if (fail()) return false;
            break;
        }
        const T py = state[1];
        bool crossed = (py - NET_Y) * (seg[1] - NET_Y) <= T(0) && py != seg[1];
        bool hit_applied = false;
        if (hits_ext == 0 && crossed) {
            T fraction = fmin(fmax((NET_Y - py) / (seg[1] - py), T(0)), T(1));
            T hit_seconds = elapsed + fraction * seg_dt;
            T hit_frame = f0 + hit_seconds * fps;
            T hit[9];
            for (int k = 0; k < 9; k++) hit[k] = state[k] + fraction * (seg[k] - state[k]);
            bool eligible;
            if (!pr.net_physical) {
                eligible = fabs(hit_frame - net_frame) <= T(1);
            } else {
                bool within_posts = fabs(hit[0] - T(5.485)) <= T(6.4);
                T tape = knot_tape_height(pr, hit[0]);
                if (pr.net_mode == 1)
                    eligible = within_posts && tape - c.R - T(pr.netk[6]) <= hit[2] && hit[2] <= tape + c.R + T(pr.netk[6]);
                else
                    eligible = within_posts && c.R <= hit[2] && hit[2] <= tape + c.R;
            }
            if (eligible) {
                T tapepos[3] = {hit[0], NET_Y, hit[2]};
                if (!domain_done && hit_seconds > end) {
                    feed(s, tk, xk, hit_seconds, tapepos, c);
                    flush_tail(s, tapepos, c);
                    domain_done = true;
                    if (!(probe_extra_frames > T(0))) break;
                }
                if (hit_seconds > horizon) break;
                if (grounded && fraction >= T(1)) {
                    if (fail()) return false;
                    break;
                }
                hits_ext = 1;
                if (!domain_done) {
                    out->n_hits = 1;
                    out->hit_frame = hit_frame;
                    out->hit_x[0] = hit[0];
                    out->hit_x[1] = NET_Y;
                    out->hit_x[2] = hit[2];
                    out->hit_tape = knot_tape_height(pr, hit[0]);
                    feed(s, tk, xk, hit_seconds, tapepos, c);
                }
                tk = hit_seconds;
                xk[0] = tapepos[0];
                xk[1] = tapepos[1];
                xk[2] = tapepos[2];
                T remaining = dt - fraction * seg_dt;
                ground_state[0] = hit[0];
                ground_state[1] = NET_Y;
                ground_state[2] = hit[2];
                ground_state[3] = T(pr.netk[5]) * hit[3];
                ground_state[4] = -T(pr.netk[4]) * hit[4];
                ground_state[5] = T(pr.netk[5]) * hit[5];
                ground_state[6] = hit[6];
                ground_state[7] = hit[7];
                ground_state[8] = hit[8];
                ground_elapsed = hit_seconds;
                ground_dt = remaining;
                rk4_step(c, ground_state, remaining, nxt);
                hit_applied = true;
            }
        }
        (void)hit_applied;
        if (nxt[2] <= c.R && nxt[5] < T(0)) {
            if (ground_dt == T(0) || (ground_state[2] <= c.R && ground_state[5] <= T(0))) {
                if (fail()) return false;
                break;
            }
            T gseg[9], gseconds;
            bool g;
            if (!step_segment(c, ground_state, nxt, ground_dt, gseg, &gseconds, &g)) {
                if (fail()) return false;
                break;
            }
            T impact_time = ground_elapsed + gseconds;
            T ground[3] = {gseg[0], gseg[1], c.R};
            if (!domain_done && impact_time > end) {
                feed(s, tk, xk, impact_time, ground, c);
                flush_tail(s, ground, c);
                domain_done = true;
                if (!(probe_extra_frames > T(0))) break;
            }
            if (impact_time > horizon) break;
            T vb[3] = {gseg[3], gseg[4], gseg[5]};
            T wb[3] = {gseg[6], gseg[7], gseg[8]};
            T vout[3], wout[3];
            if (!bounce(pr, c, vb, wb, sv, sh, vout, wout)) {
                if (fail()) return false;
                break;
            }
            T frame = f0 + impact_time * fps;
            if (!domain_done) {
                out->bframe[out->nb] = frame;
                out->bxy[2 * out->nb] = ground[0];
                out->bxy[2 * out->nb + 1] = ground[1];
                out->nb++;
            }
            if (out->nb_ext < BOUNCE_CAP) out->bframe_ext[out->nb_ext] = frame;
            out->nb_ext++;
            if (out->nb_ext >= BOUNCE_CAP) {
                if (fail()) return false;
                break;
            }
            elapsed = impact_time + c.DWELL;
            if (!domain_done) {
                feed(s, tk, xk, impact_time, ground, c);
                feed(s, impact_time, ground, elapsed, ground, c);
            }
            tk = elapsed;
            xk[0] = ground[0];
            xk[1] = ground[1];
            xk[2] = ground[2];
            state[0] = ground[0];
            state[1] = ground[1];
            state[2] = ground[2];
            state[3] = vout[0];
            state[4] = vout[1];
            state[5] = vout[2];
            state[6] = wout[0];
            state[7] = wout[1];
            state[8] = wout[2];
            if (!domain_done && !(elapsed < end - T(1e-12))) {
                flush_tail(s, xk, c);
                domain_done = true;
                if (!(probe_extra_frames > T(0))) break;
            }
            continue;
        }
        elapsed += dt;
        if (!domain_done) feed(s, tk, xk, elapsed, nxt, c);
        tk = elapsed;
        xk[0] = nxt[0];
        xk[1] = nxt[1];
        xk[2] = nxt[2];
        for (int k = 0; k < 9; k++) state[k] = nxt[k];
        if (!domain_done && !(elapsed < end - T(1e-12))) {
            flush_tail(s, xk, c);
            domain_done = true;
            if (!(probe_extra_frames > T(0))) break;
        }
    }
    if (!domain_done) flush_tail(s, xk, c);
    out->net_deficit = T(0);
    return s.ok;
}

template <typename T> __device__ __forceinline__ T deadzone(T delta, T width) {
    T m = fmax(fabs(delta) - width, T(0));
    return delta > T(0) ? m : (delta < T(0) ? -m : T(0));
}

/* Full residual (objective rows then penalty rows). Returns false where the CPU objective
 * returns None (cost 1e12). */
/* initialization.anchor_connected_seed.residual: one flight's velocity and spin. */
template <typename T>
__device__ bool seed_residual(const Problem &pr, const Consts<T> &c, const double *q, T *r) {
    T p[6];
    for (int k = 0; k < 6; k++) p[k] = T(q[k] * pr.scale[k]);
    T x0[3] = {T(pr.fixed_start[0]), T(pr.fixed_start[1]), T(pr.fixed_start[2])};
    FlightOut<T> f;
    const T sv = T(pr.fixed_scales[0]), sh = T(pr.fixed_scales[1]);
    if (pr.has_net[0]) {
        /* a supplied net hit: model.chain runs net_collision (point projections only) */
        if (!simulate_net_flight(pr, c, 0, x0, p, p + 3, sv, sh, T(0), r, &f)) return false;
    } else if (pr.swept) {
        /* structure walk: the chain gives endpoint/timing rows, the (extended) imaging chain the
         * swept image rows, as model.chain + real_exposure_replay.prediction do on the CPU */
        if (pr.imaging_extra > 0.0) {
            FlightOut<T> imaging;
            if (!simulate_flight(pr, c, 0, x0, p, p + 3, sv, sh, T(0), r, &imaging, pr.imaging_extra, true))
                return false;
            if (!simulate_flight(pr, c, 0, x0, p, p + 3, sv, sh, T(0), (T *)nullptr, &f)) return false;
        } else if (!simulate_flight(pr, c, 0, x0, p, p + 3, sv, sh, T(0), r, &f, 0.0, true)) {
            return false;
        }
    } else if (!simulate_flight(pr, c, 0, x0, p, p + 3, sv, sh, T(0), r, &f)) {
        return false;
    }
    for (int k = 0; k < 3; k++)
        if (!isfinite(f.end_pos[k])) return false;
    const T inv = T(1.0 / pr.image_scale);
    for (int k = 0; k < 2 * pr.nobs; k++) r[k] *= inv;
    int row = 2 * pr.nobs;
    if (pr.has_init_target)
        for (int k = 0; k < 3; k++) r[row++] = (f.end_pos[k] - T(pr.init_target[k])) / T(pr.init_target_sigma);
    for (int j = 0; j < pr.n_exp[0]; j++)
        r[row++] = j >= f.nb ? T(20) : (f.bframe[j] - T(pr.exp_frames[j])) / T(0.25);
    r[row++] = f.nb > pr.n_exp[0] ? (T(pr.contact_frames[1]) - f.bframe[pr.n_exp[0]]) / T(0.25) : T(0);
    for (int a = 0; a < pr.n_anchor; a++) {
        int o = pr.anchor_ordinal[a];
        if (o >= f.nb) {
            r[row++] = T(0);
            r[row++] = T(0);
            continue;
        }
        r[row++] = (f.bxy[2 * o] - T(pr.anchor_xy[2 * a])) / T(pr.anchor_sigma[2 * a]);
        r[row++] = (f.bxy[2 * o + 1] - T(pr.anchor_xy[2 * a + 1])) / T(pr.anchor_sigma[2 * a + 1]);
    }
    for (int k = 0; k < row; k++)
        if (!isfinite(r[k])) return false;
    return true;
}

template <typename T>
__device__ bool residual(const Problem &pr, const Consts<T> &c, const double *q, T *r, Workspace *ws,
                         T *raw = nullptr) {
    /* `raw` (evaluation only): the SLSQP constraint values themselves, terminal (3) then
     * directional (nwin), for GPU constraint Jacobians (refine_hook polish). */
    if (pr.kind == 1) return seed_residual<T>(pr, c, q, r);
    T *p = reinterpret_cast<T *>(ws->p);
    for (int k = 0; k < pr.P; k++) p[k] = T(q[k] * pr.scale[k]);
    const int n = pr.n;
    T sv = p[pr.P - 2], sh = p[pr.P - 1];
    if (!(sv >= T(0.8) && sv <= T(1.2) && sh >= T(0.8) && sh <= T(1.2))) return false;
    T *image = r;
    int row = 2 * pr.nobs;
    T pos[3] = {p[0], p[1], p[2]};
    FlightOut<T> *fo = reinterpret_cast<FlightOut<T> *>(ws->fo);
    for (int i = 0; i < n; i++) {
        T probe = (pr.term_kind == 1 && pr.use_term_pen && i == n - 1) ? T(1) : T(0);
        bool flown = pr.has_net[i]
                         ? simulate_net_flight(pr, c, i, pos, p + 3 + 3 * i, p + 3 + 3 * n + 3 * i, sv, sh,
                                               probe, image, &fo[i])
                         : simulate_flight(pr, c, i, pos, p + 3 + 3 * i, p + 3 + 3 * n + 3 * i, sv, sh, probe,
                                           image, &fo[i]);
        if (!flown) return false;
        for (int k = 0; k < 3; k++) {
            if (!isfinite(fo[i].end_pos[k])) return false;
            pos[k] = fo[i].end_pos[k];
        }
    }
    if (pr.net_mode == 1 && pr.any_net) {
        /* admissible_net_response.widen_image_residual */
        for (int i = 0; i < n; i++) {
            if (!pr.has_net[i]) continue;
            for (int o = pr.obs_off[i]; o < pr.obs_off[i + 1]; o++)
                if (pr.obs_frames[o] > pr.net_frame[i]) {
                    image[2 * o] /= T(pr.netk[7]);
                    image[2 * o + 1] /= T(pr.netk[7]);
                }
        }
    }
    /* event_constraints.evaluate rows */
    for (int i = 0; i < n; i++) {
        const FlightOut<T> &f = fo[i];
        for (int j = 0; j < pr.n_exp[i]; j++) {
            T expected = T(pr.exp_frames[i * MAX_EXP + j]);
            if (j < f.nb)
                r[row++] = deadzone(f.bframe[j] - expected, T(pr.uncertainty)) / T(0.25);
            else
                r[row++] = fmax(f.exp_height[j] - c.R, T(0)) / T(0.05);
        }
        if (f.nb > pr.n_exp[i])
            r[row++] = fmax(T(pr.contact_frames[i + 1]) - f.bframe[pr.n_exp[i]], T(0)) / T(0.25);
        else
            r[row++] = T(0);
        if (pr.has_rebound && i == n - 1) {
            int need = pr.n_exp[i];
            T dwell_end = f.bframe[need - 1] + c.DWELL * T(pr.fps);
            r[row++] = need <= f.nb ? fmax(dwell_end - T(pr.rebound_first), T(0)) / T(0.25) : T(0);
        }
        if (pr.has_net[i]) {
            /* net_collision.residuals */
            if (f.n_hits != 1) {
                for (int k = 0; k < 4; k++) r[row++] = T(10);
            } else {
                T hx = f.hit_x[0], hz = f.hit_x[2];
                T height_excess;
                if (pr.net_mode == 1) {
                    T lo = f.hit_tape - c.R - T(pr.netk[6]), hi = f.hit_tape + c.R + T(pr.netk[6]);
                    height_excess = fmax(lo - hz, T(0)) + fmax(hz - hi, T(0));
                } else {
                    height_excess = fmax(hz - f.hit_tape - c.R, T(0));
                }
                r[row++] = (f.hit_x[1] - T(11.885)) / T(0.03);
                r[row++] = height_excess / T(0.03);
                r[row++] = fmax(fabs(hx - T(5.485)) - T(6.4), T(0)) / T(0.03);
                r[row++] = (f.hit_frame - T(pr.net_frame[i])) / T(0.25);
            }
        } else {
            r[row++] = f.net_deficit / T(i == 0 ? pr.net_scale0 : pr.net_scale);
        }
    }
    r[row++] = (sv - 1) / T(0.02);
    r[row++] = (sh - 1) / T(0.02);
    if (pr.has_ctarget)
        for (int k = 0; k < 3; k++) r[row++] = (p[k] - T(pr.ctarget[k])) / T(pr.ctarget_sigma[k]);
    for (int a = 0; a < pr.n_anchor; a++) {
        int kind = pr.anchor_kind[a], fl = pr.anchor_flight[a];
        T x, y;
        if (kind == ANCHOR_BOUNCE) {
            int o = pr.anchor_ordinal[a];
            if (o >= fo[fl].nb) {
                r[row++] = T(0);
                r[row++] = T(0);
                continue;
            }
            x = fo[fl].bxy[2 * o];
            y = fo[fl].bxy[2 * o + 1];
        } else if (kind == ANCHOR_CONTACT) {
            if (fl == 0) {
                x = p[0];
                y = p[1];
            } else {
                x = fo[fl - 1].end_pos[0];
                y = fo[fl - 1].end_pos[1];
            }
        } else {
            x = fo[n - 1].end_pos[0];
            y = fo[n - 1].end_pos[1];
        }
        r[row++] = (x - T(pr.anchor_xy[2 * a])) / T(pr.anchor_sigma[2 * a]);
        r[row++] = (y - T(pr.anchor_xy[2 * a + 1])) / T(pr.anchor_sigma[2 * a + 1]);
    }
    for (int e = 0; e < pr.n_ep; e++) {
        const FlightOut<T> &f = fo[pr.ep_flight[e]];
        int o = pr.ep_ordinal[e];
        r[row++] = o >= f.nb ? T(0) : (f.bframe[o] - T(pr.ep_frame[e])) / T(pr.ep_sigma[e]);
    }
    if (pr.has_cue) {
        T u = ((p[0] - T(pr.cue_root[0])) * T(pr.cue_axis[0]) + (p[1] - T(pr.cue_root[1])) * T(pr.cue_axis[1])) /
              T(pr.cue_sigma);
        T loss = fabs(u) <= T(1) ? u * u : 2 * fabs(u) - 1;
        r[row++] = T(pr.cue_weight) * T((u > T(0)) - (u < T(0))) * sqrt(loss);
    }
    for (int k = 0; k < row; k++)
        if (!isfinite(r[k])) return false;
    /* inequality rows (penalty form of the SLSQP constraints) */
    if (pr.use_term_pen) {
        T sl[3] = {T(1), T(1), T(1)};
        bool failed = false;
        if (pr.term_kind == 3) {
            /* terminal_feasibility._net_stop_slack */
            const FlightOut<T> &f = fo[n - 1];
            T x, y, z, when, tape;
            if (f.n_hits) {
                x = f.hit_x[0], y = f.hit_x[1], z = f.hit_x[2], when = f.hit_frame, tape = f.hit_tape;
            } else {
                x = f.end_pos[0], y = f.end_pos[1], z = f.end_pos[2], when = T(pr.contact_frames[n]);
                tape = knot_tape_height(pr, x);
            }
            T width = T(6.4) - fabs(x - T(5.485));
            T plane = T(0.05) - fabs(y - T(11.885));
            sl[0] = fmin(plane, width);
            sl[1] = fmin(z - (c.R - T(0.02)), tape + c.R + T(0.03) - z);
            sl[2] = pr.has_stop_target ? T(2) - fabs(when - T(pr.stop_target)) : T(1);
        }
        if (pr.term_kind == 2) {
            const FlightOut<T> &f = fo[n - 1];
            int need = pr.n_exp[n - 1];
            if (f.nb < need) {
                failed = true;
            } else {
                T t = f.bframe[need - 1], supplied = T(pr.exp_frames[(n - 1) * MAX_EXP + need - 1]);
                sl[0] = T(pr.rebound_first) - (t + c.DWELL * T(pr.fps));
                sl[1] = t - (supplied - T(2));
                sl[2] = supplied + T(2) - t;
            }
        }
        if (pr.term_kind == 1) {
            const FlightOut<T> &f = fo[n - 1];
            int need = pr.n_exp[n - 1];
            if (!f.ext_ok || f.nb_ext < need) {
                failed = true;
            } else {
                T t = f.bframe_ext[need - 1], end = T(pr.contact_frames[n]);
                sl[0] = t + c.DWELL * T(pr.fps) - T(pr.last_frame);
                sl[1] = t - (end - 1);
                sl[2] = end + 1 - t;
            }
        }
        for (int k = 0; k < 3; k++) {
            T margin = (k == 0 && pr.term_kind != 2) ? T(pr.term_margin0) : T(0);
            T v = failed ? T(-1e6) : sl[k] - T(1e-5) - margin;
            if (raw) raw[k] = v;
            r[row++] = fmin(v, T(0)) / T(0.01);
        }
    }
    if (pr.use_dir_pen) {
        for (int w = 0; w < pr.nwin; w++) {
            T sum = T(0);
            int cnt = pr.win_hi[w] - pr.win_lo[w];
            for (int o = pr.win_lo[w]; o < pr.win_hi[w]; o++)
                sum += image[2 * o] * image[2 * o] + image[2 * o + 1] * image[2 * o + 1];
            T slack = T(pr.dir_limit2) - sum / T(cnt);
            if (raw) raw[3 * pr.use_term_pen + w] = slack;
            r[row++] = sqrt(fmax(-slack, T(0)));
        }
    }
    return true;
}

/* Mixed loss cost (double accumulation): soft-L1 (f_scale 2) on image rows, quadratic elsewhere. */
template <typename T> __device__ double cost_of(const Problem &pr, const T *r, int rows) {
    double total = 0.0;
    int nimg = pr.soft_rows;
    for (int k = 0; k < rows; k++) {
        T v = r[k];
        if (k < nimg) {
            T z = (v / 2) * (v / 2);
            /* 4 (sqrt(1 + z) - 1) without cancellation */
            total += double(T(4) * z / (sqrt(T(1) + z) + T(1)));
        } else {
            total += double(T(0.5) * v * v);
        }
    }
    return total;
}

template <typename T> __device__ __forceinline__ Consts<T> consts_of(const Problem &pr) {
    Consts<T> c;
    c.G = T(pr.phys[0]);
    c.K = T(pr.phys[1]);
    c.C_DRAG = T(pr.phys[2]);
    c.LIFT = T(pr.phys[3]);
    c.DECAY = T(pr.phys[4]);
    c.R = T(pr.phys[5]);
    c.DWELL = T(pr.phys[6]);
    return c;
}

/* ------------------------------------------------------------------ evaluation kernel */

template <typename T>
__device__ void eval_one(const Problem *probs, const int *prob_index, const double *qs, int count, int m_stride,
                         double *r_out, double *cost_out, int *ok_out, double *workspaces) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    const Problem &pr = probs[prob_index[t]];
    Consts<T> c = consts_of<T>(pr);
    T *r = reinterpret_cast<T *>(r_out + (size_t)t * m_stride);
    /* raw constraint values follow the M rows when the host left room for them */
    const int nraw = 3 * pr.use_term_pen + pr.nwin * pr.use_dir_pen;
    T *raw = m_stride >= pr.M + nraw ? r + pr.M : nullptr;
    Workspace *ws = reinterpret_cast<Workspace *>(workspaces + (size_t)t * WS_DOUBLES);
    bool ok = residual<T>(pr, c, qs + (size_t)t * MAX_P, r, ws, raw);
    ok_out[t] = ok;
    cost_out[2 * t] = ok ? cost_of<T>(pr, r, pr.M_objective) : 1e12;
    cost_out[2 * t + 1] = ok ? cost_of<T>(pr, r, pr.M) : 1e12;
    if (sizeof(T) == sizeof(float)) {
        /* widen in place, back to front */
        double *d = r_out + (size_t)t * m_stride;
        for (int k = pr.M + (raw ? nraw : 0) - 1; k >= 0; k--) d[k] = double(r[k]);
    }
}

extern "C" __global__ void eval_kernel64(const Problem *probs, const int *prob_index, const double *qs, int count,
                                         int m_stride, double *r_out, double *cost_out, int *ok_out,
                                         double *workspaces) {
    eval_one<double>(probs, prob_index, qs, count, m_stride, r_out, cost_out, ok_out, workspaces);
}

extern "C" __global__ void eval_kernel32(const Problem *probs, const int *prob_index, const double *qs, int count,
                                         int m_stride, double *r_out, double *cost_out, int *ok_out,
                                         double *workspaces) {
    eval_one<float>(probs, prob_index, qs, count, m_stride, r_out, cost_out, ok_out, workspaces);
}

/* ------------------------------------------------------------------ LM solve kernel */

__device__ bool cholesky_solve(double *A, double *b, int n) {
    for (int j = 0; j < n; j++) {
        double d = A[j * n + j];
        for (int k = 0; k < j; k++) d -= A[j * n + k] * A[j * n + k];
        if (!(d > 0)) return false;
        d = sqrt(d);
        A[j * n + j] = d;
        for (int i = j + 1; i < n; i++) {
            double s = A[i * n + j];
            for (int k = 0; k < j; k++) s -= A[i * n + k] * A[j * n + k];
            A[i * n + j] = s / d;
        }
    }
    for (int i = 0; i < n; i++) {
        double s = b[i];
        for (int k = 0; k < i; k++) s -= A[i * n + k] * b[k];
        b[i] = s / A[i * n + i];
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = b[i];
        for (int k = i + 1; k < n; k++) s -= A[k * n + i] * b[k];
        b[i] = s / A[i * n + i];
    }
    return true;
}

#define NBUF (2 * MAX_P + 1)

struct Shared {
    double q[MAX_P];
    double h[MAX_P];
    double *JtJ; /* per-block global scratch (MAX_P^2 no longer fits shared memory) */
    double g[MAX_P];
    int frozen[MAX_P];
    int col_ok[MAX_P];
    double trial_cost[NTRIALS];
    double lambda, cur_cost, first_cost;
    int stop, iterations, evaluations, small_steps, status, best;
    long long cycles[4];
};

/* One Levenberg-Marquardt phase in precision T. Buffers: `base` (accepted residual, T) and
 * NBUF per-block buffers of m_stride doubles each (used as T); per-thread Cholesky buffers. */
template <typename T, int BLOCK>
__device__ void lm_phase(const Problem &pr, const Options &opt, Shared &sh, double *buffers, double *chol,
                         int max_iter, double ftol, bool central) {
    const int tid = threadIdx.x;
    const Consts<T> c = consts_of<T>(pr);
    const int P = pr.P, M = pr.M;
    T *base_r = reinterpret_cast<T *>(buffers);
    auto buf = [&](int k) -> T * { return reinterpret_cast<T *>(buffers + (size_t)(k + 1) * opt.m_stride); };
    double *my_A = chol + (size_t)tid * (opt.p_stride + WS_DOUBLES);
    Workspace *ws = reinterpret_cast<Workspace *>(my_A + opt.p_stride);

    /* base evaluation (cost in this precision) */
    if (tid == 0) {
        bool ok = residual<T>(pr, c, sh.q, base_r, ws);
        sh.cur_cost = ok ? cost_of<T>(pr, base_r, M) : 1e12;
        if (sh.evaluations == 0) sh.first_cost = sh.cur_cost;
        sh.evaluations += 1;
        sh.stop = ok ? 0 : 1;
        if (!ok) sh.status = -1;
        sh.small_steps = 0;
        sh.iterations = 0;
    }
    __syncthreads();
    const int nimg = pr.soft_rows;
    const int ncol = central ? 2 * P : P;
    const double eps = sizeof(T) == sizeof(float) ? 1.1920928955078125e-07 : 2.220446049250313e-16;
    const double hrel = central ? cbrt(eps) : sqrt(eps);
    while (!sh.stop) {
        long long c0 = clock64();
        /* 1. difference columns */
        for (int e = tid; e < ncol; e += BLOCK) {
            int j = central ? e / 2 : e;
            int sign = central ? (e % 2 ? -1 : 1) : 1;
            double qj = sh.q[j];
            double step = hrel * fmax(1.0, fabs(qj));
            bool fixed = pr.lo[j] == pr.hi[j];
            if (!central && qj + step > pr.hi[j]) step = -step;
            double *qq = ws->qq;
            for (int k = 0; k < P; k++) qq[k] = sh.q[k];
            double moved = qj + sign * step;
            if (central) moved = fmin(fmax(moved, pr.lo[j]), pr.hi[j]);
            qq[j] = moved;
            bool ok = !fixed && residual<T>(pr, c, qq, buf(e), ws);
            if (sign > 0) {
                sh.h[j] = moved - qj;
                sh.col_ok[j] = ok;
            }
            if (!central || sign < 0) {
                /* recorded by the plus thread; the minus thread records its own step below */
            }
            if (central && sign < 0) {
                /* store the minus step in the first slot of the buffer tail (as a double) */
                buffers[(size_t)(e + 1) * opt.m_stride + opt.m_stride - 1] = moved - qj;
                buffers[(size_t)(e + 1) * opt.m_stride + opt.m_stride - 2] = ok ? 1.0 : 0.0;
            }
        }
        if (tid == 0) sh.evaluations += ncol;
        __syncthreads();
        for (int k = tid; central && k < P; k += BLOCK) { /* P may exceed the block */
            double ok_minus = buffers[(size_t)(2 * k + 2) * opt.m_stride + opt.m_stride - 2];
            if (ok_minus == 0.0) sh.col_ok[k] = 0;
        }
        __syncthreads();
        long long c1 = clock64();
        /* 2a. robust row weights (scipy scale_for_robust_loss_function): sqrt(J scale) and the
         * scaled residual, once per row */
        T *sw = reinterpret_cast<T *>(buffers + (size_t)(NBUF + 1) * opt.m_stride);
        T *fr = sw + M;
        for (int k = tid; k < M; k += BLOCK) {
            T rk = base_r[k];
            if (k < nimg) {
                T z = (rk / 2) * (rk / 2);
                T root = sqrt(T(1) + z);
                T rho1 = T(1) / root;
                T js = fmax(rho1 - z / ((T(1) + z) * root), T(1e-30));
                T sq = sqrt(js);
                sw[k] = sq;
                fr[k] = rk * rho1 / sq;
            } else {
                sw[k] = T(1);
                fr[k] = rk;
            }
        }
        __syncthreads();
        /* 2b. weighted Jacobian columns, in place of the plus buffers */
        for (int j = tid; j < P; j += BLOCK) {
            T *pj = buf(central ? 2 * j : j);
            if (!sh.col_ok[j]) continue;
            const T *mj = central ? buf(2 * j + 1) : base_r;
            double dj = central ? sh.h[j] - buffers[(size_t)(2 * j + 2) * opt.m_stride + opt.m_stride - 1] : sh.h[j];
            T inv = T(1.0 / dj);
            for (int k = 0; k < M; k++) pj[k] = sw[k] * (pj[k] - mj[k]) * inv;
        }
        __syncthreads();
        /* 2c. J^T J and J^T r */
        for (int e = tid; e < P * P + P; e += BLOCK) {
            int i, j;
            bool grad = e >= P * P;
            if (grad) {
                i = e - P * P;
                j = i;
            } else {
                i = e / P;
                j = e % P;
                if (j < i) continue;
            }
            T s = T(0);
            if (sh.col_ok[i] && sh.col_ok[j]) {
                const T *ji = buf(central ? 2 * i : i);
                const T *jj = grad ? fr : buf(central ? 2 * j : j);
                for (int k = 0; k < M; k++) s += ji[k] * jj[k];
            }
            if (grad)
                sh.g[i] = double(s);
            else {
                sh.JtJ[i * P + j] = double(s);
                sh.JtJ[j * P + i] = double(s);
            }
        }
        __syncthreads();
        for (int k = tid; k < P; k += BLOCK) {
            bool fixed = pr.lo[k] == pr.hi[k] || !sh.col_ok[k];
            bool at_lo = sh.q[k] <= pr.lo[k] && sh.g[k] > 0;
            bool at_hi = sh.q[k] >= pr.hi[k] && sh.g[k] < 0;
            sh.frozen[k] = fixed || at_lo || at_hi;
        }
        __syncthreads();
        long long c2 = clock64();
        /* 3. parallel damping sweep: each of the first NTRIALS threads solves with its own lambda */
        if (tid < NTRIALS) {
            double lam = sh.lambda * pow(10.0, (tid - 20) * 0.25);
            double *rhs = ws->rhs;
            for (int i = 0; i < P; i++) {
                for (int j = 0; j < P; j++) {
                    double a = (sh.frozen[i] || sh.frozen[j]) ? (i == j ? 1.0 : 0.0) : sh.JtJ[i * P + j];
                    my_A[i * P + j] = a;
                }
                if (!sh.frozen[i]) my_A[i * P + i] += lam * fmax(sh.JtJ[i * P + i], 1e-12);
                rhs[i] = sh.frozen[i] ? 0.0 : -sh.g[i];
            }
            bool ok = cholesky_solve(my_A, rhs, P);
            double cst = INFINITY;
            if (ok) {
                bool moved = false;
                double *qq = my_A + P * P;
                for (int k = 0; k < P; k++) {
                    double v = fmin(fmax(sh.q[k] + rhs[k], pr.lo[k]), pr.hi[k]);
                    moved = moved || v != sh.q[k];
                    qq[k] = v;
                }
                if (moved && residual<T>(pr, c, qq, buf(tid), ws)) cst = cost_of<T>(pr, buf(tid), M);
            }
            sh.trial_cost[tid] = cst;
        }
        __syncthreads();
        long long c3 = clock64();
        if (tid == 0) {
            sh.cycles[0] += c1 - c0;
            sh.cycles[1] += c2 - c1;
            sh.cycles[2] += c3 - c2;
            sh.evaluations += NTRIALS;
            int arg = -1;
            double bc = sh.cur_cost;
            for (int k = 0; k < NTRIALS; k++)
                if (sh.trial_cost[k] < bc) {
                    bc = sh.trial_cost[k];
                    arg = k;
                }
            sh.best = arg;
            sh.iterations++;
            if (arg < 0) {
                sh.stop = 1;
                sh.status = 0;
            } else {
                double rel = (sh.cur_cost - bc) / fmax(sh.cur_cost, 1e-300);
                sh.cur_cost = bc;
                sh.lambda = fmin(fmax(sh.lambda * pow(10.0, (arg - 20) * 0.25), 1e-12), 1e12);
                sh.small_steps = rel < ftol ? sh.small_steps + 1 : 0;
                if (sh.small_steps >= opt.small_steps_to_stop) {
                    sh.stop = 1;
                    sh.status = 0;
                }
                if (sh.iterations >= max_iter) {
                    sh.stop = 1;
                    sh.status = 1;
                }
            }
        }
        __syncthreads();
        if (sh.best >= 0) {
            const double *winner_q = chol + (size_t)sh.best * (opt.p_stride + WS_DOUBLES) + P * P;
            const T *winner_r = buf(sh.best);
            for (int k = tid; k < P; k += BLOCK) sh.q[k] = winner_q[k];
            for (int k = tid; k < M; k += BLOCK) base_r[k] = winner_r[k];
        }
        __syncthreads();
    }
}

template <int BLOCK>
__device__ __forceinline__ void lm_body(const Problem *probs, const int *prob_index, const double *seeds,
                                        Options opt, double *scratch, double *chol_scratch, Result *results) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const Problem &pr = probs[prob_index[b]];
    const int P = pr.P;
    double *buffers = scratch + (size_t)b * (NBUF + 3) * opt.m_stride;
    double *chol = chol_scratch + (size_t)b * (BLOCK + 1) * (opt.p_stride + WS_DOUBLES);
    Workspace *ws0 = reinterpret_cast<Workspace *>(chol + opt.p_stride); /* thread 0's */
    __shared__ Shared sh;
    for (int k = tid; k < P; k += BLOCK) /* P may exceed the block (10+ flights) */
        sh.q[k] = fmin(fmax(seeds[(size_t)b * MAX_P + k], pr.lo[k]), pr.hi[k]);
    if (tid == 0) {
        sh.JtJ = chol + (size_t)BLOCK * (opt.p_stride + WS_DOUBLES);
        for (int k = 0; k < 4; k++) sh.cycles[k] = 0;
        sh.lambda = opt.lambda0;
        sh.cur_cost = sh.first_cost = 0.0; /* a finish-only launch (max_iter 0) reports them unset */
        sh.evaluations = 0;
        sh.status = 1;
    }
    __syncthreads();
    /* initial cost in float64 */
    if (tid == 0 && opt.report64) {
        Consts<double> c = consts_of<double>(pr);
        bool ok = residual<double>(pr, c, sh.q, reinterpret_cast<double *>(buffers), ws0);
        results[b].cost_initial = ok ? cost_of<double>(pr, reinterpret_cast<double *>(buffers), pr.M) : 1e12;
    }
    __syncthreads();
    int it32 = 0, it64 = 0;
    if (opt.max_iter > 0) {
        lm_phase<float, BLOCK>(pr, opt, sh, buffers, chol, opt.max_iter, opt.ftol, opt.central32 != 0);
        it32 = sh.iterations;
    }
    __syncthreads();
    if (tid == 0) {
        if (opt.report64) {
            Consts<double> c = consts_of<double>(pr);
            bool ok = residual<double>(pr, c, sh.q, reinterpret_cast<double *>(buffers), ws0);
            results[b].cost_search = ok ? cost_of<double>(pr, reinterpret_cast<double *>(buffers), pr.M) : 1e12;
            sh.status = ok ? sh.status : -1;
        } else {
            results[b].cost_search = sh.cur_cost;
            results[b].cost_initial = sh.first_cost;
        }
        sh.lambda = fmax(sh.lambda, 1e-6);
    }
    __syncthreads();
    if (opt.max_iter64 > 0 && sh.status != -1) {
        lm_phase<double, BLOCK>(pr, opt, sh, buffers, chol, opt.max_iter64, opt.ftol64, false);
        it64 = sh.iterations;
    }
    __syncthreads();
    for (int k = tid; k < P; k += BLOCK) results[b].q[k] = sh.q[k];
    if (tid == 0) {
        if (opt.report64 || opt.max_iter64 > 0) {
            Consts<double> c = consts_of<double>(pr);
            double *r = reinterpret_cast<double *>(buffers);
            bool ok = residual<double>(pr, c, sh.q, r, ws0);
            results[b].cost_final = ok ? cost_of<double>(pr, r, pr.M) : 1e12;
            results[b].objective_final = ok ? cost_of<double>(pr, r, pr.M_objective) : 1e12;
        } else {
            const float *r = reinterpret_cast<const float *>(buffers);
            bool ok = sh.status != -1;
            results[b].cost_final = ok ? sh.cur_cost : 1e12;
            results[b].objective_final = ok ? cost_of<float>(pr, r, pr.M_objective) : 1e12;
        }
        results[b].iterations = it32;
        results[b].iterations64 = it64;
        results[b].evaluations = sh.evaluations;
        results[b].status = sh.status;
        for (int k = 0; k < 4; k++) results[b].cycles[k] = sh.cycles[k];
    }
}

extern "C" __global__ void __launch_bounds__(NTHREADS)
    lm_kernel(const Problem *probs, const int *prob_index, const double *seeds, Options opt, double *scratch,
              double *chol_scratch, Result *results) {
    lm_body<NTHREADS>(probs, prob_index, seeds, opt, scratch, chol_scratch, results);
}

extern "C" __global__ void __launch_bounds__(2 * NTHREADS)
    lm_kernel_wide(const Problem *probs, const int *prob_index, const double *seeds, Options opt, double *scratch,
                   double *chol_scratch, Result *results) {
    lm_body<2 * NTHREADS>(probs, prob_index, seeds, opt, scratch, chol_scratch, results);
}

extern "C" int problem_size() { return (int)sizeof(Problem); }
extern "C" int result_size() { return (int)sizeof(Result); }
extern "C" int options_size() { return (int)sizeof(Options); }

/* ------------------------------------------------------------------ host entry points */

/* Wait for kernels by blocking, not spinning: a waiting host thread otherwise burns a CPU core
 * for the whole GPU solve (measured: 2.30 CPU-s per 2.32 s solve). Best effort: an already
 * active context keeps its flags. */
static void use_blocking_sync() {
    unsigned int flags = 0;
    if (cudaGetDeviceFlags(&flags) == cudaSuccess && (flags & cudaDeviceScheduleMask) == cudaDeviceScheduleBlockingSync)
        return;
    cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    cudaGetLastError(); /* clear cudaErrorSetOnActiveProcess */
}

static int check(cudaError_t e, char *message) {
    if (e != cudaSuccess) {
        if (message) snprintf(message, 256, "%s", cudaGetErrorString(e));
        /* clear a non-sticky error so the next call's launch check does not report it again */
        cudaGetLastError();
        return 1;
    }
    return 0;
}

/* Every host entry point works on this host thread's own default stream, with stream-ordered
 * allocations: launches from different threads of one process (the fit server's dispatcher pool)
 * run concurrently on the card instead of serialising on device-wide synchronisation. Within a
 * thread the order of operations is unchanged, so every result is the same. */
static void release(void *pointer) {
    if (pointer) cudaFreeAsync(pointer, cudaStreamPerThread);
}

/* Solve `nseeds` problems-by-seed in one launch. `timing[0]` = kernel milliseconds,
 * `timing[1]` = total milliseconds including allocation and transfers. */
extern "C" int s6_solve(int device, const Problem *h_probs, int nprob, const int *h_index, const double *h_seeds,
                        int nseeds, Options opt, Result *h_results, double *timing, char *message) {
    cudaEvent_t t0, t1, t2, t3;
    Problem *d_probs = nullptr;
    int *d_index = nullptr;
    double *d_seeds = nullptr, *d_scratch = nullptr, *d_chol = nullptr;
    Result *d_results = nullptr;
    size_t scratch = (size_t)nseeds * (NBUF + 3) * opt.m_stride * sizeof(double);
    /* TENNIS_S6_GPU_FIT_BLOCK=128 (efficiency-r3, default 64): the wide block for launches whose
     * float32 search has more central columns (2P) than 64 threads; same answers */
    const char *wide_text = getenv("TENNIS_S6_GPU_FIT_BLOCK");
    int max_p = 0;
    for (int k = 0; k < nprob; k++) max_p = h_probs[k].P > max_p ? h_probs[k].P : max_p;
    const bool wide = wide_text && atoi(wide_text) == 2 * NTHREADS && opt.max_iter > 0 &&
                      opt.central32 && 2 * max_p > NTHREADS;
    const int block = wide ? 2 * NTHREADS : NTHREADS;
    size_t chol = (size_t)nseeds * (block + 1) * (opt.p_stride + WS_DOUBLES) * sizeof(double);
    int rc = 1;
    if (check(cudaSetDevice(device), message)) return 1;
    use_blocking_sync();
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventCreate(&t2);
    cudaEventCreate(&t3);
    cudaEventRecord(t0, cudaStreamPerThread);
    if (check(cudaMallocAsync(&d_probs, sizeof(Problem) * nprob, cudaStreamPerThread), message)) goto done;
    if (check(cudaMallocAsync(&d_index, sizeof(int) * nseeds, cudaStreamPerThread), message)) goto done;
    if (check(cudaMallocAsync(&d_seeds, sizeof(double) * MAX_P * nseeds, cudaStreamPerThread), message)) goto done;
    if (check(cudaMallocAsync(&d_scratch, scratch, cudaStreamPerThread), message)) goto done;
    if (check(cudaMallocAsync(&d_chol, chol, cudaStreamPerThread), message)) goto done;
    if (check(cudaMallocAsync(&d_results, sizeof(Result) * nseeds, cudaStreamPerThread), message)) goto done;
    cudaMemcpyAsync(d_probs, h_probs, sizeof(Problem) * nprob, cudaMemcpyHostToDevice, cudaStreamPerThread);
    cudaMemcpyAsync(d_index, h_index, sizeof(int) * nseeds, cudaMemcpyHostToDevice, cudaStreamPerThread);
    cudaMemcpyAsync(d_seeds, h_seeds, sizeof(double) * MAX_P * nseeds, cudaMemcpyHostToDevice, cudaStreamPerThread);
    /* q is written up to each problem's P: zero the rest (recycled stream-ordered memory) */
    cudaMemsetAsync(d_results, 0, sizeof(Result) * nseeds, cudaStreamPerThread);
    cudaEventRecord(t1, cudaStreamPerThread);
    if (wide)
        lm_kernel_wide<<<nseeds, block, 0, cudaStreamPerThread>>>(d_probs, d_index, d_seeds, opt, d_scratch, d_chol,
                                                                  d_results);
    else
        lm_kernel<<<nseeds, NTHREADS, 0, cudaStreamPerThread>>>(d_probs, d_index, d_seeds, opt, d_scratch, d_chol,
                                                                d_results);
    cudaEventRecord(t2, cudaStreamPerThread);
    if (check(cudaGetLastError(), message)) goto done;
    if (check(cudaStreamSynchronize(cudaStreamPerThread), message)) goto done;
    cudaMemcpyAsync(h_results, d_results, sizeof(Result) * nseeds, cudaMemcpyDeviceToHost, cudaStreamPerThread);
    cudaEventRecord(t3, cudaStreamPerThread);
    cudaEventSynchronize(t3);
    {
        float a = 0, b = 0;
        cudaEventElapsedTime(&a, t1, t2);
        cudaEventElapsedTime(&b, t0, t3);
        timing[0] = a;
        timing[1] = b;
    }
    rc = 0;
done:
    release(d_probs);
    release(d_index);
    release(d_seeds);
    release(d_scratch);
    release(d_chol);
    release(d_results);
    return rc;
}

/* Evaluate residual rows and costs at `count` scaled points (parity checks); precision 32/64. */
extern "C" int s6_eval(int device, int precision, const Problem *h_probs, int nprob, const int *h_index,
                       const double *h_qs, int count, int m_stride, double *h_r, double *h_cost, int *h_ok,
                       char *message) {
    Problem *d_probs = nullptr;
    int *d_index = nullptr, *d_ok = nullptr;
    double *d_qs = nullptr, *d_r = nullptr, *d_cost = nullptr, *d_ws = nullptr;
    int rc = 1;
    if (check(cudaSetDevice(device), message)) return 1;
    use_blocking_sync();
    if (check(cudaMallocAsync(&d_probs, sizeof(Problem) * nprob, cudaStreamPerThread), message)) goto done;
    if (check(cudaMallocAsync(&d_index, sizeof(int) * count, cudaStreamPerThread), message)) goto done;
    if (check(cudaMallocAsync(&d_qs, sizeof(double) * MAX_P * count, cudaStreamPerThread), message)) goto done;
    if (check(cudaMallocAsync(&d_r, sizeof(double) * (size_t)m_stride * count, cudaStreamPerThread), message)) goto done;
    if (check(cudaMallocAsync(&d_cost, sizeof(double) * 2 * count, cudaStreamPerThread), message)) goto done;
    if (check(cudaMallocAsync(&d_ok, sizeof(int) * count, cudaStreamPerThread), message)) goto done;
    if (check(cudaMallocAsync(&d_ws, sizeof(double) * WS_DOUBLES * count, cudaStreamPerThread), message)) goto done;
    cudaMemcpyAsync(d_probs, h_probs, sizeof(Problem) * nprob, cudaMemcpyHostToDevice, cudaStreamPerThread);
    cudaMemcpyAsync(d_index, h_index, sizeof(int) * count, cudaMemcpyHostToDevice, cudaStreamPerThread);
    cudaMemcpyAsync(d_qs, h_qs, sizeof(double) * MAX_P * count, cudaMemcpyHostToDevice, cudaStreamPerThread);
    /* a point whose residual fails stops writing its row: zero it (recycled memory) */
    cudaMemsetAsync(d_r, 0, sizeof(double) * (size_t)m_stride * count, cudaStreamPerThread);
    if (precision == 32)
        eval_kernel32<<<(count + 63) / 64, 64, 0, cudaStreamPerThread>>>(d_probs, d_index, d_qs, count, m_stride, d_r, d_cost, d_ok, d_ws);
    else
        eval_kernel64<<<(count + 63) / 64, 64, 0, cudaStreamPerThread>>>(d_probs, d_index, d_qs, count, m_stride, d_r, d_cost, d_ok, d_ws);
    if (check(cudaGetLastError(), message)) goto done;
    if (check(cudaStreamSynchronize(cudaStreamPerThread), message)) goto done;
    cudaMemcpyAsync(h_r, d_r, sizeof(double) * (size_t)m_stride * count, cudaMemcpyDeviceToHost, cudaStreamPerThread);
    cudaMemcpyAsync(h_cost, d_cost, sizeof(double) * 2 * count, cudaMemcpyDeviceToHost, cudaStreamPerThread);
    cudaMemcpyAsync(h_ok, d_ok, sizeof(int) * count, cudaMemcpyDeviceToHost, cudaStreamPerThread);
    if (check(cudaStreamSynchronize(cudaStreamPerThread), message)) goto done;
    rc = 0;
done:
    release(d_probs);
    release(d_index);
    release(d_qs);
    release(d_r);
    release(d_cost);
    release(d_ok);
    release(d_ws);
    return rc;
}

/* Spin-package unit harness (spin-integration lane): ``bounce`` (measured law, scales, lateral
 * kick) and ``decode_spin`` on n independent states, for the CPU-vs-GPU fixture table. Rows:
 * states[k] = vb(3) wb(3) sv sh spin(3) flight; out[k] = vout(3) wout(3) ok decoded(3). */
template <typename T>
__global__ void unit_kernel(const Problem *pr, const double *states, int n, double *out) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const double *s = states + 12 * k;
    double *o = out + 10 * k;
    const Consts<T> c = consts_of<T>(*pr);
    T vb[3] = {T(s[0]), T(s[1]), T(s[2])}, wb[3] = {T(s[3]), T(s[4]), T(s[5])};
    T vout[3], wout[3];
    const bool ok = bounce(*pr, c, vb, wb, T(s[6]), T(s[7]), vout, wout);
    T spin[3] = {T(s[8]), T(s[9]), T(s[10])}, cpar[3];
    decode_spin(*pr, int(s[11]), spin, cpar);
    for (int a = 0; a < 3; a++) {
        o[a] = ok ? double(vout[a]) : 0.0;
        o[3 + a] = ok ? double(wout[a]) : 0.0;
        o[7 + a] = double(cpar[a]);
    }
    o[6] = ok ? 1.0 : 0.0;
}

extern "C" int s6_unit(int device, int precision, const Problem *h_prob, const double *h_states, int n,
                       double *h_out, char *message) {
    Problem *d_prob = nullptr;
    double *d_states = nullptr, *d_out = nullptr;
    int rc = 1;
    if (check(cudaSetDevice(device), message)) return 1;
    if (check(cudaMalloc(&d_prob, sizeof(Problem)), message)) goto done;
    if (check(cudaMalloc(&d_states, sizeof(double) * 12 * n), message)) goto done;
    if (check(cudaMalloc(&d_out, sizeof(double) * 10 * n), message)) goto done;
    cudaMemcpy(d_prob, h_prob, sizeof(Problem), cudaMemcpyHostToDevice);
    cudaMemcpy(d_states, h_states, sizeof(double) * 12 * n, cudaMemcpyHostToDevice);
    if (precision == 32)
        unit_kernel<float><<<(n + 127) / 128, 128>>>(d_prob, d_states, n, d_out);
    else
        unit_kernel<double><<<(n + 127) / 128, 128>>>(d_prob, d_states, n, d_out);
    if (check(cudaGetLastError(), message)) goto done;
    if (check(cudaDeviceSynchronize(), message)) goto done;
    cudaMemcpy(h_out, d_out, sizeof(double) * 10 * n, cudaMemcpyDeviceToHost);
    rc = 0;
done:
    if (d_prob) cudaFree(d_prob);
    if (d_states) cudaFree(d_states);
    if (d_out) cudaFree(d_out);
    return rc;
}

/* Occupancy facts for throughput reports: info[0] registers/thread, [1] static shared bytes,
 * [2] local (stack) bytes/thread, [3] max resident blocks per SM, [4] SM count, [5] threads/block. */
extern "C" int kernel_info(int device, int *info, char *message) {
    cudaFuncAttributes attr;
    if (check(cudaSetDevice(device), message)) return 1;
    use_blocking_sync();
    if (check(cudaFuncGetAttributes(&attr, lm_kernel), message)) return 1;
    int blocks = 0, sms = 0;
    if (check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, lm_kernel, NTHREADS, 0), message)) return 1;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    info[0] = attr.numRegs;
    info[1] = (int)attr.sharedSizeBytes;
    info[2] = (int)attr.localSizeBytes;
    info[3] = blocks;
    info[4] = sms;
    info[5] = NTHREADS;
    return 0;
}
