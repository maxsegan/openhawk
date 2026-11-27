/* Free-flight steps of measured_dynamics.integrate, in C.
 *
 * Exactly the double-precision arithmetic of fast_flight.derivatives / rk4_step / exceeds,
 * operation for operation and in the same order (compiled with -ffp-contract=off and no
 * fast-math, so no fused or reassociated operation). It only advances ordinary steps: any step
 * that needs Python's decision (a state near a search-bound threshold, a bound exceeded, a
 * nonfinite step, or a descending ground crossing) is left untaken and reported, and Python
 * runs that step itself. test_fast_flight_native.py asserts bit equality with the Python loop.
 */
#include <math.h>

enum { FF_END = 0, FF_STOP = 1, FF_CAPACITY = 2 };

/* consts: G, K, C_DRAG, LIFT_SCALE, SPIN_DECAY */
static void derivatives(const double *c, double vx, double vy, double vz, double wx, double wy,
                        double wz, double *out) {
    double vmag = sqrt(vx * vx + vy * vy + vz * vz);
    double wmag = sqrt(wx * wx + wy * wy + wz * wz);
    double ax = 0.0;
    double ay = 0.0;
    double az = -c[0];
    if (vmag > 1e-12) {
        double drag_scale = -c[1] * c[2] * vmag;
        ax += drag_scale * vx;
        ay += drag_scale * vy;
        az += drag_scale * vz;
        if (wmag > 1e-12) {
            ax += c[3] * (wy * vz - wz * vy);
            ay += c[3] * (wz * vx - wx * vz);
            az += c[3] * (wx * vy - wy * vx);
        }
    }
    double spin_scale = c[4] * vmag;
    out[0] = ax;
    out[1] = ay;
    out[2] = az;
    out[3] = spin_scale * wx;
    out[4] = spin_scale * wy;
    out[5] = spin_scale * wz;
}

static void rk4_step(const double *c, const double *s, double dt, double *n) {
    double px = s[0], py = s[1], pz = s[2], vx = s[3], vy = s[4], vz = s[5];
    double wx = s[6], wy = s[7], wz = s[8];
    double d1[6], d2[6], d3[6], d4[6];
    derivatives(c, vx, vy, vz, wx, wy, wz, d1);

    double m1vx = vx + d1[0] * dt / 2;
    double m1vy = vy + d1[1] * dt / 2;
    double m1vz = vz + d1[2] * dt / 2;
    double m1wx = wx + d1[3] * dt / 2;
    double m1wy = wy + d1[4] * dt / 2;
    double m1wz = wz + d1[5] * dt / 2;
    derivatives(c, m1vx, m1vy, m1vz, m1wx, m1wy, m1wz, d2);

    double m2vx = vx + d2[0] * dt / 2;
    double m2vy = vy + d2[1] * dt / 2;
    double m2vz = vz + d2[2] * dt / 2;
    double m2wx = wx + d2[3] * dt / 2;
    double m2wy = wy + d2[4] * dt / 2;
    double m2wz = wz + d2[5] * dt / 2;
    derivatives(c, m2vx, m2vy, m2vz, m2wx, m2wy, m2wz, d3);

    double evx = vx + d3[0] * dt;
    double evy = vy + d3[1] * dt;
    double evz = vz + d3[2] * dt;
    double ewx = wx + d3[3] * dt;
    double ewy = wy + d3[4] * dt;
    double ewz = wz + d3[5] * dt;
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

/* 0: definitely within the bound, 1: needs Python (exceeds, or too close to decide). */
static int undecided_or_exceeds(double x, double y, double z, double limit) {
    double value = sqrt(x * x + y * y + z * z);
    if (fabs(value - limit) <= 1e-9 * limit) {
        return 1;
    }
    return value > limit;
}

/* Advance ordinary steps from (state, *elapsed) while *elapsed < end. Appends each taken
 * step's time to t_out and its nine-float state to x_out. Returns FF_END when *elapsed
 * reached end, FF_STOP when the next step needs Python (state and *elapsed are left at that
 * step's start), FF_CAPACITY when the output buffers are full. With t_out == NULL the steps are
 * taken identically but not stored (callers that need only the stopping state). */
static int advance(const double *c, double *state, double *elapsed, double end, double step,
                   double r_ball, int check_net, double net_y, long capacity, double *t_out,
                   double *x_out, long *count);

int ff_advance(const double *c, double *state, double *elapsed, double end, double step,
               double r_ball, long capacity, double *t_out, double *x_out, long *count) {
    return advance(c, state, elapsed, end, step, r_ball, 0, 0.0, capacity, t_out, x_out, count);
}

/* ff_advance that also stops before a step whose chord crosses the plane y = net_y
 * (net_collision.integrate's pre-hit crossing test), so Python takes that step itself. */
int ff_advance_net(const double *c, double *state, double *elapsed, double end, double step,
                   double r_ball, double net_y, long capacity, double *t_out, double *x_out,
                   long *count) {
    return advance(c, state, elapsed, end, step, r_ball, 1, net_y, capacity, t_out, x_out, count);
}

static int advance(const double *c, double *state, double *elapsed, double end, double step,
                   double r_ball, int check_net, double net_y, long capacity, double *t_out,
                   double *x_out, long *count) {
    long n = 0;
    double next[9];
    while (*elapsed < end) {
        if (t_out && n >= capacity) {
            *count = n;
            return FF_CAPACITY;
        }
        if (undecided_or_exceeds(state[0], state[1], state[2], 1000) ||
            undecided_or_exceeds(state[3], state[4], state[5], 250) ||
            undecided_or_exceeds(state[6], state[7], state[8], 5000)) {
            *count = n;
            return FF_STOP;
        }
        rk4_step(c, state, step, next);
        for (int k = 0; k < 9; k++) {
            if (!isfinite(next[k])) {
                *count = n;
                return FF_STOP;
            }
        }
        if (next[2] <= r_ball && next[5] < 0) {
            *count = n;
            return FF_STOP;
        }
        if (check_net && (state[1] - net_y) * (next[1] - net_y) <= 0 && state[1] != next[1]) {
            *count = n;
            return FF_STOP;
        }
        *elapsed += step;
        if (t_out) {
            t_out[n] = *elapsed;
            for (int k = 0; k < 9; k++) x_out[n * 9 + k] = next[k];
        }
        for (int k = 0; k < 9; k++) state[k] = next[k];
        n++;
    }
    *count = n;
    return FF_END;
}

/* ------------------------------------------------------------------------------------------
 * First descending ground impact (measured_dynamics.integrate with stop_after_first_impact),
 * for the shared refinement's first-impact root. Ordinary steps as in advance(); the crossing
 * step is resolved exactly as ground_root.descending_ground_root: scipy.optimize.brentq on the
 * fractional RK4 height (xtol 5e-15, rtol 1e-14, maxiter 64), ported operation for operation.
 * Anything Python would decide differently (a launch at or below ground, a bound, a nonfinite
 * value, a NaN residual, no convergence, a non-descending root) returns FF_STOP and the caller
 * runs the unchanged Python integrator from the launch.
 */
enum { FF_IMPACT = 3 };

/* scipy/optimize/Zeros/brentq.c (Brent 1973 via Netlib), returning 0 on convergence, 1 on a
 * sign error, 2 when maxiter is exhausted, 3 on a NaN function value. */
#define BRENT_MIN(a, b) ((a) < (b) ? (a) : (b))

static double height_residual(const double *c, const double *s, const double *nxt, double dt,
                              double t, double r_ball) {
    double n[9];
    if (t == dt) return nxt[2] - r_ball;
    rk4_step(c, s, t, n);
    return n[2] - r_ball;
}

static int brentq_height(const double *c, const double *s, const double *nxt, double dt,
                         double xa, double xb, double xtol, double rtol, int iter, double r_ball,
                         double *root) {
    double xpre = xa, xcur = xb;
    double xblk = 0., fpre, fcur, fblk = 0., spre = 0., scur = 0., sbis;
    double delta;
    double stry, dpre, dblk;
    int i;

    fpre = height_residual(c, s, nxt, dt, xpre, r_ball);
    fcur = height_residual(c, s, nxt, dt, xcur, r_ball);
    if (isnan(fpre) || isnan(fcur)) return 3;
    if (fpre == 0) { *root = xpre; return 0; }
    if (fcur == 0) { *root = xcur; return 0; }
    if (signbit(fpre) == signbit(fcur)) return 1;
    for (i = 0; i < iter; i++) {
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

        delta = (xtol + rtol * fabs(xcur)) / 2;
        sbis = (xblk - xcur) / 2;
        if (fcur == 0 || fabs(sbis) < delta) {
            *root = xcur;
            return 0;
        }

        if (fabs(spre) > delta && fabs(fcur) < fabs(fpre)) {
            if (xpre == xblk) {
                /* interpolate */
                stry = -fcur * (xcur - xpre) / (fcur - fpre);
            } else {
                /* extrapolate */
                dpre = (fpre - fcur) / (xpre - xcur);
                dblk = (fblk - fcur) / (xblk - xcur);
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre));
            }
            if (2 * fabs(stry) < BRENT_MIN(fabs(spre), 3 * fabs(sbis) - delta)) {
                /* good short step */
                spre = scur;
                scur = stry;
            } else {
                /* bisect */
                spre = sbis;
                scur = sbis;
            }
        } else {
            /* bisect */
            spre = sbis;
            scur = sbis;
        }

        xpre = xcur;
        fpre = fcur;
        if (fabs(scur) > delta) {
            xcur += scur;
        } else {
            xcur += (sbis > 0 ? delta : -delta);
        }

        fcur = height_residual(c, s, nxt, dt, xcur, r_ball);
        if (isnan(fcur)) return 3;
    }
    return 2;
}

/* state (9, in/out), *elapsed (in/out). FF_END: no crossing before end (state/elapsed at end).
 * FF_IMPACT: *elapsed is the crossing step's start, *seconds the root inside it and impact[9]
 * the state there. FF_STOP: Python must decide. */
int ff_first_impact(const double *c, double *state, double *elapsed, double end, double step,
                    double r_ball, double *seconds, double *impact) {
    long count = 0;
    int status = advance(c, state, elapsed, end, step, r_ball, 0, 0.0, 0, 0, 0, &count);
    if (status != FF_STOP) return status;
    if (undecided_or_exceeds(state[0], state[1], state[2], 1000) ||
        undecided_or_exceeds(state[3], state[4], state[5], 250) ||
        undecided_or_exceeds(state[6], state[7], state[8], 5000)) {
        return FF_STOP; /* Python's bound check decides (and may raise) */
    }
    double nxt[9];
    rk4_step(c, state, step, nxt);
    for (int k = 0; k < 9; k++) {
        if (!isfinite(nxt[k])) return FF_STOP;
    }
    if (!(nxt[2] <= r_ball && nxt[5] < 0)) return FF_STOP; /* stopped for a bound */
    if (state[2] <= r_ball) return FF_STOP; /* ground launch: Python's branch */
    double t;
    if (nxt[2] == r_ball) {
        t = step;
    } else if (brentq_height(c, state, nxt, step, 0.0, step, 5e-15, 1e-14, 64, r_ball, &t) != 0) {
        return FF_STOP;
    }
    if (t == step) {
        for (int k = 0; k < 9; k++) impact[k] = nxt[k];
    } else {
        rk4_step(c, state, t, impact);
    }
    for (int k = 0; k < 9; k++) {
        if (!isfinite(impact[k])) return FF_STOP;
    }
    if (impact[5] >= 0) return FF_STOP;
    *seconds = t;
    return FF_IMPACT;
}
