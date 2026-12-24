/*
 * curtailment_c.c -- Matched Scalar-C baseline for curtailment-silicon
 *                    (compiled with -O3 -fno-tree-vectorize -fno-slp-vectorize -mcpu=native
 *                     -Wall -Wextra -Werror).
 *
 * Implements the EXACT same CURT0001/CRTO0001 protocol, private-copy input reading,
 * strict input/output finiteness validation (rejecting NaN and +/-Inf), zero-TOCTOU
 * output writer (open without O_TRUNC + fstat64 alias check + ftruncate + checked close),
 * CNTVCT_EL0/CNTFRQ_EL0 timer boundaries, and mathematical algorithms as dist/curtailment_arm64.
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define INPUT_HDR_BYTES 128U
#define OUTPUT_HDR_BYTES 1024U
#define MIN_HOURS 24U
#define MAX_HOURS 200000U
#define MAX_SCEN 512U
#define MAX_BATT 8192U

#define N_SUMMARY_DOUBLES 40U
#define DIURNAL_HOURS 24U
#define DIURNAL_COLS 8U
#define SEASONAL_MONTHS 12U
#define SEASONAL_COLS 8U
#define SCEN_COLS 10U
#define BATT_COLS 8U

#define EXIT_OK 0
#define EXIT_BAD_ARGC 1
#define EXIT_IO_ERROR 2
#define EXIT_BAD_INPUT 3
#define EXIT_OUTPUT_OPEN_OR_ALIAS 4
#define EXIT_OUTPUT_WRITE 5
#define EXIT_MMAP_FAIL 6
#define EXIT_NONFINITE_OUTPUT 7

typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t n_hours;
    uint32_t n_scen;
    uint32_t n_batt;
    uint32_t year;
    uint32_t has_battery_obs;
    uint32_t reserved0;
    uint64_t reserved1;
    double price_floor;
    double price_cap;
    double min_net_load_mw;
    double curt_local_weight;
    uint8_t pad[48];
} CurtInputHeader;

static inline int is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

static inline uint64_t read_cntvct(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ __volatile__("isb\n\tmrs %0, CNTVCT_EL0" : "=r"(v) :: "memory");
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t f;
    __asm__ __volatile__("mrs %0, CNTFRQ_EL0" : "=r"(f));
    return f;
#else
    return 1000000000ULL;
#endif
}

static inline uint64_t ticks_to_ns(uint64_t ticks, uint64_t freq) {
    if (freq == 0) return 0;
    uint64_t sec = ticks / freq;
    uint64_t rem = ticks % freq;
    return sec * 1000000000ULL + (rem * 1000000000ULL) / freq;
}

static int check_finite_array(const double *a, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!is_finite_f64(a[i])) return 0;
    }
    return 1;
}

static uint8_t *read_file_private(const char *path, size_t *out_len, dev_t *out_dev, ino_t *out_ino) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) exit(EXIT_IO_ERROR);

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        exit(EXIT_IO_ERROR);
    }
    if (st.st_size < (off_t)INPUT_HDR_BYTES || (uint64_t)st.st_size > (512ULL * 1024ULL * 1024ULL)) {
        close(fd);
        exit(EXIT_IO_ERROR);
    }

    size_t sz = (size_t)st.st_size;
    void *buf = mmap(NULL, sz + 64U, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (buf == MAP_FAILED) {
        close(fd);
        exit(EXIT_MMAP_FAIL);
    }

    uint8_t *p = (uint8_t *)buf;
    size_t rem = sz;
    while (rem > 0) {
        size_t chunk = rem > 0x40000000U ? 0x40000000U : rem;
        ssize_t n = read(fd, p, chunk);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            close(fd);
            exit(EXIT_IO_ERROR);
        }
        p += (size_t)n;
        rem -= (size_t)n;
    }
    if (close(fd) != 0) exit(EXIT_IO_ERROR);

    *out_len = sz;
    *out_dev = st.st_dev;
    *out_ino = st.st_ino;
    return (uint8_t *)buf;
}

static void write_file_safe(const char *out_path, const uint8_t *buf, size_t len, dev_t in_dev, ino_t in_ino) {
    int fd = open(out_path, O_WRONLY | O_CREAT, 0644);
    if (fd < 0) exit(EXIT_OUTPUT_OPEN_OR_ALIAS);

    struct stat ost;
    if (fstat(fd, &ost) != 0) {
        close(fd);
        exit(EXIT_OUTPUT_OPEN_OR_ALIAS);
    }
    if (ost.st_dev == in_dev && ost.st_ino == in_ino) {
        close(fd);
        exit(EXIT_OUTPUT_OPEN_OR_ALIAS);
    }
    if (ftruncate(fd, 0) != 0) {
        close(fd);
        exit(EXIT_OUTPUT_WRITE);
    }

    const uint8_t *p = buf;
    size_t rem = len;
    while (rem > 0) {
        ssize_t n = write(fd, p, rem);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            close(fd);
            exit(EXIT_OUTPUT_WRITE);
        }
        p += (size_t)n;
        rem -= (size_t)n;
    }
    if (close(fd) != 0) exit(EXIT_OUTPUT_WRITE);
}

int main(int argc, char **argv) {
    if (argc != 3) return EXIT_BAD_ARGC;

    size_t in_sz = 0;
    dev_t in_dev = 0;
    ino_t in_ino = 0;
    uint8_t *in_buf = read_file_private(argv[1], &in_sz, &in_dev, &in_ino);

    CurtInputHeader hdr;
    memcpy(&hdr, in_buf, sizeof(hdr));
    if (memcmp(hdr.magic, "CURT0001", 8) != 0 || hdr.version != 1U || hdr.flags != 0U) {
        return EXIT_BAD_INPUT;
    }
    if (hdr.n_hours < MIN_HOURS || hdr.n_hours > MAX_HOURS ||
        hdr.n_scen < 1U || hdr.n_scen > MAX_SCEN ||
        hdr.n_batt < 1U || hdr.n_batt > MAX_BATT) {
        return EXIT_BAD_INPUT;
    }
    if (!is_finite_f64(hdr.price_floor) || !is_finite_f64(hdr.price_cap) ||
        !is_finite_f64(hdr.min_net_load_mw) || !is_finite_f64(hdr.curt_local_weight)) {
        return EXIT_BAD_INPUT;
    }
    if (hdr.price_floor > hdr.price_cap || hdr.curt_local_weight < 0.0 || hdr.curt_local_weight > 1.0) {
        return EXIT_BAD_INPUT;
    }

    size_t T = (size_t)hdr.n_hours;
    size_t S = (size_t)hdr.n_scen;
    size_t B = (size_t)hdr.n_batt;
    size_t exp_sz = INPUT_HDR_BYTES + (9U * 8U + 2U * 4U) * T + (2U * 8U) * S + (5U * 8U) * B;
    if (in_sz != exp_sz) return EXIT_BAD_INPUT;

    const uint8_t *cur = in_buf + INPUT_HDR_BYTES;
    const double *load_mw = (const double *)cur; cur += T * 8U;
    const double *solar_gen = (const double *)cur; cur += T * 8U;
    const double *wind_gen = (const double *)cur; cur += T * 8U;
    const double *solar_curt = (const double *)cur; cur += T * 8U;
    const double *wind_curt = (const double *)cur; cur += T * 8U;
    const double *local_curt = (const double *)cur; cur += T * 8U;
    const double *system_curt = (const double *)cur; cur += T * 8U;
    const double *price_usd = (const double *)cur; cur += T * 8U;
    const double *batt_obs = (const double *)cur; cur += T * 8U;
    const uint32_t *hour_of_day = (const uint32_t *)cur; cur += T * 4U;
    const uint32_t *month_idx = (const uint32_t *)cur; cur += T * 4U;
    const double *alpha_solar = (const double *)cur; cur += S * 8U;
    const double *alpha_wind = (const double *)cur; cur += S * 8U;
    const double *p_max = (const double *)cur; cur += B * 8U;
    const double *e_max = (const double *)cur; cur += B * 8U;
    const double *eta_c = (const double *)cur; cur += B * 8U;
    const double *eta_d = (const double *)cur; cur += B * 8U;
    const double *theta_dis = (const double *)cur;

    /* Strict input finiteness & physical domain validation */
    if (!check_finite_array(load_mw, 9U * T) ||
        !check_finite_array(alpha_solar, 2U * S) ||
        !check_finite_array(p_max, 5U * B)) {
        return EXIT_BAD_INPUT;
    }
    for (size_t t = 0; t < T; t++) {
        if (load_mw[t] < 0.0 || solar_gen[t] < 0.0 || wind_gen[t] < 0.0 ||
            solar_curt[t] < 0.0 || wind_curt[t] < 0.0 ||
            local_curt[t] < 0.0 || system_curt[t] < 0.0 ||
            hour_of_day[t] >= 24U || month_idx[t] >= 12U) {
            return EXIT_BAD_INPUT;
        }
    }
    for (size_t k = 0; k < S; k++) {
        if (alpha_solar[k] < 0.0 || alpha_wind[k] < 0.0) return EXIT_BAD_INPUT;
    }
    for (size_t j = 0; j < B; j++) {
        if (p_max[j] < 0.0 || e_max[j] < 0.0 || theta_dis[j] < 0.0 ||
            eta_c[j] <= 0.0 || eta_c[j] > 1.0 || eta_d[j] <= 0.0 || eta_d[j] > 1.0) {
            return EXIT_BAD_INPUT;
        }
    }

    size_t out_sz = OUTPUT_HDR_BYTES +
        DIURNAL_HOURS * DIURNAL_COLS * 8U +
        SEASONAL_MONTHS * SEASONAL_COLS * 8U +
        S * SCEN_COLS * 8U +
        B * BATT_COLS * 8U;
    uint8_t *out_buf = (uint8_t *)mmap(NULL, out_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_buf == MAP_FAILED) return EXIT_MMAP_FAIL;

    /* Scratch buffers for derived hourly series + inverse efficiencies */
    size_t scratch_doubles = 5U * T + 2U * B + 16U;
    double *scratch = (double *)mmap(NULL, scratch_doubles * 8U, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (scratch == MAP_FAILED) return EXIT_MMAP_FAIL;

    double *net_load = scratch;
    double *c_tot = net_load + T;
    double *c_eff = c_tot + T;
    double *s_pot = c_eff + T;
    double *w_pot = s_pot + T;
    double *inv_eta_c = w_pot + T;
    double *inv_eta_d = inv_eta_c + B;

    double *summary = (double *)(out_buf + 64U);
    double *diurnal = (double *)(out_buf + OUTPUT_HDR_BYTES);
    double *seasonal = diurnal + DIURNAL_HOURS * DIURNAL_COLS;
    double *scen_out = seasonal + SEASONAL_MONTHS * SEASONAL_COLS;
    double *batt_out = scen_out + S * SCEN_COLS;

    uint64_t freq_hz = read_cntfrq();
    uint64_t t_start = read_cntvct();

    /* ==================== PART 1: Curtailment Accounting, Valuation & Profiles ==================== */
    double tot_load = 0.0, tot_sol_g = 0.0, tot_wnd_g = 0.0;
    double tot_sol_c = 0.0, tot_wnd_c = 0.0, tot_loc_c = 0.0, tot_sys_c = 0.0, tot_eff_c = 0.0;
    double sum_p = 0.0, sum_nl = 0.0, sum_gsol_p = 0.0, sum_gwnd_p = 0.0;
    double val_net = 0.0, val_pos = 0.0, val_neg = 0.0;
    double mwh_neg = 0.0, mwh_pos = 0.0, neg_hrs = 0.0, curt_hrs = 0.0;
    double obs_peak_nl = -1e300, obs_min_nl = 1e300, obs_max_ramp3 = 0.0;
    double batt_chg_mwh = 0.0, batt_dis_mwh = 0.0, batt_chg_val = 0.0, batt_dis_val = 0.0;
    double batt_peak_dis = 0.0, batt_peak_chg = 0.0;

    const double loc_w = hdr.curt_local_weight;

    for (size_t t = 0; t < T; t++) {
        double ld = load_mw[t];
        double gs = solar_gen[t];
        double gw = wind_gen[t];
        double cs = solar_curt[t];
        double cw = wind_curt[t];
        double cl = local_curt[t];
        double cy = system_curt[t];
        double pt = price_usd[t];
        double bo = batt_obs[t];

        double ct = cs + cw;
        double nl = ld - gs - gw;
        double ce = cy + loc_w * cl;

        net_load[t] = nl;
        c_tot[t] = ct;
        c_eff[t] = ce;
        s_pot[t] = gs + cs;
        w_pot[t] = gw + cw;

        tot_load += ld;
        tot_sol_g += gs;
        tot_wnd_g += gw;
        tot_sol_c += cs;
        tot_wnd_c += cw;
        tot_loc_c += cl;
        tot_sys_c += cy;
        tot_eff_c += ce;

        sum_p += pt;
        sum_nl += nl;
        sum_gsol_p += gs * pt;
        sum_gwnd_p += gw * pt;

        val_net += pt * ct;
        if (pt >= 0.0) {
            val_pos += pt * ct;
            mwh_pos += ct;
        } else {
            val_neg += pt * ct;
            mwh_neg += ct;
            neg_hrs += 1.0;
        }
        if (ct > 0.0) curt_hrs += 1.0;

        if (nl > obs_peak_nl) obs_peak_nl = nl;
        if (nl < obs_min_nl) obs_min_nl = nl;
        if (t >= 3U) {
            double r3 = nl - net_load[t - 3U];
            if (r3 > obs_max_ramp3) obs_max_ramp3 = r3;
        }

        if (bo > 0.0) {
            batt_dis_mwh += bo;
            batt_dis_val += bo * pt;
            if (bo > batt_peak_dis) batt_peak_dis = bo;
        } else if (bo < 0.0) {
            double ch = -bo;
            batt_chg_mwh += ch;
            batt_chg_val += ch * pt;
            if (ch > batt_peak_chg) batt_peak_chg = ch;
        }

        size_t h = (size_t)hour_of_day[t] * DIURNAL_COLS;
        diurnal[h + 0] += gs;
        diurnal[h + 1] += gw;
        diurnal[h + 2] += cs;
        diurnal[h + 3] += cw;
        diurnal[h + 4] += nl;
        diurnal[h + 5] += pt;
        diurnal[h + 6] += bo;
        diurnal[h + 7] += 1.0;

        size_t m = (size_t)month_idx[t] * SEASONAL_COLS;
        seasonal[m + 0] += gs;
        seasonal[m + 1] += gw;
        seasonal[m + 2] += cs;
        seasonal[m + 3] += cw;
        seasonal[m + 4] += cl;
        seasonal[m + 5] += cy;
        seasonal[m + 6] += pt * ct;
        if (pt < 0.0) seasonal[m + 7] += ct;
    }

    for (size_t h = 0; h < DIURNAL_HOURS; h++) {
        size_t idx = h * DIURNAL_COLS;
        double cnt = diurnal[idx + 7];
        if (cnt > 0.0) {
            double inv_c = 1.0 / cnt;
            diurnal[idx + 4] *= inv_c;
            diurnal[idx + 5] *= inv_c;
            diurnal[idx + 6] *= inv_c;
        }
    }

    double inv_T = 1.0 / (double)T;
    double p_base = sum_p * inv_T;
    double nl_mean = sum_nl * inv_T;

    double s_nn = 0.0, s_np = 0.0, s_pp = 0.0;
    for (size_t t = 0; t < T; t++) {
        double dn = net_load[t] - nl_mean;
        double dp = price_usd[t] - p_base;
        s_nn += dn * dn;
        s_np += dn * dp;
        s_pp += dp * dp;
    }
    double ols_beta = (s_nn > 1e-12) ? (s_np / s_nn) : 0.0;
    double ols_r2 = (s_nn > 1e-12 && s_pp > 1e-12) ? ((s_np * s_np) / (s_nn * s_pp)) : 0.0;

    double tot_c = tot_sol_c + tot_wnd_c;
    double p_cap_sol = (tot_sol_g > 0.0) ? (sum_gsol_p / tot_sol_g) : 0.0;
    double p_cap_wnd = (tot_wnd_g > 0.0) ? (sum_gwnd_p / tot_wnd_g) : 0.0;

    summary[0] = tot_load;
    summary[1] = tot_sol_g;
    summary[2] = tot_wnd_g;
    summary[3] = tot_sol_c;
    summary[4] = tot_wnd_c;
    summary[5] = tot_c;
    summary[6] = tot_loc_c;
    summary[7] = tot_sys_c;
    summary[8] = ((tot_sol_g + tot_sol_c) > 0.0) ? (tot_sol_c / (tot_sol_g + tot_sol_c)) : 0.0;
    summary[9] = ((tot_wnd_g + tot_wnd_c) > 0.0) ? (tot_wnd_c / (tot_wnd_g + tot_wnd_c)) : 0.0;
    summary[10] = ((tot_sol_g + tot_wnd_g + tot_c) > 0.0) ? (tot_c / (tot_sol_g + tot_wnd_g + tot_c)) : 0.0;
    summary[11] = (tot_c > 0.0) ? (tot_loc_c / tot_c) : 0.0;
    summary[12] = (tot_c > 0.0) ? (tot_sys_c / tot_c) : 0.0;
    summary[13] = p_base;
    summary[14] = p_cap_sol;
    summary[15] = p_cap_wnd;
    summary[16] = (p_base != 0.0) ? (p_cap_sol / p_base) : 0.0;
    summary[17] = (p_base != 0.0) ? (p_cap_wnd / p_base) : 0.0;
    summary[18] = val_net;
    summary[19] = val_pos;
    summary[20] = val_neg;
    summary[21] = mwh_neg;
    summary[22] = mwh_pos;
    summary[23] = neg_hrs;
    summary[24] = curt_hrs;
    summary[25] = obs_peak_nl;
    summary[26] = obs_min_nl;
    summary[27] = obs_max_ramp3;
    summary[28] = ols_beta;
    summary[29] = ols_r2;
    summary[30] = batt_chg_mwh;
    summary[31] = batt_dis_mwh;
    summary[32] = (batt_chg_mwh > 0.0) ? (batt_chg_val / batt_chg_mwh) : 0.0;
    summary[33] = (batt_dis_mwh > 0.0) ? (batt_dis_val / batt_dis_mwh) : 0.0;
    summary[34] = batt_peak_dis;
    summary[35] = batt_peak_chg;
    summary[36] = tot_eff_c;

    /* ==================== PART 2: Hirth (2013) VRE Penetration Sweep ==================== */
    const double min_nl = hdr.min_net_load_mw;
    const double p_floor = hdr.price_floor;
    const double p_cap = hdr.price_cap;

    for (size_t k = 0; k < S; k++) {
        double as = alpha_solar[k];
        double aw = alpha_wind[k];
        double sv = 0.0, sd = 0.0, su = 0.0, zc = 0.0;
        double sdp_fix = 0.0, sdp_adj = 0.0, sp_adj = 0.0;
        double max_r3 = 0.0;
        double prev1 = 0.0, prev2 = 0.0, prev3 = 0.0;

        for (size_t t = 0; t < T; t++) {
            double v = as * s_pot[t] + aw * w_pot[t];
            double r_raw = load_mw[t] - v;
            double diff_u = min_nl - r_raw;
            double u = (diff_u > 0.0) ? diff_u : 0.0;
            double r_cl = r_raw + u;
            double d = v - u;
            if (d < 0.0) d = 0.0;

            sv += v;
            sd += d;
            su += u;
            if (u <= 0.0) zc += 1.0;

            if (t >= 3U) {
                double ramp = r_cl - prev3;
                if (ramp > max_r3) max_r3 = ramp;
            }
            prev3 = prev2;
            prev2 = prev1;
            prev1 = r_cl;

            double pt = price_usd[t];
            sdp_fix += d * pt;
            double pa = pt + ols_beta * (r_cl - net_load[t]);
            if (pa < p_floor) pa = p_floor;
            if (pa > p_cap) pa = p_cap;
            sp_adj += pa;
            sdp_adj += d * pa;
        }

        double *o = scen_out + k * SCEN_COLS;
        double cap_fix = (sd > 0.0) ? (sdp_fix / sd) : 0.0;
        double pb_adj = sp_adj * inv_T;
        double cap_adj = (sd > 0.0) ? (sdp_adj / sd) : 0.0;
        o[0] = sv;
        o[1] = sd;
        o[2] = su;
        o[3] = (sv > 0.0) ? (su / sv) : 0.0;
        o[4] = (tot_load > 0.0) ? (sd / tot_load) : 0.0;
        o[5] = zc * inv_T;
        o[6] = max_r3;
        o[7] = cap_fix;
        o[8] = (p_base != 0.0) ? (cap_fix / p_base) : 0.0;
        o[9] = (pb_adj != 0.0) ? (cap_adj / pb_adj) : 0.0;
    }

    /* ==================== PART 3: 1,024-Design Battery Curtailment-Recovery Sweep ==================== */
    for (size_t j = 0; j < B; j++) {
        inv_eta_c[j] = 1.0 / eta_c[j];
        inv_eta_d[j] = 1.0 / eta_d[j];
    }

    for (size_t j = 0; j < B; j++) {
        double pm = p_max[j];
        double em = e_max[j];
        double ec = eta_c[j];
        double iec = inv_eta_c[j];
        double ed = eta_d[j];
        double ied = inv_eta_d[j];
        double th = theta_dis[j];

        double soc = 0.0;
        double rec = 0.0;
        double tdis = 0.0;
        double peak = -1e300;
        double arb = 0.0;

        for (size_t t = 0; t < T; t++) {
            double ct = c_eff[t];
            double nl = net_load[t];
            double pt = price_usd[t];
            if (ct > 0.0) {
                double hr = (em - soc) * iec;
                double ch = (pm < hr) ? pm : hr;
                if (ct < ch) ch = ct;
                soc += ch * ec;
                if (soc > em) soc = em;
                rec += ch;
                arb -= ch * pt;
                if (nl > peak) peak = nl;
            } else {
                double need = nl - th;
                if (need < 0.0) need = 0.0;
                double want = (need < pm) ? need : pm;
                double avail = soc * ed;
                double dis = (want < avail) ? want : avail;
                soc -= dis * ied;
                if (soc < 0.0) soc = 0.0;
                tdis += dis;
                arb += dis * pt;
                double nla = nl - dis;
                if (nla > peak) peak = nla;
            }
        }

        double *o = batt_out + j * BATT_COLS;
        double rem = tot_eff_c - rec;
        if (rem < 0.0) rem = 0.0;
        o[0] = rec;
        o[1] = rem;
        o[2] = (tot_eff_c > 0.0) ? (rec / tot_eff_c) : 0.0;
        o[3] = (em > 0.0) ? (rec / em) : 0.0;
        o[4] = tdis;
        o[5] = peak;
        o[6] = obs_peak_nl - peak;
        o[7] = arb;
    }

    uint64_t t_end = read_cntvct();
    uint64_t ticks = t_end - t_start;
    uint64_t elapsed_ns = ticks_to_ns(ticks, freq_hz);

    /* Write CRTO0001 output header */
    memcpy(out_buf, "CRTO0001", 8);
    uint32_t meta32[6] = {1U, 0U, hdr.n_hours, hdr.n_scen, hdr.n_batt, 0U};
    memcpy(out_buf + 8, meta32, sizeof(meta32));
    uint64_t meta64[4] = {elapsed_ns, freq_hz, ticks, 0ULL};
    memcpy(out_buf + 32, meta64, sizeof(meta64));

    /* Strict output finiteness validation before touching output file */
    if (!check_finite_array(summary, N_SUMMARY_DOUBLES) ||
        !check_finite_array(diurnal, DIURNAL_HOURS * DIURNAL_COLS) ||
        !check_finite_array(seasonal, SEASONAL_MONTHS * SEASONAL_COLS) ||
        !check_finite_array(scen_out, S * SCEN_COLS) ||
        !check_finite_array(batt_out, B * BATT_COLS)) {
        return EXIT_NONFINITE_OUTPUT;
    }

    write_file_safe(argv[2], out_buf, out_sz, in_dev, in_ino);
    return EXIT_OK;
}
