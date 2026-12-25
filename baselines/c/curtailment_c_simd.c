/*
 * curtailment_c_simd.c -- Matched FAIR NEON-Intrinsics C baseline for curtailment-silicon
 *                         (compiled with -O3 -mcpu=native -Wall -Wextra -Werror).
 *
 * Implements the EXACT same optimizations, algorithm, data layouts, security checks,
 * pre-touch, and timer boundaries as dist/curtailment_arm64:
 *   - 4-hour (2x .2d) unrolled centered OLS pass
 *   - Fused 40-byte AoS (Part 2) and 24-byte AoS (Part 3) hot-stream records
 *   - 4-scenario (2x .2d) VRE sweep with 4-slot power-of-2 ring buffer
 *   - 8-design (4x .2d) battery tile with 5-cycle algebraic SoC recurrence
 *   - Matched 4096-byte page pre-touch of output & scratch buffers prior to timer start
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

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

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

typedef struct {
    double s_pot;
    double w_pot;
    double load;
    double nl;
    double price;
} Hot2Rec;

typedef struct {
    double c_eff;
    double nl;
    double price;
} Hot3Rec;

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

static void pretouch_pages(void *ptr, size_t nbytes) {
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    for (size_t off = 0; off < nbytes; off += 4096U) {
        p[off] = 0U;
    }
    if (nbytes > 0U) {
        p[nbytes - 1U] = 0U;
    }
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
    const double *restrict load_mw = (const double *)cur; cur += T * 8U;
    const double *restrict solar_gen = (const double *)cur; cur += T * 8U;
    const double *restrict wind_gen = (const double *)cur; cur += T * 8U;
    const double *restrict solar_curt = (const double *)cur; cur += T * 8U;
    const double *restrict wind_curt = (const double *)cur; cur += T * 8U;
    const double *restrict local_curt = (const double *)cur; cur += T * 8U;
    const double *restrict system_curt = (const double *)cur; cur += T * 8U;
    const double *restrict price_usd = (const double *)cur; cur += T * 8U;
    const double *restrict batt_obs = (const double *)cur; cur += T * 8U;
    const uint32_t *restrict hour_of_day = (const uint32_t *)cur; cur += T * 4U;
    const uint32_t *restrict month_idx = (const uint32_t *)cur; cur += T * 4U;
    const double *restrict alpha_solar = (const double *)cur; cur += S * 8U;
    const double *restrict alpha_wind = (const double *)cur; cur += S * 8U;
    const double *restrict p_max = (const double *)cur; cur += B * 8U;
    const double *restrict e_max = (const double *)cur; cur += B * 8U;
    const double *restrict eta_c = (const double *)cur; cur += B * 8U;
    const double *restrict eta_d = (const double *)cur; cur += B * 8U;
    const double *restrict theta_dis = (const double *)cur;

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

    size_t t_even = (T + 1U) & ~1U;
    size_t b_even = (B + 1U) & ~1U;
    size_t scratch_bytes = (5U * t_even + 2U * b_even + 64U) * 8U +
                           T * sizeof(Hot2Rec) + T * sizeof(Hot3Rec) + 128U;
    uint8_t *scratch_raw = (uint8_t *)mmap(NULL, scratch_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (scratch_raw == MAP_FAILED) return EXIT_MMAP_FAIL;

    /* Matched 4096-byte page pre-touch prior to timer start */
    pretouch_pages(out_buf, out_sz);
    pretouch_pages(scratch_raw, scratch_bytes);

    double *restrict net_load = (double *)scratch_raw;
    double *restrict c_tot = net_load + t_even;
    double *restrict c_eff = c_tot + t_even;
    double *restrict s_pot = c_eff + t_even;
    double *restrict w_pot = s_pot + t_even;
    uintptr_t p_after = (uintptr_t)(w_pot + t_even);
    p_after = (p_after + 15U) & ~(uintptr_t)15U;
    Hot2Rec *restrict hot2 = (Hot2Rec *)p_after;
    p_after = (uintptr_t)(hot2 + T);
    p_after = (p_after + 15U) & ~(uintptr_t)15U;
    Hot3Rec *restrict hot3 = (Hot3Rec *)p_after;
    p_after = (uintptr_t)(hot3 + T);
    p_after = (p_after + 15U) & ~(uintptr_t)15U;
    double *restrict inv_eta_c = (double *)p_after;
    double *restrict inv_eta_d = inv_eta_c + b_even;

    double *restrict summary = (double *)(out_buf + 64U);
    double *restrict diurnal = (double *)(out_buf + OUTPUT_HDR_BYTES);
    double *restrict seasonal = diurnal + DIURNAL_HOURS * DIURNAL_COLS;
    double *restrict scen_out = seasonal + SEASONAL_MONTHS * SEASONAL_COLS;
    double *restrict batt_out = scen_out + S * SCEN_COLS;

    uint64_t freq_hz = read_cntfrq();
    uint64_t t_start = read_cntvct();

    /* ==================== PART 1: Vectorized Accounting, AoS Packing & Profiles ==================== */
    double tot_load = 0.0, tot_sol_g = 0.0, tot_wnd_g = 0.0;
    double tot_sol_c = 0.0, tot_wnd_c = 0.0, tot_loc_c = 0.0, tot_sys_c = 0.0, tot_eff_c = 0.0;
    double sum_p = 0.0, sum_nl = 0.0, sum_gsol_p = 0.0, sum_gwnd_p = 0.0;
    double val_net = 0.0, val_pos = 0.0, val_neg = 0.0;
    double mwh_neg = 0.0, mwh_pos = 0.0, neg_hrs = 0.0, curt_hrs = 0.0;
    double obs_peak_nl = -1e300, obs_min_nl = 1e300, obs_max_ramp3 = 0.0;
    double batt_chg_mwh = 0.0, batt_dis_mwh = 0.0, batt_chg_val = 0.0, batt_dis_val = 0.0;
    double batt_peak_dis = 0.0, batt_peak_chg = 0.0;
    const double loc_w = hdr.curt_local_weight;

    size_t t = 0;
#if defined(__aarch64__)
    {
        float64x2_t v_zero = vdupq_n_f64(0.0);
        float64x2_t v_one = vdupq_n_f64(1.0);
        float64x2_t v_locw = vdupq_n_f64(loc_w);
        float64x2_t a_ld = v_zero, a_gs = v_zero, a_gw = v_zero, a_cs = v_zero, a_cw = v_zero;
        float64x2_t a_cl = v_zero, a_cy = v_zero, a_ce = v_zero, a_p = v_zero, a_nl = v_zero;
        float64x2_t a_gsp = v_zero, a_gwp = v_zero, a_vn = v_zero, a_vp = v_zero, a_vng = v_zero;
        float64x2_t a_mn = v_zero, a_mp = v_zero, a_nh = v_zero, a_ch = v_zero;
        float64x2_t v_pk = vdupq_n_f64(-1e300), v_mn = vdupq_n_f64(1e300);
        float64x2_t a_bc = v_zero, a_bd = v_zero, a_bcv = v_zero, a_bdv = v_zero;
        float64x2_t v_bpd = v_zero, v_bpc = v_zero;

        for (; t + 2U <= T; t += 2U) {
            float64x2_t ld = vld1q_f64(load_mw + t);
            float64x2_t gs = vld1q_f64(solar_gen + t);
            float64x2_t gw = vld1q_f64(wind_gen + t);
            float64x2_t cs = vld1q_f64(solar_curt + t);
            float64x2_t cw = vld1q_f64(wind_curt + t);
            float64x2_t cl = vld1q_f64(local_curt + t);
            float64x2_t cy = vld1q_f64(system_curt + t);
            float64x2_t pt = vld1q_f64(price_usd + t);
            float64x2_t bo = vld1q_f64(batt_obs + t);

            float64x2_t sp = vaddq_f64(gs, cs);
            float64x2_t wp = vaddq_f64(gw, cw);
            float64x2_t ct = vaddq_f64(cs, cw);
            float64x2_t nl = vsubq_f64(vsubq_f64(ld, gs), gw);
            float64x2_t ce = vfmaq_f64(cy, v_locw, cl);

            vst1q_f64(net_load + t, nl);
            vst1q_f64(c_tot + t, ct);
            vst1q_f64(c_eff + t, ce);
            vst1q_f64(s_pot + t, sp);
            vst1q_f64(w_pot + t, wp);

            /* Fused AoS packing matching ARM64 layout */
            hot2[t].s_pot = vgetq_lane_f64(sp, 0);
            hot2[t].w_pot = vgetq_lane_f64(wp, 0);
            hot2[t].load = vgetq_lane_f64(ld, 0);
            hot2[t].nl = vgetq_lane_f64(nl, 0);
            hot2[t].price = vgetq_lane_f64(pt, 0);
            hot2[t + 1U].s_pot = vgetq_lane_f64(sp, 1);
            hot2[t + 1U].w_pot = vgetq_lane_f64(wp, 1);
            hot2[t + 1U].load = vgetq_lane_f64(ld, 1);
            hot2[t + 1U].nl = vgetq_lane_f64(nl, 1);
            hot2[t + 1U].price = vgetq_lane_f64(pt, 1);

            hot3[t].c_eff = vgetq_lane_f64(ce, 0);
            hot3[t].nl = vgetq_lane_f64(nl, 0);
            hot3[t].price = vgetq_lane_f64(pt, 0);
            hot3[t + 1U].c_eff = vgetq_lane_f64(ce, 1);
            hot3[t + 1U].nl = vgetq_lane_f64(nl, 1);
            hot3[t + 1U].price = vgetq_lane_f64(pt, 1);

            a_ld = vaddq_f64(a_ld, ld);
            a_gs = vaddq_f64(a_gs, gs);
            a_gw = vaddq_f64(a_gw, gw);
            a_cs = vaddq_f64(a_cs, cs);
            a_cw = vaddq_f64(a_cw, cw);
            a_cl = vaddq_f64(a_cl, cl);
            a_cy = vaddq_f64(a_cy, cy);
            a_ce = vaddq_f64(a_ce, ce);
            a_p = vaddq_f64(a_p, pt);
            a_nl = vaddq_f64(a_nl, nl);
            a_gsp = vfmaq_f64(a_gsp, gs, pt);
            a_gwp = vfmaq_f64(a_gwp, gw, pt);
            a_vn = vfmaq_f64(a_vn, pt, ct);

            uint64x2_t m_neg = vcltq_f64(pt, v_zero);
            uint64x2_t m_curt = vcgtq_f64(ct, v_zero);
            a_vp = vfmaq_f64(a_vp, vmaxq_f64(pt, v_zero), ct);
            a_vng = vfmaq_f64(a_vng, vminq_f64(pt, v_zero), ct);
            a_mn = vaddq_f64(a_mn, vbslq_f64(m_neg, ct, v_zero));
            a_mp = vaddq_f64(a_mp, vbslq_f64(m_neg, v_zero, ct));
            a_nh = vaddq_f64(a_nh, vbslq_f64(m_neg, v_one, v_zero));
            a_ch = vaddq_f64(a_ch, vbslq_f64(m_curt, v_one, v_zero));

            v_pk = vmaxq_f64(v_pk, nl);
            v_mn = vminq_f64(v_mn, nl);

            float64x2_t bdis = vmaxq_f64(bo, v_zero);
            float64x2_t bchg = vmaxq_f64(vnegq_f64(bo), v_zero);
            a_bd = vaddq_f64(a_bd, bdis);
            a_bc = vaddq_f64(a_bc, bchg);
            a_bdv = vfmaq_f64(a_bdv, bdis, pt);
            a_bcv = vfmaq_f64(a_bcv, bchg, pt);
            v_bpd = vmaxq_f64(v_bpd, bdis);
            v_bpc = vmaxq_f64(v_bpc, bchg);
        }
        tot_load = vaddvq_f64(a_ld); tot_sol_g = vaddvq_f64(a_gs); tot_wnd_g = vaddvq_f64(a_gw);
        tot_sol_c = vaddvq_f64(a_cs); tot_wnd_c = vaddvq_f64(a_cw); tot_loc_c = vaddvq_f64(a_cl);
        tot_sys_c = vaddvq_f64(a_cy); tot_eff_c = vaddvq_f64(a_ce); sum_p = vaddvq_f64(a_p);
        sum_nl = vaddvq_f64(a_nl); sum_gsol_p = vaddvq_f64(a_gsp); sum_gwnd_p = vaddvq_f64(a_gwp);
        val_net = vaddvq_f64(a_vn); val_pos = vaddvq_f64(a_vp); val_neg = vaddvq_f64(a_vng);
        mwh_neg = vaddvq_f64(a_mn); mwh_pos = vaddvq_f64(a_mp); neg_hrs = vaddvq_f64(a_nh);
        curt_hrs = vaddvq_f64(a_ch);
        obs_peak_nl = vmaxvq_f64(v_pk); obs_min_nl = vminvq_f64(v_mn);
        batt_chg_mwh = vaddvq_f64(a_bc); batt_dis_mwh = vaddvq_f64(a_bd);
        batt_chg_val = vaddvq_f64(a_bcv); batt_dis_val = vaddvq_f64(a_bdv);
        batt_peak_dis = vmaxvq_f64(v_bpd); batt_peak_chg = vmaxvq_f64(v_bpc);
    }
#endif
    for (; t < T; t++) {
        double ld = load_mw[t], gs = solar_gen[t], gw = wind_gen[t];
        double cs = solar_curt[t], cw = wind_curt[t], cl = local_curt[t], cy = system_curt[t];
        double pt = price_usd[t], bo = batt_obs[t];
        double ct = cs + cw, nl = ld - gs - gw, ce = cy + loc_w * cl;
        double sp = gs + cs, wp = gw + cw;
        net_load[t] = nl; c_tot[t] = ct; c_eff[t] = ce; s_pot[t] = sp; w_pot[t] = wp;
        hot2[t].s_pot = sp; hot2[t].w_pot = wp; hot2[t].load = ld; hot2[t].nl = nl; hot2[t].price = pt;
        hot3[t].c_eff = ce; hot3[t].nl = nl; hot3[t].price = pt;
        tot_load += ld; tot_sol_g += gs; tot_wnd_g += gw; tot_sol_c += cs; tot_wnd_c += cw;
        tot_loc_c += cl; tot_sys_c += cy; tot_eff_c += ce; sum_p += pt; sum_nl += nl;
        sum_gsol_p += gs * pt; sum_gwnd_p += gw * pt; val_net += pt * ct;
        if (pt >= 0.0) { val_pos += pt * ct; mwh_pos += ct; }
        else { val_neg += pt * ct; mwh_neg += ct; neg_hrs += 1.0; }
        if (ct > 0.0) curt_hrs += 1.0;
        if (nl > obs_peak_nl) obs_peak_nl = nl;
        if (nl < obs_min_nl) obs_min_nl = nl;
        if (bo > 0.0) { batt_dis_mwh += bo; batt_dis_val += bo * pt; if (bo > batt_peak_dis) batt_peak_dis = bo; }
        else if (bo < 0.0) { double ch = -bo; batt_chg_mwh += ch; batt_chg_val += ch * pt; if (ch > batt_peak_chg) batt_peak_chg = ch; }
    }

    for (size_t i = 0; i < T; i++) {
        if (i >= 3U) {
            double r3 = net_load[i] - net_load[i - 3U];
            if (r3 > obs_max_ramp3) obs_max_ramp3 = r3;
        }
        size_t h = (size_t)hour_of_day[i] * DIURNAL_COLS;
        diurnal[h + 0] += solar_gen[i];
        diurnal[h + 1] += wind_gen[i];
        diurnal[h + 2] += solar_curt[i];
        diurnal[h + 3] += wind_curt[i];
        diurnal[h + 4] += net_load[i];
        diurnal[h + 5] += price_usd[i];
        diurnal[h + 6] += batt_obs[i];
        diurnal[h + 7] += 1.0;

        size_t m = (size_t)month_idx[i] * SEASONAL_COLS;
        seasonal[m + 0] += solar_gen[i];
        seasonal[m + 1] += wind_gen[i];
        seasonal[m + 2] += solar_curt[i];
        seasonal[m + 3] += wind_curt[i];
        seasonal[m + 4] += local_curt[i];
        seasonal[m + 5] += system_curt[i];
        seasonal[m + 6] += price_usd[i] * c_tot[i];
        if (price_usd[i] < 0.0) seasonal[m + 7] += c_tot[i];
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

    /* Pass 1C: 4-hour (2x .2d) unrolled centered OLS */
    double s_nn = 0.0, s_np = 0.0, s_pp = 0.0;
    size_t ti = 0;
#if defined(__aarch64__)
    {
        float64x2_t v_nlm = vdupq_n_f64(nl_mean);
        float64x2_t v_pm = vdupq_n_f64(p_base);
        float64x2_t vn0 = vdupq_n_f64(0.0), vn1 = vdupq_n_f64(0.0);
        float64x2_t vp0 = vdupq_n_f64(0.0), vp1 = vdupq_n_f64(0.0);
        float64x2_t vpp0 = vdupq_n_f64(0.0), vpp1 = vdupq_n_f64(0.0);
        for (; ti + 4U <= T; ti += 4U) {
            float64x2_t dn0 = vsubq_f64(vld1q_f64(net_load + ti), v_nlm);
            float64x2_t dn1 = vsubq_f64(vld1q_f64(net_load + ti + 2U), v_nlm);
            float64x2_t dp0 = vsubq_f64(vld1q_f64(price_usd + ti), v_pm);
            float64x2_t dp1 = vsubq_f64(vld1q_f64(price_usd + ti + 2U), v_pm);
            vn0 = vfmaq_f64(vn0, dn0, dn0);
            vn1 = vfmaq_f64(vn1, dn1, dn1);
            vp0 = vfmaq_f64(vp0, dn0, dp0);
            vp1 = vfmaq_f64(vp1, dn1, dp1);
            vpp0 = vfmaq_f64(vpp0, dp0, dp0);
            vpp1 = vfmaq_f64(vpp1, dp1, dp1);
        }
        s_nn = vaddvq_f64(vaddq_f64(vn0, vn1));
        s_np = vaddvq_f64(vaddq_f64(vp0, vp1));
        s_pp = vaddvq_f64(vaddq_f64(vpp0, vpp1));
    }
#endif
    for (; ti < T; ti++) {
        double dn = net_load[ti] - nl_mean;
        double dp = price_usd[ti] - p_base;
        s_nn += dn * dn; s_np += dn * dp; s_pp += dp * dp;
    }
    double ols_beta = (s_nn > 1e-12) ? (s_np / s_nn) : 0.0;
    double ols_r2 = (s_nn > 1e-12 && s_pp > 1e-12) ? ((s_np * s_np) / (s_nn * s_pp)) : 0.0;

    double tot_c = tot_sol_c + tot_wnd_c;
    double p_cap_sol = (tot_sol_g > 0.0) ? (sum_gsol_p / tot_sol_g) : 0.0;
    double p_cap_wnd = (tot_wnd_g > 0.0) ? (sum_gwnd_p / tot_wnd_g) : 0.0;

    summary[0] = tot_load; summary[1] = tot_sol_g; summary[2] = tot_wnd_g;
    summary[3] = tot_sol_c; summary[4] = tot_wnd_c; summary[5] = tot_c;
    summary[6] = tot_loc_c; summary[7] = tot_sys_c;
    summary[8] = ((tot_sol_g + tot_sol_c) > 0.0) ? (tot_sol_c / (tot_sol_g + tot_sol_c)) : 0.0;
    summary[9] = ((tot_wnd_g + tot_wnd_c) > 0.0) ? (tot_wnd_c / (tot_wnd_g + tot_wnd_c)) : 0.0;
    summary[10] = ((tot_sol_g + tot_wnd_g + tot_c) > 0.0) ? (tot_c / (tot_sol_g + tot_wnd_g + tot_c)) : 0.0;
    summary[11] = (tot_c > 0.0) ? (tot_loc_c / tot_c) : 0.0;
    summary[12] = (tot_c > 0.0) ? (tot_sys_c / tot_c) : 0.0;
    summary[13] = p_base; summary[14] = p_cap_sol; summary[15] = p_cap_wnd;
    summary[16] = (p_base != 0.0) ? (p_cap_sol / p_base) : 0.0;
    summary[17] = (p_base != 0.0) ? (p_cap_wnd / p_base) : 0.0;
    summary[18] = val_net; summary[19] = val_pos; summary[20] = val_neg;
    summary[21] = mwh_neg; summary[22] = mwh_pos; summary[23] = neg_hrs; summary[24] = curt_hrs;
    summary[25] = obs_peak_nl; summary[26] = obs_min_nl; summary[27] = obs_max_ramp3;
    summary[28] = ols_beta; summary[29] = ols_r2;
    summary[30] = batt_chg_mwh; summary[31] = batt_dis_mwh;
    summary[32] = (batt_chg_mwh > 0.0) ? (batt_chg_val / batt_chg_mwh) : 0.0;
    summary[33] = (batt_dis_mwh > 0.0) ? (batt_dis_val / batt_dis_mwh) : 0.0;
    summary[34] = batt_peak_dis; summary[35] = batt_peak_chg; summary[36] = tot_eff_c;

    /* ==================== PART 2: 4-Scenario (2x .2d) Hirth Sweep + Ring Buffer ==================== */
    const double min_nl = hdr.min_net_load_mw;
    const double p_floor = hdr.price_floor;
    const double p_cap = hdr.price_cap;

    size_t k = 0;
#if defined(__aarch64__)
    {
        float64x2_t v_zero = vdupq_n_f64(0.0);
        float64x2_t v_one = vdupq_n_f64(1.0);
        float64x2_t v_minnl = vdupq_n_f64(min_nl);
        float64x2_t v_beta = vdupq_n_f64(ols_beta);
        float64x2_t v_pfloor = vdupq_n_f64(p_floor);
        float64x2_t v_pcap = vdupq_n_f64(p_cap);

        for (; k + 4U <= S; k += 4U) {
            float64x2_t as0 = vld1q_f64(alpha_solar + k), as1 = vld1q_f64(alpha_solar + k + 2U);
            float64x2_t aw0 = vld1q_f64(alpha_wind + k), aw1 = vld1q_f64(alpha_wind + k + 2U);
            float64x2_t sv0 = v_zero, sv1 = v_zero, sd0 = v_zero, sd1 = v_zero;
            float64x2_t su0 = v_zero, su1 = v_zero, zc0 = v_zero, zc1 = v_zero;
            float64x2_t f0 = v_zero, f1 = v_zero, a0 = v_zero, a1 = v_zero;
            float64x2_t pa0 = v_zero, pa1 = v_zero, r3_0 = v_zero, r3_1 = v_zero;
            float64x2_t ring0[4] = {v_zero, v_zero, v_zero, v_zero};
            float64x2_t ring1[4] = {v_zero, v_zero, v_zero, v_zero};

            for (size_t i = 0; i < T; i++) {
                const Hot2Rec rec = hot2[i];
                float64x2_t v_sp = vdupq_n_f64(rec.s_pot);
                float64x2_t v_wp = vdupq_n_f64(rec.w_pot);
                float64x2_t v_ld = vdupq_n_f64(rec.load);
                float64x2_t v0 = vfmaq_f64(vmulq_f64(as0, v_sp), aw0, v_wp);
                float64x2_t v1 = vfmaq_f64(vmulq_f64(as1, v_sp), aw1, v_wp);

                float64x2_t r0 = vsubq_f64(v_ld, v0);
                float64x2_t r1 = vsubq_f64(v_ld, v1);
                /* Enforce 0 <= u <= v so delivered + curtailed == potential_vre for any min_nl */
                float64x2_t u0 = vminq_f64(v0, vmaxq_f64(vsubq_f64(v_minnl, r0), v_zero));
                float64x2_t u1 = vminq_f64(v1, vmaxq_f64(vsubq_f64(v_minnl, r1), v_zero));
                float64x2_t rc0 = vaddq_f64(r0, u0);
                float64x2_t rc1 = vaddq_f64(r1, u1);
                float64x2_t d0 = vsubq_f64(v0, u0);
                float64x2_t d1 = vsubq_f64(v1, u1);

                sv0 = vaddq_f64(sv0, v0); sv1 = vaddq_f64(sv1, v1);
                sd0 = vaddq_f64(sd0, d0); sd1 = vaddq_f64(sd1, d1);
                su0 = vaddq_f64(su0, u0); su1 = vaddq_f64(su1, u1);
                zc0 = vaddq_f64(zc0, vbslq_f64(vcleq_f64(u0, v_zero), v_one, v_zero));
                zc1 = vaddq_f64(zc1, vbslq_f64(vcleq_f64(u1, v_zero), v_one, v_zero));

                size_t cur_slot = i & 3U;
                if (i >= 3U) {
                    size_t prev_slot = (i + 1U) & 3U;
                    r3_0 = vmaxq_f64(r3_0, vsubq_f64(rc0, ring0[prev_slot]));
                    r3_1 = vmaxq_f64(r3_1, vsubq_f64(rc1, ring1[prev_slot]));
                }
                ring0[cur_slot] = rc0;
                ring1[cur_slot] = rc1;

                float64x2_t v_nl = vdupq_n_f64(rec.nl);
                float64x2_t v_pt = vdupq_n_f64(rec.price);
                f0 = vfmaq_f64(f0, d0, v_pt);
                f1 = vfmaq_f64(f1, d1, v_pt);

                float64x2_t pad0 = vminq_f64(v_pcap, vmaxq_f64(v_pfloor, vfmaq_f64(v_pt, v_beta, vsubq_f64(rc0, v_nl))));
                float64x2_t pad1 = vminq_f64(v_pcap, vmaxq_f64(v_pfloor, vfmaq_f64(v_pt, v_beta, vsubq_f64(rc1, v_nl))));
                pa0 = vaddq_f64(pa0, pad0);
                pa1 = vaddq_f64(pa1, pad1);
                a0 = vfmaq_f64(a0, d0, pad0);
                a1 = vfmaq_f64(a1, d1, pad1);
            }

            double a_sv[4], a_sd[4], a_su[4], a_zc[4], a_r3[4], a_f[4], a_a[4], a_pa[4];
            vst1q_f64(a_sv, sv0); vst1q_f64(a_sv + 2, sv1);
            vst1q_f64(a_sd, sd0); vst1q_f64(a_sd + 2, sd1);
            vst1q_f64(a_su, su0); vst1q_f64(a_su + 2, su1);
            vst1q_f64(a_zc, zc0); vst1q_f64(a_zc + 2, zc1);
            vst1q_f64(a_r3, r3_0); vst1q_f64(a_r3 + 2, r3_1);
            vst1q_f64(a_f, f0); vst1q_f64(a_f + 2, f1);
            vst1q_f64(a_a, a0); vst1q_f64(a_a + 2, a1);
            vst1q_f64(a_pa, pa0); vst1q_f64(a_pa + 2, pa1);
            for (size_t lane = 0; lane < 4U; lane++) {
                double *o = scen_out + (k + lane) * SCEN_COLS;
                double cap_fix = (a_sd[lane] > 0.0) ? (a_f[lane] / a_sd[lane]) : 0.0;
                double pb_adj = a_pa[lane] * inv_T;
                double cap_adj = (a_sd[lane] > 0.0) ? (a_a[lane] / a_sd[lane]) : 0.0;
                o[0] = a_sv[lane];
                o[1] = a_sd[lane];
                o[2] = a_su[lane];
                o[3] = (a_sv[lane] > 0.0) ? (a_su[lane] / a_sv[lane]) : 0.0;
                o[4] = (tot_load > 0.0) ? (a_sd[lane] / tot_load) : 0.0;
                o[5] = a_zc[lane] * inv_T;
                o[6] = a_r3[lane];
                o[7] = cap_fix;
                o[8] = (p_base != 0.0) ? (cap_fix / p_base) : 0.0;
                o[9] = (pb_adj != 0.0) ? (cap_adj / pb_adj) : 0.0;
            }
        }
    }
#endif
    for (; k < S; k++) {
        double as = alpha_solar[k], aw = alpha_wind[k];
        double sv = 0.0, sd = 0.0, su = 0.0, zc = 0.0, sdp_fix = 0.0, sdp_adj = 0.0, sp_adj = 0.0;
        double max_r3 = 0.0;
        double ring[4] = {0.0, 0.0, 0.0, 0.0};
        for (size_t i = 0; i < T; i++) {
            const Hot2Rec rec = hot2[i];
            double v = as * rec.s_pot + aw * rec.w_pot;
            double r_raw = rec.load - v;
            double u = (min_nl - r_raw > 0.0) ? (min_nl - r_raw) : 0.0;
            if (u > v) u = v;
            double r_cl = r_raw + u;
            double d = v - u;
            sv += v; sd += d; su += u;
            if (u <= 0.0) zc += 1.0;
            if (i >= 3U) {
                double ramp = r_cl - ring[(i + 1U) & 3U];
                if (ramp > max_r3) max_r3 = ramp;
            }
            ring[i & 3U] = r_cl;
            double pt = rec.price;
            sdp_fix += d * pt;
            double pa = pt + ols_beta * (r_cl - rec.nl);
            if (pa < p_floor) pa = p_floor;
            if (pa > p_cap) pa = p_cap;
            sp_adj += pa; sdp_adj += d * pa;
        }
        double *o = scen_out + k * SCEN_COLS;
        double cap_fix = (sd > 0.0) ? (sdp_fix / sd) : 0.0;
        double pb_adj = sp_adj * inv_T;
        double cap_adj = (sd > 0.0) ? (sdp_adj / sd) : 0.0;
        o[0] = sv; o[1] = sd; o[2] = su;
        o[3] = (sv > 0.0) ? (su / sv) : 0.0;
        o[4] = (tot_load > 0.0) ? (sd / tot_load) : 0.0;
        o[5] = zc * inv_T; o[6] = max_r3; o[7] = cap_fix;
        o[8] = (p_base != 0.0) ? (cap_fix / p_base) : 0.0;
        o[9] = (pb_adj != 0.0) ? (cap_adj / pb_adj) : 0.0;
    }

    /* ==================== PART 3: 8-Design (4x .2d) Battery Sweep + Algebraic SoC ==================== */
    for (size_t j = 0; j < B; j++) {
        inv_eta_c[j] = 1.0 / eta_c[j];
        inv_eta_d[j] = 1.0 / eta_d[j];
    }

    size_t j = 0;
#if defined(__aarch64__)
    {
        float64x2_t v_zero = vdupq_n_f64(0.0);
        float64x2_t v_neg_big = vdupq_n_f64(-1e300);

        for (; j + 8U <= B; j += 8U) {
            float64x2_t pm0 = vld1q_f64(p_max + j), pm1 = vld1q_f64(p_max + j + 2);
            float64x2_t pm2 = vld1q_f64(p_max + j + 4), pm3 = vld1q_f64(p_max + j + 6);
            float64x2_t em0 = vld1q_f64(e_max + j), em1 = vld1q_f64(e_max + j + 2);
            float64x2_t em2 = vld1q_f64(e_max + j + 4), em3 = vld1q_f64(e_max + j + 6);
            float64x2_t ec0 = vld1q_f64(eta_c + j), ec1 = vld1q_f64(eta_c + j + 2);
            float64x2_t ec2 = vld1q_f64(eta_c + j + 4), ec3 = vld1q_f64(eta_c + j + 6);
            float64x2_t iec0 = vld1q_f64(inv_eta_c + j), iec1 = vld1q_f64(inv_eta_c + j + 2);
            float64x2_t iec2 = vld1q_f64(inv_eta_c + j + 4), iec3 = vld1q_f64(inv_eta_c + j + 6);
            float64x2_t ed0 = vld1q_f64(eta_d + j), ed1 = vld1q_f64(eta_d + j + 2);
            float64x2_t ed2 = vld1q_f64(eta_d + j + 4), ed3 = vld1q_f64(eta_d + j + 6);
            float64x2_t ied0 = vld1q_f64(inv_eta_d + j), ied1 = vld1q_f64(inv_eta_d + j + 2);
            float64x2_t ied2 = vld1q_f64(inv_eta_d + j + 4), ied3 = vld1q_f64(inv_eta_d + j + 6);
            float64x2_t th0 = vld1q_f64(theta_dis + j), th1 = vld1q_f64(theta_dis + j + 2);
            float64x2_t th2 = vld1q_f64(theta_dis + j + 4), th3 = vld1q_f64(theta_dis + j + 6);

            float64x2_t soc0 = v_zero, soc1 = v_zero, soc2 = v_zero, soc3 = v_zero;
            float64x2_t rec0 = v_zero, rec1 = v_zero, rec2 = v_zero, rec3 = v_zero;
            float64x2_t dis0 = v_zero, dis1 = v_zero, dis2 = v_zero, dis3 = v_zero;
            float64x2_t pk0 = v_neg_big, pk1 = v_neg_big, pk2 = v_neg_big, pk3 = v_neg_big;
            float64x2_t arb0 = v_zero, arb1 = v_zero, arb2 = v_zero, arb3 = v_zero;

            for (size_t i = 0; i < T; i++) {
                const Hot3Rec rec = hot3[i];
                double ct = rec.c_eff;
                float64x2_t v_nl = vdupq_n_f64(rec.nl);
                float64x2_t v_pt = vdupq_n_f64(rec.price);
                if (ct > 0.0) {
                    /* Algebraic 5-cycle SoC charge recurrence */
                    float64x2_t v_ct = vdupq_n_f64(ct);
                    pk0 = vmaxq_f64(pk0, v_nl);
                    pk1 = vmaxq_f64(pk1, v_nl);
                    pk2 = vmaxq_f64(pk2, v_nl);
                    pk3 = vmaxq_f64(pk3, v_nl);

                    float64x2_t ac0 = vmulq_f64(vminq_f64(v_ct, pm0), ec0);
                    float64x2_t ac1 = vmulq_f64(vminq_f64(v_ct, pm1), ec1);
                    float64x2_t ac2 = vmulq_f64(vminq_f64(v_ct, pm2), ec2);
                    float64x2_t ac3 = vmulq_f64(vminq_f64(v_ct, pm3), ec3);

                    float64x2_t sn0 = vminq_f64(em0, vaddq_f64(soc0, ac0));
                    float64x2_t sn1 = vminq_f64(em1, vaddq_f64(soc1, ac1));
                    float64x2_t sn2 = vminq_f64(em2, vaddq_f64(soc2, ac2));
                    float64x2_t sn3 = vminq_f64(em3, vaddq_f64(soc3, ac3));

                    float64x2_t ch0 = vmulq_f64(vsubq_f64(sn0, soc0), iec0);
                    float64x2_t ch1 = vmulq_f64(vsubq_f64(sn1, soc1), iec1);
                    float64x2_t ch2 = vmulq_f64(vsubq_f64(sn2, soc2), iec2);
                    float64x2_t ch3 = vmulq_f64(vsubq_f64(sn3, soc3), iec3);

                    soc0 = sn0; soc1 = sn1; soc2 = sn2; soc3 = sn3;
                    rec0 = vaddq_f64(rec0, ch0);
                    rec1 = vaddq_f64(rec1, ch1);
                    rec2 = vaddq_f64(rec2, ch2);
                    rec3 = vaddq_f64(rec3, ch3);
                    arb0 = vfmsq_f64(arb0, ch0, v_pt);
                    arb1 = vfmsq_f64(arb1, ch1, v_pt);
                    arb2 = vfmsq_f64(arb2, ch2, v_pt);
                    arb3 = vfmsq_f64(arb3, ch3, v_pt);
                } else {
                    /* Algebraic 5-cycle SoC discharge recurrence */
                    float64x2_t w0 = vminq_f64(vmaxq_f64(vsubq_f64(v_nl, th0), v_zero), pm0);
                    float64x2_t w1 = vminq_f64(vmaxq_f64(vsubq_f64(v_nl, th1), v_zero), pm1);
                    float64x2_t w2 = vminq_f64(vmaxq_f64(vsubq_f64(v_nl, th2), v_zero), pm2);
                    float64x2_t w3 = vminq_f64(vmaxq_f64(vsubq_f64(v_nl, th3), v_zero), pm3);

                    float64x2_t ds0 = vminq_f64(vmulq_f64(w0, ied0), soc0);
                    float64x2_t ds1 = vminq_f64(vmulq_f64(w1, ied1), soc1);
                    float64x2_t ds2 = vminq_f64(vmulq_f64(w2, ied2), soc2);
                    float64x2_t ds3 = vminq_f64(vmulq_f64(w3, ied3), soc3);

                    soc0 = vsubq_f64(soc0, ds0);
                    soc1 = vsubq_f64(soc1, ds1);
                    soc2 = vsubq_f64(soc2, ds2);
                    soc3 = vsubq_f64(soc3, ds3);

                    float64x2_t d0 = vmulq_f64(ds0, ed0);
                    float64x2_t d1 = vmulq_f64(ds1, ed1);
                    float64x2_t d2 = vmulq_f64(ds2, ed2);
                    float64x2_t d3 = vmulq_f64(ds3, ed3);

                    dis0 = vaddq_f64(dis0, d0);
                    dis1 = vaddq_f64(dis1, d1);
                    dis2 = vaddq_f64(dis2, d2);
                    dis3 = vaddq_f64(dis3, d3);
                    pk0 = vmaxq_f64(pk0, vsubq_f64(v_nl, d0));
                    pk1 = vmaxq_f64(pk1, vsubq_f64(v_nl, d1));
                    pk2 = vmaxq_f64(pk2, vsubq_f64(v_nl, d2));
                    pk3 = vmaxq_f64(pk3, vsubq_f64(v_nl, d3));
                    arb0 = vfmaq_f64(arb0, d0, v_pt);
                    arb1 = vfmaq_f64(arb1, d1, v_pt);
                    arb2 = vfmaq_f64(arb2, d2, v_pt);
                    arb3 = vfmaq_f64(arb3, d3, v_pt);
                }
            }

            double r[8], td[8], pk[8], ar[8];
            vst1q_f64(r, rec0); vst1q_f64(r + 2, rec1); vst1q_f64(r + 4, rec2); vst1q_f64(r + 6, rec3);
            vst1q_f64(td, dis0); vst1q_f64(td + 2, dis1); vst1q_f64(td + 4, dis2); vst1q_f64(td + 6, dis3);
            vst1q_f64(pk, pk0); vst1q_f64(pk + 2, pk1); vst1q_f64(pk + 4, pk2); vst1q_f64(pk + 6, pk3);
            vst1q_f64(ar, arb0); vst1q_f64(ar + 2, arb1); vst1q_f64(ar + 4, arb2); vst1q_f64(ar + 6, arb3);
            for (size_t lane = 0; lane < 8U; lane++) {
                double *o = batt_out + (j + lane) * BATT_COLS;
                double em = e_max[j + lane];
                double rem = tot_eff_c - r[lane];
                if (rem < 0.0) rem = 0.0;
                o[0] = r[lane];
                o[1] = rem;
                o[2] = (tot_eff_c > 0.0) ? (r[lane] / tot_eff_c) : 0.0;
                o[3] = (em > 0.0) ? (r[lane] / em) : 0.0;
                o[4] = td[lane];
                o[5] = pk[lane];
                o[6] = obs_peak_nl - pk[lane];
                o[7] = ar[lane];
            }
        }
    }
#endif
    for (; j < B; j++) {
        double pm = p_max[j], em = e_max[j], ec = eta_c[j], iec = inv_eta_c[j];
        double ed = eta_d[j], ied = inv_eta_d[j], th = theta_dis[j];
        double soc = 0.0, rec = 0.0, tdis = 0.0, peak = -1e300, arb = 0.0;
        for (size_t i = 0; i < T; i++) {
            const Hot3Rec hr_rec = hot3[i];
            double ct = hr_rec.c_eff, nl = hr_rec.nl, pt = hr_rec.price;
            if (ct > 0.0) {
                double p_av = (ct < pm) ? ct : pm;
                double sn = soc + p_av * ec;
                if (sn > em) sn = em;
                double ch = (sn - soc) * iec;
                soc = sn;
                rec += ch; arb -= ch * pt;
                if (nl > peak) peak = nl;
            } else {
                double need = nl - th;
                if (need < 0.0) need = 0.0;
                double want = (need < pm) ? need : pm;
                double draw_want = want * ied;
                double draw_soc = (draw_want < soc) ? draw_want : soc;
                soc -= draw_soc;
                double dis = draw_soc * ed;
                tdis += dis; arb += dis * pt;
                double nla = nl - dis;
                if (nla > peak) peak = nla;
            }
        }
        double *o = batt_out + j * BATT_COLS;
        double rem = tot_eff_c - rec;
        if (rem < 0.0) rem = 0.0;
        o[0] = rec; o[1] = rem;
        o[2] = (tot_eff_c > 0.0) ? (rec / tot_eff_c) : 0.0;
        o[3] = (em > 0.0) ? (rec / em) : 0.0;
        o[4] = tdis; o[5] = peak; o[6] = obs_peak_nl - peak; o[7] = arb;
    }

    uint64_t t_end = read_cntvct();
    uint64_t ticks = t_end - t_start;
    uint64_t elapsed_ns = ticks_to_ns(ticks, freq_hz);

    memcpy(out_buf, "CRTO0001", 8);
    uint32_t meta32[6] = {1U, 0U, hdr.n_hours, hdr.n_scen, hdr.n_batt, 0U};
    memcpy(out_buf + 8, meta32, sizeof(meta32));
    uint64_t meta64[4] = {elapsed_ns, freq_hz, ticks, 0ULL};
    memcpy(out_buf + 32, meta64, sizeof(meta64));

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
