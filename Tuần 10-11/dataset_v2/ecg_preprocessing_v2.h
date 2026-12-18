// Dataset v2 — Cau hinh tien xu ly nhan qua float32 dong bo PC <-> ESP32-S3
// Chuan hoa fit duy nhat tren 19 ban ghi Train (Dataset v2).
#pragma once

#define ECG_FS_HZ               360.0f
#define ECG_WARMUP_SAMPLES      720    // 2.0 giay bo qua do loc & khoi dong detector
#define ECG_WINDOW_SAMPLES      180
#define ECG_R_PEAK_INDEX        90
#define ECG_SOS_NUM_SECTIONS    2

// Bo loc thong dai Butterworth 0.5-45 Hz, bac 2 (2 tang SOS, Direct Form II Transposed, zi=0)
// Thu tu he so moi tang: {b0, b1, b2, a0, a1, a2} voi a0 = 1.0f
static const float ECG_SOS_COEFFS[2][6] = {
    {9.586325288e-02f, 1.917265058e-01f, 9.586325288e-02f, 1.000000000e+00f, -9.554665089e-01f, 3.414259851e-01f},
    {1.000000000e+00f, -2.000000000e+00f, 1.000000000e+00f, 1.000000000e+00f, -1.987662792e+00f, 9.877400398e-01f},
};

static const float ECG_NORM_MEAN = 8.472256362e-03f;
static const float ECG_NORM_STD  = 4.261450171e-01f;
static const float ECG_NORM_INV_STD = 2.346619129e+00f;
