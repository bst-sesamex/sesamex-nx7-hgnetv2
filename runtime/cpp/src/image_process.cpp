#include "image_process.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

// Per-channel normalization applied to the [0,1] RGB input.
// ImageNet mean/std (ImageNet-1k recipe)
static const float kMean[3] = {0.485f, 0.456f, 0.406f};  // ImageNet
static const float kStd[3]  = {0.229f, 0.224f, 0.225f};

// Geometry + timing of the input preprocessing pipeline.
static double gResizeMs = 0.0;
static double gCropMs   = 0.0;
static double gPackMs   = 0.0;

double cls_resize_ms() { return gResizeMs; }
double cls_crop_ms()   { return gCropMs; }
double cls_pack_ms()   { return gPackMs; }

// Resize short side to size*256/224, center crop size x size. BGR in / BGR out.
cv::Mat preprocess_crop(const cv::Mat& src, int size)
{
    const double t0 = static_cast<double>(cv::getTickCount());
    const int new_side =
        static_cast<int>(std::lround(size * 256.0 / 224.0));
    const double r = static_cast<double>(new_side) / std::min(src.cols, src.rows);
    const int nw = static_cast<int>(std::lround(src.cols * r));
    const int nh = static_cast<int>(std::lround(src.rows * r));
    cv::Mat resized;
    cv::resize(src, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
    const int top = (nh - size) / 2;
    const int left = (nw - size) / 2;
    const double t1 = static_cast<double>(cv::getTickCount());
    gResizeMs = (t1 - t0) / cv::getTickFrequency() / 1000.0;
    cv::Mat crop = resized(cv::Rect(left, top, size, size)).clone();
    gCropMs = (static_cast<double>(cv::getTickCount()) - t1) / cv::getTickFrequency() / 1000.0;
    return crop;
}

static inline uint16_t f32_to_f16_bits(float v)
{
    const int im = *reinterpret_cast<int*>(&v);
    const int s = (im >> 16) & 0x8000;
    int e = ((im >> 23) & 0xff) - 127 + 15;
    int m = im & 0x7fffff;
    if (e <= 0) {
        return static_cast<uint16_t>(s);
    }
    if (e >= 31) {
        return static_cast<uint16_t>(s | 0x7c00);
    }
    return static_cast<uint16_t>(s | (e << 10) | (m >> 13));
}

// Normalized (mean/std) RGB -> NCHW FP16 following the runtime attributes.
bool fill_model_input(const cv::Mat& bgr, const bsnn_tensor_attr& attr,
                      std::vector<uint8_t>& input_buf, size_t& input_len)
{
    Timer t;
    const int h = bgr.rows;
    const int w = bgr.cols;

    if (bgr.type() != CV_8UC3) {
        fprintf(stderr, "[cls] unexpected input image type=%d\n", bgr.type());
        return false;
    }

    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

    const size_t plane = static_cast<size_t>(h) * static_cast<size_t>(w);

    if (attr.dtype == BSNN_TENSOR_FP16) {
        input_len = plane * 3 * sizeof(uint16_t);
        input_buf.resize(input_len);
        uint16_t* dst = reinterpret_cast<uint16_t*>(input_buf.data());

        bool is_nchw = (attr.dorder == BSNN_TENSOR_NCHW);
        if (attr.dims_size >= 4) {
            if (attr.dims[1] == 3) {
                is_nchw = true;
            } else if (attr.dims[3] == 3) {
                is_nchw = false;
            }
        }

        for (int y = 0; y < h; ++y) {
            const uint8_t* row = rgb.ptr<uint8_t>(y);
            for (int x = 0; x < w; ++x) {
                const float rf = (row[static_cast<size_t>(x) * 3 + 0] / 255.0f - kMean[0]) / kStd[0];
                const float gf = (row[static_cast<size_t>(x) * 3 + 1] / 255.0f - kMean[1]) / kStd[1];
                const float bf = (row[static_cast<size_t>(x) * 3 + 2] / 255.0f - kMean[2]) / kStd[2];
                const size_t i = static_cast<size_t>(y) * w + x;
                if (is_nchw) {
                    dst[i] = f32_to_f16_bits(rf);
                    dst[plane + i] = f32_to_f16_bits(gf);
                    dst[2 * plane + i] = f32_to_f16_bits(bf);
                } else {
                    dst[i * 3 + 0] = f32_to_f16_bits(rf);
                    dst[i * 3 + 1] = f32_to_f16_bits(gf);
                    dst[i * 3 + 2] = f32_to_f16_bits(bf);
                }
            }
        }
    } else if (attr.dtype == BSNN_TENSOR_FP32) {
        input_len = plane * 3 * sizeof(float);
        input_buf.resize(input_len);
        float* dst = reinterpret_cast<float*>(input_buf.data());

        bool is_nchw = (attr.dorder == BSNN_TENSOR_NCHW);
        if (attr.dims_size >= 4) {
            if (attr.dims[1] == 3) {
                is_nchw = true;
            } else if (attr.dims[3] == 3) {
                is_nchw = false;
            }
        }

        for (int y = 0; y < h; ++y) {
            const uint8_t* row = rgb.ptr<uint8_t>(y);
            for (int x = 0; x < w; ++x) {
                const float rf = (row[static_cast<size_t>(x) * 3 + 0] / 255.0f - kMean[0]) / kStd[0];
                const float gf = (row[static_cast<size_t>(x) * 3 + 1] / 255.0f - kMean[1]) / kStd[1];
                const float bf = (row[static_cast<size_t>(x) * 3 + 2] / 255.0f - kMean[2]) / kStd[2];
                const size_t i = static_cast<size_t>(y) * w + x;
                if (is_nchw) {
                    dst[i] = rf;
                    dst[plane + i] = gf;
                    dst[2 * plane + i] = bf;
                } else {
                    dst[i * 3 + 0] = rf;
                    dst[i * 3 + 1] = gf;
                    dst[i * 3 + 2] = bf;
                }
            }
        }
    } else {
        fprintf(stderr, "[cls] unsupported input dtype: %d (expected FP16)\n",
                static_cast<int>(attr.dtype));
        return false;
    }

    gPackMs = t.elapsed_micro() / 1000.0;
    return true;
}

// output0 [1, 1000] logits -> softmax + top5
bool cls_postprocess(const BSNN_MODEL& model, int& class_id, float& score,
                     std::vector<std::pair<int, float>>& top5)
{
    const auto& out_attrs = model.GetOutputAttrs();
    const auto& outputs   = model.GetOutputs();
    if (out_attrs.empty()) {
        return false;
    }

    const bsnn_memory* mem = reinterpret_cast<const bsnn_memory*>(outputs[0]);
    if (!mem || !mem->va) {
        return false;
    }
    const bsnn_tensor_attr& attr = out_attrs[0];

    int64_t numel = 1;
    for (int i = 0; i < attr.dims_size; ++i) {
        numel *= static_cast<int64_t>(attr.dims[i]);
    }
    if (numel <= 0) {
        numel = static_cast<int64_t>(mem->size) / 2;
    }

    std::vector<float> logits(static_cast<size_t>(numel));
    if (attr.dtype == BSNN_TENSOR_FP16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(mem->va);
        for (int64_t i = 0; i < numel; ++i) {
            const uint32_t sign = static_cast<uint32_t>(src[i] & 0x8000u) << 16;
            uint32_t e = (src[i] >> 10) & 0x1fu;
            uint32_t mant = src[i] & 0x03ffu;
            uint32_t bits;
            if (e == 0) {
                if (mant == 0) {
                    bits = sign;
                } else {
                    e = 127 - 15 + 1;
                    while ((mant & 0x0400u) == 0) {
                        mant <<= 1;
                        --e;
                    }
                    mant &= 0x03ffu;
                    bits = sign | (e << 23) | (mant << 13);
                }
            } else if (e == 0x1fu) {
                bits = sign | 0x7f800000u | (mant << 13);
            } else {
                bits = sign | ((e - 15 + 127) << 23) | (mant << 13);
            }
            logits[static_cast<size_t>(i)] = *reinterpret_cast<float*>(&bits);
        }
    } else if (attr.dtype == BSNN_TENSOR_FP32) {
        std::memcpy(logits.data(), mem->va, static_cast<size_t>(numel) * sizeof(float));
    } else {
        fprintf(stderr, "[cls] unsupported output dtype %d\n", static_cast<int>(attr.dtype));
        return false;
    }

    float max_logit = logits[0];
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > max_logit) {
            max_logit = logits[i];
        }
    }
    double sum = 0.0;
    std::vector<double> probs(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(logits[i]) - max_logit);
        sum += probs[i];
    }
    for (size_t i = 0; i < probs.size(); ++i) {
        probs[i] /= sum;
    }

    std::vector<std::pair<int, double>> pairs;
    pairs.reserve(probs.size());
    for (size_t i = 0; i < probs.size(); ++i) {
        pairs.emplace_back(static_cast<int>(i), probs[i]);
    }
    std::partial_sort(pairs.begin(), pairs.begin() + 5, pairs.end(),
                      [](const std::pair<int, double>& a, const std::pair<int, double>& b) {
                          return a.second > b.second;
                      });

    top5.clear();
    for (int i = 0; i < 5 && i < static_cast<int>(pairs.size()); ++i) {
        top5.emplace_back(pairs[static_cast<size_t>(i)].first,
                          static_cast<float>(pairs[static_cast<size_t>(i)].second));
    }
    class_id = top5[0].first;
    score    = top5[0].second;
    return true;
}
