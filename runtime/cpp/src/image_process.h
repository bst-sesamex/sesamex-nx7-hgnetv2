#ifndef __IMAGE_PROCESS_H__
#define __IMAGE_PROCESS_H__

#include <cstdint>
#include <opencv2/opencv.hpp>
#include <string>
#include <utility>
#include <vector>

#include "bsnn.h"
#include "bsnn_model_load.h"
#include "zutils.h"

// Per-channel normalization for the [0,1] RGB input; set per model family
// in image_process.cpp:
//   ImageNet mean (0.485,0.456,0.406) / std (0.229,0.224,0.225)
#ifndef CLS_MEAN_R
#define CLS_MEAN_R 0.485f
#define CLS_MEAN_G 0.456f
#define CLS_MEAN_B 0.406f
#define CLS_STD_R  0.229f
#define CLS_STD_G  0.224f
#define CLS_STD_B  0.225f
#endif

// Resize short side to size*256/224, center crop size x size. BGR in / BGR out.
cv::Mat preprocess_crop(const cv::Mat& src, int size);

double cls_resize_ms();
double cls_crop_ms();
double cls_pack_ms();

// Normalized RGB -> NCHW/NHWC FP16 (or FP32) following the runtime attributes.
bool fill_model_input(const cv::Mat& bgr, const bsnn_tensor_attr& attr,
                      std::vector<uint8_t>& input_buf, size_t& input_len);

// output0 [1, 1000] logits -> softmax + top5
bool cls_postprocess(const BSNN_MODEL& model, int& class_id, float& score,
                     std::vector<std::pair<int, float>>& top5);

#endif
