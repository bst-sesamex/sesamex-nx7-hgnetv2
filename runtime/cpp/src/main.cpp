/*******************************************************************************
 * Copyright(c) Black Sesame Technologies Inc., All right reserved.
 *
 * hgnetv2 classification deployment demo for BST NX-7100-D032-L.
 *   ImageNet-1k 1000-class logits; softmax / Top-K on CPU.
 ******************************************************************************/

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "bsnn_model_load.h"
#include "imagenet_info.h"
#include "image_process.h"

using namespace std;

struct RunStats {
    double resize_ms      = 0.0;
    double pack_ms        = 0.0;
    double model_io_ms    = 0.0;
    double infer_ms       = 0.0;
    double postprocess_ms = 0.0;
    double total_ms       = 0.0;
};

static void print_tensor_attr(const char* tag, const bsnn_tensor_attr& attr)
{
    printf("[cls] %s name=%s dims=[", tag, attr.name ? attr.name : "?");
    for (int i = 0; i < attr.dims_size; ++i) {
        printf("%s%u", (i == 0) ? "" : ",", attr.dims[i]);
    }
    printf("] dtype=%u dorder=%s size=%zu\n", attr.dtype,
           (attr.dorder == BSNN_TENSOR_NHWC) ? "NHWC" : "NCHW",
           static_cast<size_t>(attr.size));
}

static void print_top5(const vector<pair<int, float>>& top5)
{
    printf("-> Classification top5:\n");
    for (const auto& pr : top5) {
        const string name = imagenet_class_list()[static_cast<size_t>(pr.first)];
        printf("  %-30s id=%3d  p=%.4f\n", name.c_str(), pr.first,
               static_cast<double>(pr.second));
    }
}

// Top-5 overlay in the top-right corner of the output image (black panel,
// white text) — same style as the cls template.
static void draw_top5(cv::Mat& img, const vector<pair<int, float>>& top5)
{
    const double fs = 0.45;
    const int th = 1, pad = 4, gap = 2;

    vector<string> lines;
    int max_w = 0, line_h = 0, base_max = 0;
    for (const auto& pr : top5) {
        char buf[256];
        snprintf(buf, sizeof(buf), "%s %.4f",
                 imagenet_class_list()[static_cast<size_t>(pr.first)].c_str(),
                 static_cast<double>(pr.second));
        lines.push_back(buf);
        int base = 0;
        const cv::Size ts = cv::getTextSize(lines.back(), cv::FONT_HERSHEY_SIMPLEX,
                                            fs, th, &base);
        max_w = max(max_w, ts.width);
        line_h = max(line_h, ts.height);
        base_max = max(base_max, base);
    }
    if (lines.empty()) {
        return;
    }

    const int panel_w = max_w + 2 * pad;
    const int panel_h = static_cast<int>(lines.size()) * line_h
                        + (static_cast<int>(lines.size()) - 1) * gap + 2 * pad;
    const int x1 = max(0, img.cols - panel_w - pad);
    const int y1 = pad;
    cv::rectangle(img, cv::Point(x1, y1), cv::Point(x1 + panel_w, y1 + panel_h),
                  cv::Scalar(0, 0, 0), cv::FILLED);
    int y = y1 + pad;
    for (const auto& s : lines) {
        cv::putText(img, s, cv::Point(x1 + pad, y + line_h - 2),
                    cv::FONT_HERSHEY_SIMPLEX, fs, cv::Scalar(255, 255, 255), th,
                    cv::LINE_AA);
        y += line_h + gap;
    }
}

static RunStats g_last_stats;
static string g_out_image_path;   // -o target, empty = no output image

static BSNN_RET run_inference(cv::Mat& img, BSNN_MODEL& bsnn_model, Timer& fps)
{
    const auto& in_attrs = bsnn_model.GetInputAttrs();
    if (in_attrs.empty()) {
        fprintf(stderr, "[cls] model has no input tensor\n");
        return BSNN_ERR_INVALID;
    }

    // model input size from the runtime attr
    int size = 224;
    const bsnn_tensor_attr& in_attr = in_attrs[0];
    for (int i = 0; i < in_attr.dims_size; ++i) {
        if (in_attr.dims[i] != 1 && in_attr.dims[i] != 3) {
            size = static_cast<int>(in_attr.dims[i]);
            break;
        }
    }

    fps.reset();

    cv::Mat crop = preprocess_crop(img, size);
    vector<uint8_t> input_buf;
    size_t input_img_len = 0;
    if (!fill_model_input(crop, in_attr, input_buf, input_img_len)) {
        return BSNN_ERR_INVALID;
    }

    Timer run_timer;
    run_timer.reset();
    if (!bsnn_model.Run(input_buf.data(), input_img_len)) {
        return BSNN_NOK;
    }
    const double run_total_ms = run_timer.elapsed_micro() / 1000.0;
    const double infer_ms     = bsnn_model.GetLastInferMs();

    Timer post_timer;
    post_timer.reset();
    int cls_id = -1;
    float cls_score = 0.0f;
    vector<pair<int, float>> top5;
    if (!cls_postprocess(bsnn_model, cls_id, cls_score, top5)) {
        return BSNN_NOK;
    }
    const double postprocess_ms = post_timer.elapsed_micro() / 1000.0;

    print_top5(top5);

    if (!g_out_image_path.empty()) {
        cv::Mat ann = img.clone();
        draw_top5(ann, top5);
        std::filesystem::path out_path(g_out_image_path);
        if (out_path.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(out_path.parent_path(), ec);
        }
        if (!cv::imwrite(g_out_image_path, ann)) {
            fprintf(stderr, "Warning: failed to write result image: %s\n",
                    g_out_image_path.c_str());
        }
    }

    RunStats s;
    s.resize_ms      = cls_resize_ms();
    s.pack_ms        = cls_pack_ms();
    s.model_io_ms    = run_total_ms - infer_ms;
    s.infer_ms       = infer_ms;
    s.postprocess_ms = postprocess_ms;
    s.total_ms       = fps.elapsed_micro() / 1000.0;
    g_last_stats     = s;

    bsnn_model.ReleaseOutputBuffer();
    return BSNN_SUCCESS;
}

static void print_usage(const char* prog)
{
    printf("Usage: %s [options]\n", prog);
    printf("  -i, --image <path>     input image (default: ./sample.jpg)\n");
    printf("  -m, --model <path>     BSNN model dir or metadata.bin (default: ./model)\n");
    printf("      --loop <n>         run n times, 0 = infinite (default: 1)\n");
    printf("  -o, --output <path>    annotated output image (top-5 overlay)\n");
    printf("  -h, --help             show this help\n");
}

int main(int argc, char* argv[])
{
    string in_image_path   = "./sample.jpg";
    string bsnn_model_path = "./model";
    int loop_count = 1;

    for (int i = 1; i < argc; i++) {
        const string arg = argv[i];
        auto need_value = [&](const char* opt) -> bool {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires a value\n", opt);
                return false;
            }
            return true;
        };

        if (arg == "-i" || arg == "--image") {
            if (!need_value(arg.c_str())) return -1;
            in_image_path = argv[++i];
        } else if (arg == "-m" || arg == "--model") {
            if (!need_value(arg.c_str())) return -1;
            bsnn_model_path = argv[++i];
        } else if (arg == "-o" || arg == "--output") {
            if (!need_value(arg.c_str())) return -1;
            g_out_image_path = argv[++i];
        } else if (arg == "--loop") {
            if (!need_value(arg.c_str())) return -1;
            loop_count = std::stoi(argv[++i]);
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg[0] != '-') {
            if (in_image_path == "./sample.jpg") {
                in_image_path = arg;
            } else if (bsnn_model_path == "./model") {
                bsnn_model_path = arg;
            }
        } else {
            fprintf(stderr, "Warning: unknown option: %s\n", arg.c_str());
        }
    }

    BSNN_MODEL bsnn_model(bsnn_model_path);
    if (!bsnn_model.model_init_succ_) {
        cerr << "Error: Model initialization failed: " << bsnn_model_path << endl;
        return -1;
    }

    const auto& in_attrs  = bsnn_model.GetInputAttrs();
    const auto& out_attrs = bsnn_model.GetOutputAttrs();
    for (size_t i = 0; i < in_attrs.size(); ++i) {
        print_tensor_attr("input ", in_attrs[i]);
    }
    for (size_t i = 0; i < out_attrs.size(); ++i) {
        print_tensor_attr("output", out_attrs[i]);
    }

    Timer time, fps;
    int current_loop = 0;
    BSNN_RET ret = BSNN_SUCCESS;
    vector<RunStats> all_stats;
    RunStats last_stats;

    while (loop_count == 0 || current_loop < loop_count) {
        if (loop_count != 1 && (current_loop % 100 == 0 || current_loop == loop_count - 1)) {
            printf("--- Loop Execution: %d ---\n", current_loop + 1);
        }

        cv::Mat img = cv::imread(in_image_path);
        if (img.empty()) {
            printf("img.empty = %d (%s)\n", img.empty(), in_image_path.c_str());
            ret = BSNN_ERR_INVALID;
            break;
        }

        ret = run_inference(img, bsnn_model, fps);
        if (ret != BSNN_SUCCESS) {
            break;
        }
        last_stats = g_last_stats;
        if (loop_count != 1) {
            all_stats.push_back(last_stats);
        }
        current_loop++;
    }

    if (!all_stats.empty()) {
        double sum_resize = 0, sum_pack = 0, sum_io = 0;
        double sum_infer = 0, sum_post = 0, sum_total = 0;
        for (const auto& s : all_stats) {
            sum_resize += s.resize_ms;
            sum_pack   += s.pack_ms;
            sum_io     += s.model_io_ms;
            sum_infer  += s.infer_ms;
            sum_post   += s.postprocess_ms;
            sum_total  += s.total_ms;
        }
        const int n = static_cast<int>(all_stats.size());
        printf("\n========== Loop Statistics (%d runs) ==========\n", n);
        printf("  Resize      avg: %6.2f ms\n", sum_resize / n);
        printf("  InputCvt    avg: %6.2f ms\n", sum_pack / n);
        printf("  BSNN IO     avg: %6.2f ms\n", sum_io / n);
        printf("  Inference   avg: %6.2f ms\n", sum_infer / n);
        printf("  Infer FPS   avg: %7.2f   (only inference)\n",
               1000.0 * n / sum_infer);
        printf("  Postprocess avg: %6.2f ms\n", sum_post / n);
        printf("  Total       avg: %6.2f ms   avg FPS: %.2f\n", sum_total / n,
               1000.0 * n / sum_total);
        printf("================================================\n");
    } else if (ret == BSNN_SUCCESS) {
        printf("\n========== Single Run ==========\n");
        printf("  Resize      : %6.2f ms\n", last_stats.resize_ms);
        printf("  InputCvt    : %6.2f ms\n", last_stats.pack_ms);
        printf("  BSNN IO     : %6.2f ms\n", last_stats.model_io_ms);
        printf("  Inference   : %6.2f ms\n", last_stats.infer_ms);
        printf("  Infer FPS   : %7.2f   (only inference)\n",
               last_stats.infer_ms > 0.0 ? 1000.0 / last_stats.infer_ms : 0.0);
        printf("  Postprocess : %6.2f ms\n", last_stats.postprocess_ms);
        printf("  Total       : %6.2f ms\n", last_stats.total_ms);
        printf("================================\n");
    }

    if (ret != BSNN_SUCCESS) {
        cerr << "Error: Program execution failed with code " << ret << endl;
        return -1;
    }

    printf("SUCCESS\n");
    return 0;
}
