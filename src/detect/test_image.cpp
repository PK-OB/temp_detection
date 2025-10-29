#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <iostream>
#include <string>
#include <vector>
#include <map>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <ctime>
#include <numeric>
#include <algorithm> // For std::min, std::max

// nlohmann/json.hpp (경로가 맞는지 확인하세요. 예: "detect/json.hpp")
#include "detect/json.hpp" 
using json = nlohmann::json;

// --- 설정값 (!!! 본인 환경에 맞게 수정 !!!) ---
const std::string IMAGE_PATH = "/home/nano/my_test_bird.jpg"; // [!!!] 테스트할 이미지 경로
const std::string MODEL_PATH = "/home/nano/cpp_repellent/src/detect/yolo11n.onnx"; // [!!!] 모델 경로
const float CONF_THR = 0.25f;
const float NMS_THR = 0.45f;
const int INPUT_W = 640;
const int INPUT_H = 640;

// 클래스 이름 맵 (main.cpp에서 복사)
const std::map<int, std::string> CLASS_NAMES = {
    {0, "bulbul"}, {1, "crow"}, {2, "sparrow"}, {3, "jay"}, {4, "magpie"}, 
    {5, "pigeon"}, {6, "sandpiper"}, {7, "gull"}, {8, "coot"}, {9, "aythya_americana"}, 
    {10, "spot_billed_duck"}, {11, "cormorant"}, {12, "eastern_great_egret"}, 
    {13, "grey_heron"}, {14, "common_sandpiper"}, {15, "water_deer"}, {16, "racoon"}, 
    {17, "roe_deer"}, {18, "squirell"}, {19, "wild_boar"}, {20, "aslatic_black_bear"}, 
    {21, "grey_heron_plus"}, {22, "weasel"}, {23, "siberian_chipmunk"}, {24, "hare"}
};
// ---

// detector.cpp에서 가져온 헬퍼 함수들
// (get_current_timestamp, setPreferableBackendSafe, letterbox, RawDet, parseYolo)

static std::string get_current_timestamp() {
    auto now = std::chrono::system_clock::now();
    auto in_time_t = std::chrono::system_clock::to_time_t(now);
    std::stringstream ss;
    ss << std::put_time(std::localtime(&in_time_t), "%Y-%m-%d %H:%M:%S");
    return ss.str();
}

static void setPreferableBackendSafe(cv::dnn::Net& net) {
#if defined(HAVE_CUDA)
    try {
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA_FP16);
        std::cout << "[Tester] Using CUDA FP16 backend\n";
    } catch (...) {
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_DEFAULT);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        std::cout << "[Tester] Fallback to CPU backend\n";
    }
#else
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_DEFAULT);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    std::cout << "[Tester] Using CPU backend\n";
#endif
}

static void letterbox(const cv::Mat& src, cv::Mat& dst, cv::Size new_shape, 
		      cv::Scalar color = cv::Scalar(114, 114, 114),
		      bool scaleup = true, int stride = 32,
		      float* out_scale = nullptr, int* out_dw = nullptr, int* out_dh = nullptr)
{
	int h = src.rows, w = src.cols;
	float r = std::min((float)new_shape.height / (float)h,
			   (float)new_shape.width  / (float)w);
	if (!scaleup) r = std::min(r, 1.0f);
	int new_unpad_w = std::round(w * r);
	int new_unpad_h = std::round(h * r);
	int dw = new_shape.width - new_unpad_w;
	int dh = new_shape.height- new_unpad_h;
	dw %= stride; dh %= stride;
	dw /= 2; dh /= 2;
	cv::Mat resized;
	cv::resize(src, resized, cv::Size(new_unpad_w, new_unpad_h), 0, 0, cv::INTER_LINEAR);
	cv::copyMakeBorder(resized, dst, dh, dh, dw, dw, cv::BORDER_CONSTANT, color);
	if (out_scale) *out_scale = r;
	if (out_dw) *out_dw = dw;
	if (out_dh) *out_dh = dh;
}

struct RawDet { cv::Rect box; float score; int cls; };

static std::vector<RawDet> parseYolo(const cv::Mat& out, float conf_thr, 
					   float scale, int padw, int padh, 
					   int orig_w, int orig_h)
{
    std::vector<RawDet> v;
    int N = 0, D = 0;
    bool three_dims = false;
    if (out.dims == 3) {
        three_dims = true; N = out.size[1]; D = out.size[2];
    } else if (out.dims == 2) {
	N = out.rows; D = out.cols;
    } else { return v; }
    if (D < 6) return v;
    for (int i=0; i<N; ++i) {
	const float* row = nullptr;
        if (three_dims) { row = out.ptr<float>(0, i); }
        else { row = out.ptr<float>(i); }
        float obj = row[4];
        if (obj < conf_thr) continue;
        int best_cls = -1; float best_cls_score = 0.f;
        for (int c = 5; c < D; ++c) {
            float s = row[c];
            if (s > best_cls_score) { best_cls_score = s; best_cls = c - 5; }
        }
        float score = obj * best_cls_score;
        if (score < conf_thr) continue;
        float cx = row[0], cy = row[1], ww = row[2], hh = row[3];
        float x = (cx - ww * 0.5f) - padw;
        float y = (cy - hh * 0.5f) - padh;
        x /= scale; y /= scale; ww /= scale; hh /= scale;
        int ix = std::max(0, (int)std::round(x));
        int iy = std::max(0, (int)std::round(y));
        int iw = (int)std::round(ww);
        int ih = (int)std::round(hh);
        if (ix + iw > orig_w) iw = orig_w - ix;
        if (iy + ih > orig_h) ih = orig_h - iy;
        if (iw <= 0 || ih <= 0) continue;
        v.push_back({cv::Rect(ix, iy, iw, ih), score, best_cls});
    }
    return v;
}

// --- 메인 테스트 함수 ---
int main() {
    // 1. 모델 로드
    cv::dnn::Net net;
    try {
        net = cv::dnn::readNetFromONNX(MODEL_PATH);
        setPreferableBackendSafe(net);
        std::cout << "[Tester] ONNX loaded: " << MODEL_PATH << "\n";
    } catch (const std::exception& e) {
        std::cerr << "[Tester] Failed to load ONNX: " << e.what() << "\n";
        return -1;
    }

    // 2. 이미지 로드
    cv::Mat img = cv::imread(IMAGE_PATH);
    if (img.empty()) {
        std::cerr << "[Tester] Failed to load image: " << IMAGE_PATH << "\n";
        return -1;
    }
    std::cout << "[Tester] Image loaded: " << IMAGE_PATH << "\n";

    // 3. 전처리
    cv::Mat lb;
    float scale = 1.f; int padw = 0, padh = 0;
    letterbox(img, lb, cv::Size(INPUT_W, INPUT_H),
	      cv::Scalar(114, 114, 114), true, 32, &scale, &padw, &padh);
    cv::Mat blob = cv::dnn::blobFromImage(lb, 1.0/255.0,
					  cv::Size(INPUT_W, INPUT_H),
					  cv::Scalar(), /*swapRB=*/true, /*crop=*/false);

    // 4. 추론
    net.setInput(blob);
    std::vector<cv::Mat> outs;
    net.forward(outs);
    if (outs.empty()) {
	    std::cerr << "[Tester] forward(): no outputs\n";
        return -1;
    }

    // 5. 후처리 (파싱 및 NMS)
    auto dets = parseYolo(outs[0], CONF_THR, scale, padw, padh,
			 img.cols, img.rows);
    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> clsids;
    for (auto& d: dets) { 
        boxes.push_back(d.box); 
        scores.push_back(d.score); 
        clsids.push_back(d.cls); 
    }
    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, CONF_THR, NMS_THR, keep);

    // 6. 클래스별 개수 집계
    std::map<int, int> species_count;
    for (int idx : keep) {
        species_count[clsids[idx]]++;
    }

    // 7. JSON 생성 및 출력
    if (!keep.empty()) {
        json j;
        j["detection_time"] = get_current_timestamp();
        j["detection_type"] = "Camera"; // (고정값)
        j["latitude"] = "37.500000";
        j["longitude"] = "126.900000";
        j["re_detection_minutes"] = 0;
        j["repellent_device_serial_id"] = "1";
        j["repellent_sound_id"] = "1";

        json species_obj;
        for (const auto& pair : species_count) {
            int class_id = pair.first;
            int count = pair.second;
            std::string class_name = CLASS_NAMES.count(class_id) ? 
                                     CLASS_NAMES.at(class_id) : 
                                     ("cls_" + std::to_string(class_id));
            species_obj[class_name] = count;
        }
        j["species"] = species_obj;

        std::cout << "INFO:Raw Received: " << j.dump() << std::endl;
    } else {
        std::cout << "[Tester] No objects detected." << std::endl;
    }

    // 8. (선택 사항) 결과 이미지 표시
    for (int idx : keep) {
        cv::Rect box = boxes[idx];
        int class_id = clsids[idx];
        std::string label = CLASS_NAMES.count(class_id) ? 
                            CLASS_NAMES.at(class_id) : 
                            ("cls_" + std::to_string(class_id));
        
        cv::rectangle(img, box, cv::Scalar(0, 255, 0), 2);
        cv::Point text_org(box.x, std::max(0, box.y - 8));
        cv::putText(img, label, text_org,
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 2);
    }
    cv::imshow("Test Result", img);
    std::cout << "[Tester] Press any key to exit." << std::endl;
    cv::waitKey(0); // 키 입력 대기

    return 0;
}