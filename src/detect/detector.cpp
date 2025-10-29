#include "detector.hpp"
#include <chrono>
#include <iostream>
#include <thread>
#include <numeric>
#include <opencv2/dnn.hpp>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <map>         // [추가됨]
#include <ctime>       // [추가됨]
#include "json.hpp"    // [추가됨] nlohmann/json (경로는 실제 위치에 맞게 수정)

// nlohmann/json 사용 명시
using json = nlohmann::json;

namespace detect {

// [신규] 현재 시간을 "YYYY-MM-DD HH:MM:SS" 형식으로 반환하는 헬퍼 함수
static std::string get_current_timestamp() {
    auto now = std::chrono::system_clock::now();
    auto in_time_t = std::chrono::system_clock::to_time_t(now);
    
    std::stringstream ss;
    // std::localtime은 스레드 안전하지 않을 수 있으나, C++11 표준에서는 괜찮습니다.
    // 완벽한 스레드 안전성을 위해서는 C++20의 std::format이나 POSIX의 localtime_r을 사용해야 합니다.
    ss << std::put_time(std::localtime(&in_time_t), "%Y-%m-%d %H:%M:%S");
    return ss.str();
}

// 전역 상태: 헤더 수정 없이 사용
static cv::dnn::Net g_net;
static bool g_net_loaded = false;
static int  g_input_size = 640;
static int  g_num_classes = 25; // (이 변수는 현재 사용되지 않음)

// DNN 백엔드
static void setPreferableBackendSafe(cv::dnn::Net& net) {
#if defined(HAVE_CUDA)
    try {
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
        // FP16이 더 빠를 수 있음. 필요 시 FP32로 변경
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA_FP16);
        std::cout << "[Detector] Using CUDA FP16 backend\n";
    } catch (...) {
        net.setPreferableBackend(cv::dnn::DNN_BACKEND_DEFAULT);
        net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
        std::cout << "[Detector] Fallback to CPU backend\n";
    }
#else
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_DEFAULT);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    std::cout << "[Detector] Using CPU backend\n";
#endif
}

// letterbox: 비율 유지 리사이즈+pad 114size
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
	// stride 맞춤
	dw %= stride;
	dh %= stride;
	dw /= 2;
	dh /= 2;

	cv::Mat resized;
	cv::resize(src, resized, cv::Size(new_unpad_w, new_unpad_h), 0, 0, cv::INTER_LINEAR);
	cv::copyMakeBorder(resized, dst, dh, dh, dw, dw, cv::BORDER_CONSTANT, color);

	if (out_scale) *out_scale = r;
	if (out_dw) *out_dw = dw;
	if (out_dh) *out_dh = dh;
}

// YOLO 출력 파서
struct RawDet {
    cv::Rect box;
    float score;
    int cls;
};

static std::vector<RawDet> parseYolo(const cv::Mat& out, float conf_thr, 
					   float scale, int padw, int padh, 
					   int orig_w, int orig_h)
{
    std::vector<RawDet> v;
    int N = 0, D = 0;
    bool three_dims = false;

    if (out.dims == 3) {
        three_dims = true;
	N = out.size[1];
	D = out.size[2];
    } else if (out.dims == 2) {
	N = out.rows;
	D = out.cols;
    } 
    else {
	return v;
    }
    if (D < 6) return v;

    for (int i=0; i<N; ++i) {
	const float* row = nullptr;
        if (three_dims) {
            row = out.ptr<float>(0, i);
        } else {
            row = out.ptr<float>(i);
        }

        float obj = row[4];
        if (obj < conf_thr) continue;

        int best_cls = -1;
        float best_cls_score = 0.f;
        for (int c = 5; c < D; ++c) {
            float s = row[c];
            if (s > best_cls_score) {
                best_cls_score = s;
                best_cls = c - 5;
            }
        }

        float score = obj * best_cls_score;
        if (score < conf_thr) continue;

        // cx,cy,w,h를 원본 좌표로 복원
        float cx = row[0];
        float cy = row[1];
        float ww = row[2];
        float hh = row[3];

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


// detector 구현
Detector::Detector(const Config& cfg):
	cfg_(cfg), camera_(cfg.cam) {}
Detector::~Detector() { 
	stop(); 
}


bool Detector::init() {
    // 모델 로드
    if (!g_net_loaded) {
        try {
	    g_net = cv::dnn::readNetFromONNX(cfg_.model_path);
	    setPreferableBackendSafe(g_net);
	    g_net_loaded = true;
	    std::cout << "[Detector] ONNX loaded: " << cfg_.model_path << "\n";
	} catch (const std::exception& e) {
	    std::cerr << "[Detector] Failed to load ONNX: " << e.what() << "\n";
            return false;
	}
    }
    // 카메라 오픈
    if (!camera_.open()) {
	std::cerr << "[detector] 카메라 초기화 실패\n";
	return false;
    }
    running_.store(true, std::memory_order_release);
    std::thread(&Detector::capture_camera_frames, this).detach();
    return true;
}

void Detector::stop() {
	running_ = false;
	cv.notify_all();
	camera_.close();
}

void Detector::capture_camera_frames() {
    while (running_.load(std::memory_order_acquire)) {
        cv::Mat frame;
        if (!camera_.read(frame) || frame.empty()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            continue;
        }

        // 큐에 밀어넣기
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if ((int)frame_q.size() >= cfg_.queue_size) {
                frame_q.pop(); // 가장 오래된 것 버리기 (드랍 정책)
            }
            frame_q.push(frame);
        }
        cv.notify_one();
    }
}

/**
 * @brief [수정됨] infer_once: 모든 클래스 개수 집계
 */
DetectResult Detector::infer_once(const cv::Mat& frame_bgr) {
    DetectResult r;
    if (!g_net_loaded || frame_bgr.empty()) return r;

    const auto t0 = std::chrono::high_resolution_clock::now();

    // 전처리
    cv::Mat lb;
    float scale = 1.f; int padw = 0, padh = 0;
    letterbox(frame_bgr, lb, cv::Size(640, 640),
	      cv::Scalar(114, 114, 114), true, 32, &scale, &padw, &padh);
    cv::Mat blob = cv::dnn::blobFromImage(lb, 1.0/255.0,
					  cv::Size(640, 640),
					  cv::Scalar(), /*swapRB=*/true, /*crop=*/false);

    // inference
    g_net.setInput(blob);
    std::vector<cv::Mat> outs;
    g_net.forward(outs);
    if (outs.empty()) {
	    std::cerr << "[Detector] forward(): no outputs\n";
        return r;
    }

    // parsing
    auto dets = parseYolo(outs[0], cfg_.conf_threshold, scale, padw, padh,
			 frame_bgr.cols, frame_bgr.rows);

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> clsids;
    for (auto& d: dets) { 
        boxes.push_back(d.box); 
        scores.push_back(d.score); 
        clsids.push_back(d.cls); 
    }

    // NMS 적용
    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, cfg_.conf_threshold, cfg_.nms_threshold, keep);

    // --- [수정됨] Python 로직 이식: 클래스별 개수 집계 ---
    for (int idx : keep) {
        Object obj;
        obj.box = boxes[idx];
        obj.class_id = clsids[idx];
        obj.score = scores[idx];

        // 1. 화면에 그릴 객체 목록에 추가
        r.detections.push_back(obj); 
        
        // 2. 클래스 ID별 개수 집계 (Python의 species_count 딕셔너리)
        r.species_count[obj.class_id]++;
    }
    
    const auto t1 = std::chrono::high_resolution_clock::now();
    r.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    return r;
}

DetectResult Detector::detect_camera(const cv::Mat& frame_bgr) {
    return infer_once(frame_bgr);
}

/**
 * @brief [수정됨] run_loop: JSON 데이터 생성 및 출력
 */
void Detector::run_loop() {
    while (running_.load(std::memory_order_acquire)) {
        cv::Mat frame;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv.wait(lk, [&]{ return !frame_q.empty() || !running_.load(std::memory_order_acquire); });
            if (!running_.load(std::memory_order_acquire)) break;
            frame = frame_q.front();
            frame_q.pop();
        }

        auto res = detect_camera(frame);

        // --- [신규] 감지된 객체가 있을 경우 JSON 생성 ---
        if (res.object_detected()) {
            json j; // JSON 객체 생성

            // 1. 고정값 채우기
            j["detection_time"] = get_current_timestamp();
            j["detection_type"] = "Camera";
            j["latitude"] = "37.500000";
            j["longitude"] = "126.900000";
            j["re_detection_minutes"] = 0;
            j["repellent_device_serial_id"] = "1";
            j["repellent_sound_id"] = "1"; // 예제처럼 1로 고정

            // 2. 'species' 객체 채우기 (클래스 ID -> 이름 변환)
            json species_obj;
            for (const auto& pair : res.species_count) {
                int class_id = pair.first;
                int count = pair.second;
                
                std::string class_name;
                // Config의 class_names 맵에서 ID로 이름 찾기
                if (cfg_.class_names.count(class_id)) {
                    class_name = cfg_.class_names.at(class_id);
                } else {
                    class_name = "cls_" + std::to_string(class_id); // 이름이 없으면 "cls_ID"
                }
                species_obj[class_name] = count;
            }
            j["species"] = species_obj;

            // 3. JSON 문자열을 콘솔에 출력
            // INFO:Raw Received: {"detection_time":...} 형식
            std::cout << "INFO:Raw Received: " << j.dump() << std::endl;
        }

        // --- [수정됨] 화면에 그리기 (모든 감지 객체) ---
        if (cfg_.show_window) {
            for (const auto& obj : res.detections) {
                cv::rectangle(frame, obj.box, cv::Scalar(0, 255, 0), 2); // 초록색 bbox
                
                // 클래스 ID와 신뢰도 표시
                std::string label;
                if (cfg_.class_names.count(obj.class_id)) {
                    label = cfg_.class_names.at(obj.class_id);
                } else {
                    label = "cls_" + std::to_string(obj.class_id);
                }
                label += ": " + std::to_string(obj.score).substr(0, 4);

                cv::Point text_org(obj.box.x, std::max(0, obj.box.y - 8));
                cv::putText(frame, label, text_org,
                            cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 255), 2);
            }
            cv::imshow("Camera Feed", frame);
            if (cv::waitKey(1) == 'q') { stop(); break; }
        }
    }
    if (cfg_.show_window) cv::destroyAllWindows();
}
} // namespace detect