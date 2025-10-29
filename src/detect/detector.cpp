#include "detector.hpp"
#include <chrono>
#include <iostream>
#include <thread>
#include <numeric>
#include <opencv2/dnn.hpp>
#include <sstream>   // [추가됨] 라벨 포매팅용
#include <iomanip>   // [추가됨] std::setprecision용
#include <algorithm> // [추가됨] std::max_element용

namespace detect {

// ... (setPreferableBackendSafe, letterbox, parseYolo 함수는 변경 없음) ...
// 전역 상태: 헤더 수정 없이 사용
static cv::dnn::Net g_net;
static bool g_net_loaded = false;
static int  g_input_size = 640;
static int  g_num_classes = 25;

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

// ... (init, stop, capture_camera_frames 함수는 변경 없음) ...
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
 * @brief [수정됨] infer_once: NMS 및 거리 계산 로직 추가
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

    // --- [추가됨] NMS 적용 (버그 수정) ---
    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, cfg_.conf_threshold, cfg_.nms_threshold, keep);

    // --- [추가됨] Python 로직 이식: 타겟 필터링 및 거리 계산 ---
    for (int idx : keep) { // NMS를 통과한 인덱스만 순회
        
        // 1. Python의 'bird' 클래스 필터링 로직
        if (cfg_.target_class_id == -1 || clsids[idx] == cfg_.target_class_id) {
            
            Object obj;
            obj.box = boxes[idx];
            obj.class_id = clsids[idx];
            obj.score = scores[idx];

            // 2. Python의 거리 계산 로직
            int pixel_width = std::max(1, obj.box.width); // 0으로 나누기 방지
            obj.distance_m = (cfg_.object_width_m * cfg_.focal_length_px) / (float)pixel_width;

            r.objects.push_back(obj); // 결과 리스트에 추가
        }
    }
    
    const auto t1 = std::chrono::high_resolution_clock::now();
    r.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    return r;
}

DetectResult Detector::detect_camera(const cv::Mat& frame_bgr) {
    return infer_once(frame_bgr);
}

/**
 * @brief [수정됨] run_loop: 감지 결과(거리 포함) 그리기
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

        // --- [수정됨] 감지 결과를 프레임에 그리기 (Python 로직) ---
        for (const auto& obj : res.objects) {
            // 1. Bounding box 그리기
            cv::rectangle(frame, obj.box, cv::Scalar(255, 0, 0), 2); // 파란색 bbox

            // 2. 라벨 텍스트 포매팅 (예: "cls_14 | 1.23 m")
            std::ostringstream ss;
            ss << "cls_" << obj.class_id << " | " << std::fixed << std::setprecision(2) << obj.distance_m << " m";
            std::string label = ss.str();

            // 3. 텍스트 그리기
            cv::Point text_org(obj.box.x, std::max(0, obj.box.y - 8));
            cv::putText(frame, label, text_org,
                        cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 0), 2); // 초록색 텍스트
        }
        
        // 콘솔 출력 (optional)
	if (res.object_detected()) {
            const Object* top = res.top_object();
            if (top) {
                std::cout << "[Detector] Top: cls_" << top->class_id
                          << " @ " << std::fixed << std::setprecision(2) << top->distance_m << " m"
                          << " (Total: " << res.count() << ")"
                          << " (" << res.elapsed_ms << " ms)"
                          << std::endl;
            }
        }
        // --- [수정 끝] ---

	if (cfg_.show_window) {
            cv::imshow("Camera Feed", frame); // 결과가 그려진 프레임 표시
            if (cv::waitKey(1) == 'q') { stop(); break; }
        }
    }
    if (cfg_.show_window) cv::destroyAllWindows();
}
} // namespace detect