// cpp lib
#pragma once
#include <string>
#include <atomic>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <string>
#include <vector>
#include <algorithm> // std::max_element용

// third-party lib
#include <opencv2/opencv.hpp>
// user made lib
#include "drivers/camera.hpp"

namespace detect {

/**
 * @brief 단일 감지 객체 정보
 */
struct Object {
    cv::Rect box;
    int class_id;
    float score;
    double distance_m{0.0}; // 추정된 거리 (meters)
};

/**
 * @brief 추론 결과 (프레임 내 모든 객체)
 */
struct DetectResult {
    std::vector<Object> objects; // 감지된 *타겟* 객체 목록
    double elapsed_ms{0.0};

    // --- Helper-lar ---
    bool object_detected() const { return !objects.empty(); }
    int count() const { return (int)objects.size(); }

    // 가장 신뢰도 높은 객체 반환
    const Object* top_object() const {
        if (objects.empty()) return nullptr;
        auto it = std::max_element(objects.begin(), objects.end(),
            [](const Object& a, const Object& b) { return a.score < b.score; });
        return &(*it);
    }
};


class Detector {
public:
    struct Config {
        drivers::Camera::Config cam;// 카메라 설정
        std::string model_path;     // ONNX/TensorRT model path
        bool show_window{true};     // 디스플레이 여부
        float conf_threshold{0.25}; // 신뢰도 임계값
        int queue_size{5};	        // 프레임 큐 크기
        bool use_pir{false};

        // --- [추가됨] 거리 추정 파라미터 ---
        float object_width_m{0.20f}; // 객체의 실제 세계 너비 (meters)
        float focal_length_px{135.0f}; // 카메라 초점 거리 (pixels)
        
        /**
         * @brief 거리를 계산할 타겟 클래스 ID.
         * (예: COCO 'bird'는 14). -1이면 모든 클래스.
         */
        int target_class_id{14};
        float nms_threshold{0.45f};   // NMS (Non-Maximum Suppression) 임계값
    };

    explicit Detector(const Config& cfg);
    ~Detector();

    // 초기화: 카메라 오프, 워커 스레드 시작 등
    bool init();

    // 메인 루프(모션 감지 --> 프레임 꺼내서 추론 --> 후처리 표시)
    void run_loop();

    // 종료: 스레드 종료, 카메라 닫기
    void stop();

    // 단일 프레임 추론
    DetectResult detect_camera(const cv::Mat& frame_bgr);     // 1 framre inference

private:
    // 내부 워커: 카메라에서 프레임을 받아 큐에 적재
    void capture_camera_frames();	// camera -> queue

    // 추론 함수
    DetectResult infer_once(const cv::Mat& frame);	// model inference

private:
    Config cfg_;
    drivers::Camera camera_;

    // frame queue
    std::queue<cv::Mat> 	frame_q;
    std::mutex 			mtx_;
    std::condition_variable 	cv;
    std::atomic<bool> 		running_{false};
};

} // namespace detect