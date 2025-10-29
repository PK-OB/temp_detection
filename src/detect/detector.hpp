// cpp lib
#pragma once
#include <string>
#include <atomic>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <string>
#include <vector>
#include <map> // [추가됨]

// third-party lib
#include <opencv2/opencv.hpp>
// user made lib
#include "drivers/camera.hpp"

namespace detect {

/**
 * @brief 단일 감지 객체 정보 (거리 정보는 유지)
 */
struct Object {
    cv::Rect box;
    int class_id;
    float score;
    double distance_m{0.0}; 
};

/**
 * @brief [수정됨] 추론 결과 (Python 로직처럼 클래스별 개수 집계)
 */
struct DetectResult {
    // [신규] <클래스 ID, 개수> 맵
    std::map<int, int> species_count;
    // [유지] 화면에 그리기 위한 모든 감지 객체 정보
    std::vector<Object> detections;
    double elapsed_ms{0.0};

    bool object_detected() const { return !detections.empty(); }
};


class Detector {
public:
    struct Config {
        drivers::Camera::Config cam;
        std::string model_path;     
        bool show_window{true};     
        float conf_threshold{0.25f}; 
        int queue_size{5};	        
        bool use_pir{false};
        
        // [수정됨] NMS 임계값 (이전 단계에서 추가됨)
        float nms_threshold{0.45f};

        // --- [삭제됨] 거리 추정 파라미터 (더 이상 주 로직이 아님) ---
        // float object_width_m{0.20f};
        // float focal_length_px{135.0f};

        /**
         * @brief [신규] 클래스 ID와 이름 매핑
         * JSON 출력 시 "magpie", "sparrow" 같은 이름에 필요
         */
        std::map<int, std::string> class_names;
    };

    explicit Detector(const Config& cfg);
    ~Detector();

    bool init();
    void run_loop();
    void stop();
    DetectResult detect_camera(const cv::Mat& frame_bgr);

private:
    void capture_camera_frames();
    DetectResult infer_once(const cv::Mat& frame);

private:
    Config cfg_;
    drivers::Camera camera_;
    std::queue<cv::Mat> 	frame_q;
    std::mutex 			mtx_;
    std::condition_variable 	cv;
    std::atomic<bool> 		running_{false};
};

} // namespace detect