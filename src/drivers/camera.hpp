#pragma once
#include <string>
#include <opencv2/opencv.hpp>

namespace drivers {

class Camera {
public:
    struct Config {
        // 하나만 쓰면 됨: USB 웹캠이면 cam_index, CSI 카메라면 gst 파이프라인
        int cam_index{0};
        std::string gst_pipeline{};
        int width{1920};
        int height{1080};
        int fps{30};
    };

    explicit Camera(const Config& cfg);
    ~Camera();

    bool open();
    bool is_opened() const;
    bool read(cv::Mat& frame);   // BGR 프레임
    void close();

private:
    Config cfg_;
    cv::VideoCapture cap_;
};

} // namespace drivers
