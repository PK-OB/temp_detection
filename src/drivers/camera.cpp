#include "camera.hpp"
#include <iostream>

namespace drivers {

Camera::Camera(const Config& cfg) : cfg_(cfg) {}
Camera::~Camera() { close(); }

bool Camera::open() {
    if (!cfg_.gst_pipeline.empty()) {
	cap_.open(cfg_.gst_pipeline, cv::CAP_GSTREAMER);
    } else {
	cap_.open(cfg_.cam_index);
	cap_.set(cv::CAP_PROP_FRAME_WIDTH, cfg_.width);
	cap_.set(cv::CAP_PROP_FRAME_HEIGHT, cfg_.height);
	cap_.set(cv::CAP_PROP_FPS, cfg_.fps);
        }
	if (!cap_.isOpened()) {
		std::cerr << "[Camera] Failed to open\n";
		return false;
	}
    std::cout << "[Camera] opened\n";
    return true;
}

bool Camera::is_opened() const { return cap_.isOpened(); }

bool Camera::read(cv::Mat& frame) {
    if (!cap_.isOpened()) return false;
    if (!cap_.read(frame) || frame.empty()) return false;
    // OpenCV는 BGR로 반환하므로 별도 변환 불필요
    return true;
}

void Camera::close() {
    if (cap_.isOpened()) {
        cap_.release();
    }
}

} // namespace drivers
