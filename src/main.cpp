#include "detect/detector.hpp"
#include <iostream>

int main() {
    detect::Detector::Config cfg;

    // Jetson CSI + GStreamer 파이프라인 (gst-launch에서 성공한 설정 기반)
    cfg.cam.gst_pipeline =
        "nvarguscamerasrc sensor-id=0 ! "
        "video/x-raw(memory:NVMM),width=1920,height=1080,framerate=30/1,format=NV12 ! "
        "nvvidconv ! video/x-raw,format=BGRx ! "
        "videoconvert ! video/x-raw,format=BGR ! "
        "appsink drop=true max-buffers=1 sync=false";

    // 모델 경로 (필수)
    cfg.model_path = "/home/nano/cpp_repellent/src/detect/yolo11n.onnx";
    cfg.conf_threshold = 0.25f;
    cfg.queue_size = 5;
    cfg.show_window = true; // 화면 표시 여부

    detect::Detector det(cfg);
    if (!det.init()) {
        std::cerr << "Detector init failed\n";
        return 1;
    }

    det.run_loop();
    return 0;
}
