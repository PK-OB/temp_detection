#include "detect/detector.hpp"
#include <iostream>
#include <map> // [추가]

// GStreamer 파이프라인 (기존과 동일)
const std::string GST_PIPELINE = 
    "nvarguscamerasrc sensor-id=0 ! "
    "video/x-raw(memory:NVMM),width=1920,height=1080,framerate=30/1,format=NV12 ! "
    "nvvidconv ! "
    "video/x-raw,width=960,height=540,format=BGRx ! "
    "videoconvert ! video/x-raw,format=BGR ! "
    "appsink drop=true max-buffers=1 sync=false";

int main() {
    // 1. Detector 설정 초기화
    detect::Detector::Config cfg;
    
    // 1-1. 카메라 설정
    cfg.cam.gst_pipeline = GST_PIPELINE;
    
    // 1-2. 모델 및 추론 설정
    // [!!!] 이 경로는 실제 환경에 맞게 수정해야 합니다.
    cfg.model_path = "/home/nano/cpp_repellent/src/detect/yolo11n.onnx"; 
    cfg.conf_threshold = 0.25f; 
    cfg.nms_threshold = 0.45f;
    cfg.show_window = true;
    
    // 1-3. [!!! 중요 !!!] 클래스 ID와 이름 매핑
    // 사용 중인 yolo11n.onnx 모델의 클래스 ID에 맞게 수정해야 합니다.
    // (예시: COCO 데이터셋 기준)
    cfg.class_names = {
        {0, "bulbul"},
        {1, "crow"},
        {2, "sparrow"},
        {3, "jay"},
        {4, "magpie"},
        {5, "pigeon"},
        {6, "sandpiper"},
        {7, "gull"},
        {8, "coot"},
        {9, "aythya_americana"},
        {10, "spot_billed_duck"},
        {11, "cormorant"},
        {12, "eastern_great_egret"},
        {13, "grey_heron"},
        {14, "common_sandpiper"},
        {15, "water_deer"},
        {16, "racoon"},
        {17, "roe_deer"},
        {18, "squirell"},
        {19, "wild_boar"},
        {20, "aslatic_black_bear"},
        {21, "grey_heron_plus"},
        {22, "weasel"},
        {23, "siberian_chipmunk"},
        {24, "hare"}
    };
    // (Python 코드의 model.names[cls]와 동일한 역할)


    // 2. Detector 생성 및 초기화
    detect::Detector detector(cfg);
    if (!detector.init()) {
        std::cerr << "Detector 초기화에 실패했습니다." << std::endl;
        return -1;
    }

    // 3. 메인 루프 실행
    std::cout << "Detector 루프를 시작합니다. (종료: 'q' 키)" << std::endl;
    try {
        detector.run_loop();
    } catch (const std::exception& e) {
        std::cerr << "오류 발생: " << e.what() << std::endl;
    }

    std::cout << "프로그램을 종료합니다." << std::endl;
    return 0;
}