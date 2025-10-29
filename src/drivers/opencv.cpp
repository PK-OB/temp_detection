#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/imgproc.hpp>
#include <iostream>

int main() {
    std::string pipeline =
        "nvarguscamerasrc sensor-id=0 ! "
        "video/x-raw(memory:NVMM),width=1920,height=1080,framerate=30/1,format=NV12 ! "
        "nvvidconv ! video/x-raw,format=BGRx ! "
        "videoconvert ! video/x-raw,format=BGR ! "
        "appsink drop=true max-buffers=1 sync=false";

    cv::VideoCapture cap(pipeline, cv::CAP_GSTREAMER);
    if (!cap.isOpened()) { std::cerr << "카메라 열기 실패\n"; return 1; }

    cv::Mat frame;
    while (true) {
        if (!cap.read(frame) || frame.empty()) { std::cerr << "프레임 읽기 실패\n"; break; }
        cv::imshow("Camera", frame);                  // SSH/headless면 주석 처리
        if (cv::waitKey(1) == 'q') break;
    }
    return 0;
}
