#include "detect/detector.hpp"
#include <opencv2/opencv.hpp>
#include "json.hpp"
#include <chrono>
#include <iomanip>
#include <sstream>
#include <map>

using namespace std;
using namespace cv;
using json = nlohmann::json;

// 🕒 Hozirgi vaqtni string ko‘rinishida olish
static std::string get_current_timestamp() {
    auto now = std::chrono::system_clock::now();
    auto in_time_t = std::chrono::system_clock::to_time_t(now);
    std::stringstream ss;
    ss << std::put_time(std::localtime(&in_time_t), "%Y-%m-%d %H:%M:%S");
    return ss.str();
}

int main(int argc, char **argv)
{
    std::string projectBasePath = "/home/nano/wcd_test/WCD_Detection";
    bool runOnGPU = true;

    // 🔹 Modelni yuklash
    Inference inf(projectBasePath + "/source/models/yolov8s.onnx", 
                  cv::Size(640, 480),
                  projectBasePath + "/source/classes/classes.txt", 
                  runOnGPU);

    // 🎥 GStreamer pipeline (Jetson uchun)
    std::string gst_pipeline =
        "nvarguscamerasrc ! "
        "video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! "
        "nvvidconv flip-method=0 ! "
        "video/x-raw, format=BGRx ! "
        "videoconvert ! "
        "video/x-raw, format=BGR ! appsink";

    cv::VideoCapture cap(gst_pipeline, cv::CAP_GSTREAMER);
    if (!cap.isOpened())
    {
        std::cerr << "❌ Kamera ochilmadi. GStreamer pipeline ni tekshiring." << std::endl;
        return -1;
    }

    std::cout << "✅ Kamera ishga tushdi. Object detection boshlanmoqda..." << std::endl;

    cv::Mat frame;
    while (true)
    {
        cap >> frame;
        if (frame.empty())
            break;

        // 🔹 YOLOv8 inference
        std::vector<Detection> output = inf.runInference(frame);

        // 🔹 1-loyihadagi kabi JSON natija tuzish
        json j;
        j["detection_time"] = get_current_timestamp();
        j["detection_type"] = "Camera";
        j["latitude"] = "37.500000";
        j["longitude"] = "126.900000";
        j["re_detection_minutes"] = 0;
        j["repellent_device_serial_id"] = "1";
        j["repellent_sound_id"] = "1";

        // 🔹 Class bo‘yicha sanash
        std::map<std::string, int> species_count;
        for (const auto &det : output)
        {
            species_count[det.className]++;
        }

        // 🔹 Species JSON obyektini yaratish
        json species_obj;
        for (const auto &pair : species_count)
        {
            species_obj[pair.first] = pair.second;
        }
        j["species"] = species_obj;

        // 🔹 Konsolga JSON chiqarish
        if (!output.empty())
            std::cout << "INFO:Raw Received: " << j.dump() << std::endl;

        // 🔹 Natijalarni chizish
        for (auto &det : output)
        {
            cv::rectangle(frame, det.box, det.color, 2);
            std::string label = det.className + " " + std::to_string(det.confidence).substr(0, 4);
            cv::putText(frame, label, cv::Point(det.box.x, det.box.y - 10),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, det.color, 2);
        }

        // 🔹 Natijani ko‘rsatish
        cv::imshow("YOLOv8 Camera Detection", frame);

        // ESC tugmasi bosilsa chiqish
        if (cv::waitKey(1) == 27)
            break;
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}
