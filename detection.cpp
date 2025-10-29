#include <iostream>
#include <queue>
#include <thread>
#include <chrono>
#include <map>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

using namespace cv;
using namespace std;

// Global variables
VideoCapture camera;
dnn::Net model;
queue<Mat> frameQueue;
const int QUEUE_MAX_SIZE = 5;
bool running = true;

// ---------- small utils ----------
static inline int argmax(const Mat& row) {
    double minVal, maxVal;
    Point minLoc, maxLoc;
    minMaxLoc(row, &minVal, &maxVal, &minLoc, &maxLoc);
    return maxLoc.x; // col index
}

// YOLOv5/8/11 계열 ONNX가 보통 Nx(5+num_classes) 형태의 2D(Mat.rows=N, Mat.cols=D) 또는
// 1xNxD 형태(3D)로 떨어집니다. 아래 파서는 둘 다 처리합니다.
static void parseDetections(const Mat& out, float conf_thr,
                            vector<Rect>& boxes, vector<float>& scores, vector<int>& class_ids,
                            int img_w, int img_h) {
    int N = 0, D = 0;
    bool three_dims = false;

    if (out.dims == 2) {
        N = out.rows;
        D = out.cols;
    } else if (out.dims == 3) {
        three_dims = true;
        N = out.size[1];
        D = out.size[2];
    } else {
        return;
    }
    if (D < 6) return; // x,y,w,h,obj + at least 1 class

    for (int i = 0; i < N; ++i) {
        const float* row = nullptr;
        if (three_dims)
            row = out.ptr<float>(0, i);
        else
            row = out.ptr<float>(i);

        float obj = row[4];
        if (obj < conf_thr) continue;

        // 클래스 확률 중 최대값 인덱스
        Mat clsRow(1, D - 5, CV_32F, (void*)(row + 5));
        int cls = argmax(clsRow);
        float score = obj * clsRow.at<float>(0, cls);
        if (score < conf_thr) continue;

        // cx,cy,w,h (letterbox 미적용 전제 — 지금은 frame을 그대로 blob으로 넣으니 원본 기준)
        float cx = row[0], cy = row[1], w = row[2], h = row[3];
        int x = (int)round(cx - w * 0.5f);
        int y = (int)round(cy - h * 0.5f);
        int iw = (int)round(w);
        int ih = (int)round(h);

        // 클리핑
        x = max(0, min(x, img_w - 1));
        y = max(0, min(y, img_h - 1));
        if (x + iw > img_w)  iw = img_w - x;
        if (y + ih > img_h)  ih = img_h - y;
        if (iw <= 0 || ih <= 0) continue;

        boxes.emplace_back(x, y, iw, ih);
        scores.emplace_back(score);
        class_ids.emplace_back(cls);
    }
}

// Camera detection with YOLO
tuple<bool, string, int> detectCamera(const Mat& frame) {
    try {
        auto start = chrono::high_resolution_clock::now();

        // NOTE: Jetson + 오래된 OpenCV DNN에서는 letterbox 대신 원본 비율로 바로 넣어도
        // 모델이 학습된 스케일(예: 640x640)과 달라서 성능이 낮을 수 있습니다.
        // 일단 호환성 우선으로 간단 경로 유지.
        Mat blob = dnn::blobFromImage(frame, 1.0/255.0, Size(640, 640), Scalar(), true, false);
        model.setInput(blob);

        // Run inference (단일 출력 텐서 가정)
        vector<Mat> outs;
        model.forward(outs); // 이름 없이
        if (outs.empty()) {
            cerr << "DNN forward produced no outputs\n";
            return {false, "", 0};
        }

        // Parse detections
        vector<Rect> boxes; vector<float> scores; vector<int> class_ids;
        parseDetections(outs[0], /*conf_thr=*/0.5f, boxes, scores, class_ids, frame.cols, frame.rows);

        // (선택) 간단 NMS
        vector<int> keep;
        if (!boxes.empty()) {
            dnn::NMSBoxes(boxes, scores, 0.5f, 0.5f, keep);
        }

        map<string,int> speciesCount;
        for (int idx : keep) {
            int cls = class_ids[idx];
            // 실제 클래스 이름 배열이 없으니 임시로 cls_# 형태
            string species = "cls_" + to_string(cls);
            speciesCount[species]++;
            // (옵션) 시각화
            rectangle(frame, boxes[idx], Scalar(0,255,0), 2);
            putText(frame, species, boxes[idx].tl() + Point(0,-4), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0,255,0), 2);
        }

        bool objectDetected = !speciesCount.empty();
        string species = objectDetected
            ? max_element(speciesCount.begin(), speciesCount.end(),
                          [](auto& a, auto& b){ return a.second < b.second; })->first
            : "";
        int birdCount = objectDetected ? speciesCount[species] : 0;

        auto end = chrono::high_resolution_clock::now();
        double secs = chrono::duration<double>(end - start).count();
        cout << "Camera detection time: " << secs << "s" << endl;

        return {objectDetected, species, birdCount};
    } catch (const exception& e) {
        cerr << "Error in detectCamera: " << e.what() << endl;
        return {false, "", 0};
    }
}

// Capture camera frames
void captureCameraFrames() {
    Mat frame;
    while (running) {
        camera >> frame;
        if (!frame.empty()) {
            if ((int)frameQueue.size() >= QUEUE_MAX_SIZE) {
                frameQueue.pop();
            }
            frameQueue.push(frame.clone());
        } else {
            this_thread::sleep_for(chrono::milliseconds(5));
        }
    }
}

// Display camera feed
void displayCameraFeed() {
    while (running) {
        if (!frameQueue.empty()) {
            Mat frame = frameQueue.front();
            frameQueue.pop();
            imshow("Camera Feed", frame);
            if ((waitKey(1) & 0xFF) == 'q') {
                running = false;
                break;
            }
        } else {
            this_thread::sleep_for(chrono::milliseconds(5));
        }
    }
}

// Cleanup resources
void cleanup() {
    camera.release();
    destroyAllWindows();
}

int main() {
    // Camera open (USB cam: 0 / Jetson CSI는 GStreamer 파이프 추천)
    camera.open(0);
    if (!camera.isOpened()) {
        cerr << "Error opening camera" << endl;
        return -1;
    }
    camera.set(CAP_PROP_FRAME_WIDTH,  640);
    camera.set(CAP_PROP_FRAME_HEIGHT, 480);

    // Load YOLO ONNX
    // ⚠️ Jetson Nano에서 OpenCV DNN이 ONNX를 완벽히 지원하지 않을 수 있습니다.
    // 그래도 가능한 경량 구조면 돌아갑니다.
    const string onnx_path = "/home/nano/cpp_repellent/src/detect/all_yolo11x_imgsz640_orgin.onnx";
    model = dnn::readNetFromONNX(onnx_path);
    if (model.empty()) {
        cerr << "Error loading YOLO model: " << onnx_path << endl;
        return -1;
    }
    // Backend/target: CPU 고정 (CUDA DNN은 구버전에서 불안정)
    model.setPreferableBackend(dnn::DNN_BACKEND_OPENCV);
    model.setPreferableTarget(dnn::DNN_TARGET_CPU);

    // Threads
    thread thCap(captureCameraFrames);
    thread thDisp(displayCameraFeed);

    // Main loop: 매 프레임 추론 (detectMotion 제거)
    while (running) {
        Mat frame;
        camera >> frame;
        if (frame.empty()) {
            this_thread::sleep_for(chrono::milliseconds(5));
            continue;
        }
        auto [detected, species, count] = detectCamera(frame);
        if (detected) {
            cout << "Detected " << count << " " << species << "(s)" << endl;
        }
    }

    thCap.join();
    thDisp.join();
    cleanup();
    return 0;
}
